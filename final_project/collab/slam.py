"""LiDAR-inertial odometry front end and (collaborative) pose-graph back end."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from . import gicp as G
from .eskf import ESKF
from .posegraph import PoseGraph
from .se3 import apply_T, inv_T, log_so3, pose_error
from .sensor import beam_points, corrected_reflectivity, deskew


@dataclass
class Keyframe:
    robot: str
    idx: int
    t: float
    T_odom: np.ndarray
    pts: np.ndarray          # registration points, body frame
    cov: np.ndarray
    full: np.ndarray         # map points (0.1 m voxels), body frame
    weak: bool = False       # odometry since the previous keyframe was geometrically under-constrained
    node: int = -1


def filter_scan(lidar, scan, rho_min=0.004):
    """Reject fog backscatter: reflectivity gate, then adaptive radius outlier removal.

    Returns the boolean beam mask of returns kept (no ground truth is used).
    """
    m = scan["valid"].copy()
    idx = np.flatnonzero(m)
    rho = corrected_reflectivity(lidar.cfg, scan["range"][idx], scan["power"][idx])
    idx = idx[rho >= rho_min]
    if len(idx) > 10:
        r = scan["range"][idx]
        p = r[:, None] * lidar.d_loc[idx]
        d, _ = cKDTree(p).query(p, k=3)
        idx = idx[d[:, 2] <= 0.3 + 0.04 * r]
    out = np.zeros_like(m)
    out[idx] = True
    return out


class Frontend:
    """Per-robot odometry: ESKF prediction, scan-to-local-map GICP, keyframes."""

    def __init__(self, name, T0, imu, seed=0, window=8, kf_dist=1.5, kf_rot=np.radians(20), kf_dt=4.0):
        self.name = name
        self.eskf = ESKF(T0[:3, 3], T0[:3, :3], imu)
        self.kfs = []
        self.window, self.kf_dist, self.kf_rot, self.kf_dt = window, kf_dist, kf_rot, kf_dt
        self.rng = np.random.default_rng(seed)
        self.local = None
        self.weak_thresh, self._weak = 40.0, False
        self.stats = dict(scans=0, reg_fail=0, degenerate=0, false_in=0, false_kept=0, true_in=0, true_kept=0)

    def _rebuild_local(self):
        P, C = [], []
        for kf in self.kfs[-self.window:]:
            R = kf.T_odom[:3, :3]
            P.append(apply_T(kf.T_odom, kf.pts))
            C.append(R @ kf.cov @ R.T)
        P, C = np.vstack(P), np.vstack(C)
        self.local = (P, C, cKDTree(P))

    def process(self, lidar, scan, t):
        """Returns (keyframe or None, kept-beam mask, de-skewed body-frame points)."""
        st, ek = self.stats, self.eskf
        keep = filter_scan(lidar, scan)
        st["scans"] += 1
        st["false_in"] += int(scan["is_false"].sum()); st["false_kept"] += int((scan["is_false"] & keep).sum())
        true = scan["valid"] & ~scan["is_false"]
        st["true_in"] += int(true.sum()); st["true_kept"] += int((true & keep).sum())
        pts = deskew(lidar, beam_points(lidar, scan, keep), keep, ek.R, ek.v, ek.w_hat[2])
        near = pts[np.linalg.norm(pts, axis=1) < 30.0]
        src, cov = G.prepare(near, voxel=0.4, k=10, max_points=1200, rng=self.rng)
        if self.kfs:
            T, info = G.gicp(src, cov, self.local[0], self.local[1], ek.T, self.local[2], max_corr=1.0, iters=12)
            dt_, dr_ = pose_error(ek.T, T)
            if info["fitness"] > 0.35 and info["n"] > 80 and dt_ < 1.0 and dr_ < 0.3:
                ek.update_pose(T, info["H"])
                if info["n_weak"] < self.weak_thresh:
                    st["degenerate"] += 1
                    self._weak = True
            else:
                st["reg_fail"] += 1
        new_kf = None
        if not self.kfs:
            make = True
        else:
            dt_, dr_ = pose_error(self.kfs[-1].T_odom, ek.T)
            make = dt_ > self.kf_dist or dr_ > self.kf_rot or (t - self.kfs[-1].t) > self.kf_dt
        if make and len(src) >= 50:
            new_kf = Keyframe(self.name, len(self.kfs), t, ek.T.copy(), src, cov, G.voxel_downsample(near, 0.1),
                              weak=self._weak)
            self._weak = False
            self.kfs.append(new_kf)
            self._rebuild_local()
        return new_kf, keep, pts


class Backend:
    """Pose graph over the keyframes of one robot (independent) or the whole team (collaborative)."""

    def __init__(self, robots, anchor, anchor_T):
        self.graph = PoseGraph()
        self.kfs = {r: [] for r in robots}
        self.T_corr = {r: np.eye(4) for r in robots}
        self.anchor, self.anchor_T = anchor, anchor_T
        self.last_loop = {(r, k): -10 for r in robots for k in ("intra", "inter")}
        self.loops = dict(intra=0, inter=0, rejected=0)
        self.dirty = False

    def T_opt(self, kf):
        return self.graph.nodes[kf.node]

    def add_keyframe(self, kf):
        g, mine = self.graph, self.kfs[kf.robot]
        kf.node = g.add_node(self.T_corr[kf.robot] @ kf.T_odom)
        if mine:
            prev = mine[-1]
            g.add_edge(prev.node, kf.node, inv_T(prev.T_odom) @ kf.T_odom, 0.5 if kf.weak else 0.04, 0.008)
        elif kf.robot == self.anchor:
            g.add_prior(kf.node, self.anchor_T, 0.01, 0.003)
        else:                                   # coarse launch-pad knowledge of a teammate's start
            g.add_prior(kf.node, g.nodes[kf.node], 1.0, 0.2)
        mine.append(kf)
        self._search_loops(kf)

    def _candidates(self, kf, kind):
        p = self.T_opt(kf)[:3, 3]
        best, best_d = None, np.inf
        for r, lst in self.kfs.items():
            if (kind == "intra") != (r == kf.robot):
                continue
            pool = lst[:max(0, kf.idx - 10)] if kind == "intra" else lst
            for c in pool:
                d = np.linalg.norm(self.T_opt(c)[:3, 3] - p)
                if d < best_d:
                    best, best_d = c, d
        return best if best_d < (4.0 if kind == "intra" else 6.0) else None

    def _search_loops(self, kf):
        for kind in ("intra", "inter"):
            if kf.idx - self.last_loop[(kf.robot, kind)] < 2:
                continue
            c = self._candidates(kf, kind)
            if c is None:
                continue
            Tc_inv = inv_T(self.T_opt(c))
            P, C = [], []
            for k in self.kfs[c.robot][max(0, c.idx - 2):c.idx + 3]:
                Trel = Tc_inv @ self.T_opt(k)
                P.append(apply_T(Trel, k.pts)); C.append(Trel[:3, :3] @ k.cov @ Trel[:3, :3].T)
            P, C = np.vstack(P), np.vstack(C)
            T0 = Tc_inv @ self.T_opt(kf)
            T, info = G.gicp(kf.pts, kf.cov, P, C, T0, max_corr=1.5, iters=25)
            dt_, dr_ = pose_error(T0, T)
            if info["fitness"] >= 0.5 and info["n"] >= 150 and dt_ < 2.5 and dr_ < 0.35 and info["n_weak"] >= 40.0:
                self.graph.add_edge(c.node, kf.node, T, 0.05, 0.01, robust=True, kind=kind)
                self.loops[kind] += 1
                self.last_loop[(kf.robot, kind)] = kf.idx
                self.dirty = True
            else:
                self.loops["rejected"] += 1

    def optimize(self):
        if not self.dirty:
            return False
        self.graph.optimize()
        for r, lst in self.kfs.items():
            if lst:
                self.T_corr[r] = self.T_opt(lst[-1]) @ inv_T(lst[-1].T_odom)
        self.dirty = False
        return True

    def global_map(self, robots=None, optimized=True):
        out = []
        for r, lst in self.kfs.items():
            if robots and r not in robots:
                continue
            for kf in lst:
                out.append(apply_T(self.T_opt(kf) if optimized else kf.T_odom, kf.full))
        return np.vstack(out) if out else np.zeros((0, 3))


def fuse_maps(map_a, map_b, center, voxel=0.4):
    """Post-hoc map-to-map GICP (independent mapping baseline). Returns T_ab and info.

    Coarse to fine: the first stage uses only the surroundings of robot B's start, where the unknown
    yaw offset between the two map frames displaces points least; later stages use everything.
    """
    pa, ca = G.prepare(map_a, voxel=voxel, k=12, max_points=8000)
    pb, cb = G.prepare(map_b, voxel=voxel, k=12, max_points=8000)
    na = np.linalg.norm(pa[:, :2] - center[:2], axis=1) < 15.0
    nb = np.linalg.norm(pb[:, :2] - center[:2], axis=1) < 15.0
    T, info = G.gicp(pb[nb], cb[nb], pa[na], ca[na], np.eye(4), max_corr=2.5, iters=40)
    T, info = G.gicp(pb, cb, pa, ca, T, max_corr=1.5, iters=30)
    T, info = G.gicp(pb, cb, pa, ca, T, max_corr=0.6, iters=30)
    return T, info
