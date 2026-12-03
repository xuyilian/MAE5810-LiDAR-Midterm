"""Geometric cuboid detection in a fused point-cloud map.

Pipeline: voxel downsampling -> RANSAC ground plane -> statistical outlier
removal -> Euclidean clustering -> size gate -> cuboid test from surface
normals (planarity and 90-degree normal periodicity) -> oriented box fit.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .gicp import plane_covariances, voxel_downsample


def ransac_plane(pts, thresh=0.08, iters=200, rng=None, up_only=True):
    """Dominant plane n.x + d = 0 by RANSAC, refined by least squares on the inliers."""
    rng = rng or np.random.default_rng(0)
    best, best_n = None, -1
    sub = pts if len(pts) < 20000 else pts[rng.choice(len(pts), 20000, replace=False)]
    for _ in range(iters):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if up_only and abs(n[2]) < 0.95:
            continue
        cnt = int((np.abs((sub - a) @ n) < thresh).sum())
        if cnt > best_n:
            best_n, best = cnt, (n, -float(n @ a))
    n, d = best
    inl = np.abs(pts @ n + d) < thresh
    c = pts[inl].mean(axis=0)
    _, _, Vt = np.linalg.svd(pts[inl] - c, full_matrices=False)
    n = Vt[2] * np.sign(Vt[2][2] if Vt[2][2] != 0 else 1.0)
    return n, -float(n @ c)


def euclidean_clusters(pts, radius=0.3, min_size=40):
    tree = cKDTree(pts)
    pairs = tree.query_pairs(radius, output_type="ndarray")
    n = len(pts)
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    counts = np.bincount(lab)
    return [np.flatnonzero(lab == k) for k in np.flatnonzero(counts >= min_size)]


def fit_rectangle(xy, yaw0, span=np.radians(12), n=49):
    """Refine yaw by minimising the point-to-edge distance of the bounding rectangle (edge points only)."""
    best = (np.inf, yaw0, None)
    for th in yaw0 + np.linspace(-span, span, n):
        c, s = np.cos(th), np.sin(th)
        u, v = xy @ np.array([c, s]), xy @ np.array([-s, c])
        lo_u, hi_u, lo_v, hi_v = np.percentile(u, 1), np.percentile(u, 99), np.percentile(v, 1), np.percentile(v, 99)
        d = np.minimum.reduce([np.abs(u - lo_u), np.abs(u - hi_u), np.abs(v - lo_v), np.abs(v - hi_v)])
        cost = float(np.mean(np.minimum(d, 0.3)))
        if cost < best[0]:
            best = (cost, th, (lo_u, hi_u, lo_v, hi_v))
    return best


def detect_cuboids(map_pts, voxel=0.1, dim_range=(0.5, 4.5), min_height=0.4, max_height=3.0,
                   r4_min=0.5, plane_frac_min=0.45, seed=0, return_debug=False):
    """Returns a list of dict(center, size, yaw, n_points, score)."""
    rng = np.random.default_rng(seed)
    pts = voxel_downsample(map_pts, voxel)
    if len(pts) < 200:
        return ([], {}) if return_debug else []
    n, d = ransac_plane(pts, rng=rng)
    h = pts @ n + d
    obj = pts[(h > 0.15) & (h < 5.5)]
    hgt = h[(h > 0.15) & (h < 5.5)]
    # statistical outlier removal (residual fog clutter): mean distance to 6 neighbours
    dist, _ = cKDTree(obj).query(obj, k=7)
    md = dist[:, 1:].mean(axis=1)
    keep = md < np.median(md) + 2.0 * md.std()
    obj, hgt = obj[keep], hgt[keep]
    dets, dbg = [], dict(ground=(n, d), clusters=[])
    for idx in euclidean_clusters(obj, radius=0.3, min_size=40):
        c, ch = obj[idx], hgt[idx]
        top = np.percentile(ch, 99.5)
        ext = np.ptp(c[:, :2], axis=0)
        if top > max_height or top < min_height or max(ext) > 1.5 * dim_range[1]:
            continue
        _, nrm, planar, _ = plane_covariances(c, k=12)
        nz = np.abs(nrm @ n)
        side = (nz < 0.3) & (planar > 0.4)
        topm = (nz > 0.9) & (planar > 0.4) & (ch > top - 0.2)
        plane_frac = float((side | topm).mean())
        if side.sum() < 15:
            continue
        ang = np.arctan2(nrm[side, 1], nrm[side, 0])
        z4 = np.mean(np.exp(4j * ang))
        r4, yaw0 = float(np.abs(z4)), float(np.angle(z4) / 4.0)
        dbg["clusters"].append(dict(center=c.mean(axis=0), r4=r4, plane_frac=plane_frac, n=len(c), top=top))
        if r4 < r4_min or plane_frac < plane_frac_min:
            continue
        cost, yaw, (lo_u, hi_u, lo_v, hi_v) = fit_rectangle(c[side | (ch < top - 0.15)][:, :2], yaw0)
        L, W = hi_u - lo_u, hi_v - lo_v
        if not (dim_range[0] <= min(L, W) and max(L, W) <= dim_range[1]) or cost > 0.12:
            continue
        cu, cv = 0.5 * (lo_u + hi_u), 0.5 * (lo_v + hi_v)
        cs, sn = np.cos(yaw), np.sin(yaw)
        cx, cy = cs * cu - sn * cv, sn * cu + cs * cv
        z_top = float(np.median(ch[topm])) if topm.sum() >= 5 else float(top)
        # ground height under the object from the plane model
        z_g = -(n[0] * cx + n[1] * cy + d) / n[2]
        if L < W:                                   # report length >= width, yaw of the long axis
            L, W, yaw = W, L, yaw + np.pi / 2
        dets.append(dict(center=np.array([cx, cy, z_g + 0.5 * z_top]), size=np.array([L, W, z_top]),
                         yaw=float((yaw + np.pi / 2) % np.pi - np.pi / 2), n_points=int(len(c)),
                         score=r4 * plane_frac))
    return (dets, dbg) if return_debug else dets


def merge_detections(dets, iou_fn, thresh=0.1):
    """Duplicate removal across robots: keep the better-supported box of every overlapping pair."""
    dets = sorted(dets, key=lambda q: -q["n_points"])
    out = []
    for q in dets:
        if all(iou_fn(q, o) < thresh and np.linalg.norm(q["center"][:2] - o["center"][:2]) > 0.8 for o in out):
            out.append(q)
    return out
