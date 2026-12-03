"""Evaluation: oriented-box IoU, detection matching, map quality and trajectory error."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import world
from .gicp import voxel_downsample


def _corners(c, size, yaw):
    l, w = 0.5 * size[0], 0.5 * size[1]
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return np.array([[l, w], [-l, w], [-l, -w], [l, -w]]) @ R.T + c[:2]


def _clip(poly, a, b):
    """Sutherland-Hodgman: keep the part of `poly` left of the directed edge a->b."""
    out = []
    e = b - a
    side = lambda p: e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if sp * sq < 0:
            out.append(p + sp / (sp - sq) * (q - p))
    return out


def _area(poly):
    p = np.asarray(poly)
    return 0.0 if len(p) < 3 else 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def iou_3d(a, b):
    """IoU of two upright boxes dict(center, size, yaw)."""
    poly = list(_corners(a["center"], a["size"], a["yaw"]))
    cb = _corners(b["center"], b["size"], b["yaw"])
    for i in range(4):
        poly = _clip(poly, cb[i], cb[(i + 1) % 4])
        if len(poly) < 3:
            return 0.0
    inter_a = _area(poly)
    za = (a["center"][2] - a["size"][2] / 2, a["center"][2] + a["size"][2] / 2)
    zb = (b["center"][2] - b["size"][2] / 2, b["center"][2] + b["size"][2] / 2)
    inter = inter_a * max(0.0, min(za[1], zb[1]) - max(za[0], zb[0]))
    va, vb = np.prod(a["size"]), np.prod(b["size"])
    return float(inter / (va + vb - inter)) if inter > 0 else 0.0


def yaw_error_deg(det, gt):
    """Orientation error of the box axes (a box is symmetric under 90-degree turns up to swapping L/W)."""
    d = np.degrees(det["yaw"] - gt["yaw"]) % 90.0
    return float(min(d, 90.0 - d))


def dims_aligned(det, gt):
    """Detected (L, W, H) permuted so its axes correspond to the ground-truth axes."""
    d = np.degrees(det["yaw"] - gt["yaw"]) % 180.0
    swap = 45.0 < d < 135.0
    s = det["size"]
    return np.array([s[1], s[0], s[2]]) if swap else np.array(s)


def evaluate_detections(dets, truth, iou_thresh=0.25):
    pairs = sorted(((iou_3d(d, g), i, j) for i, d in enumerate(dets) for j, g in enumerate(truth)), reverse=True)
    used_d, used_g, matches = set(), set(), []
    for iou, i, j in pairs:
        if iou < iou_thresh:
            break
        if i in used_d or j in used_g:
            continue
        used_d.add(i); used_g.add(j)
        d, g = dets[i], truth[j]
        matches.append(dict(label=g["label"], material=g["material"], iou=iou,
                            loc_err=float(np.linalg.norm(d["center"] - g["center"])),
                            yaw_err=yaw_error_deg(d, g),
                            dim_err=float(np.mean(np.abs(dims_aligned(d, g) - g["size"])))))
    tp, n_det, n_gt = len(matches), len(dets), len(truth)
    mean = lambda k: float(np.mean([m[k] for m in matches])) if matches else float("nan")
    return dict(tp=tp, fp=n_det - tp, fn=n_gt - tp,
                precision=tp / n_det if n_det else float("nan"), recall=tp / n_gt if n_gt else float("nan"),
                iou=mean("iou"), loc_err=mean("loc_err"), yaw_err=mean("yaw_err"), dim_err=mean("dim_err"),
                matches=matches)


def map_quality(map_pts, objects, gt_pts, gt_ids, tau=0.25):
    """Accuracy (map -> truth surface distance) and completeness (truth samples covered within tau)."""
    m = voxel_downsample(map_pts, 0.1)
    if len(m) == 0:
        return dict(completeness=0.0, completeness_objects=0.0, rmse=float("nan"), mean_err=float("nan"),
                    outlier_frac=float("nan"), n_points=0)
    err = world.surface_distance(objects, m)
    d, _ = cKDTree(m).query(gt_pts, distance_upper_bound=tau)
    cov = np.isfinite(d)
    obj = gt_ids >= world.N_STRUCTURE     # scene objects after ground and walls
    inl = err < 0.5
    return dict(completeness=float(cov.mean()), completeness_objects=float(cov[obj].mean()) if obj.any() else float("nan"),
                rmse=float(np.sqrt(np.mean(err[inl] ** 2))), mean_err=float(err[inl].mean()),
                outlier_frac=float((~inl).mean()), n_points=int(len(m)))


def ate(est, true):
    """Absolute trajectory error (no alignment: the map frame is anchored at a surveyed start pose)."""
    e = np.linalg.norm(np.asarray(est) - np.asarray(true), axis=1)
    return float(np.sqrt(np.mean(e ** 2))), float(e.max())
