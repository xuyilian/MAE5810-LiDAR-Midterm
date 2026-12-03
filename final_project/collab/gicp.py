"""Generalized ICP (Segal, Haehnel, Thrun 2009) with NumPy/SciPy only.

Each point carries a covariance regularised to a local plane (eigenvalues
(eps, 1, 1) along (normal, tangent, tangent)). Registration minimises

    sum_i d_i^T (C_i^B + R C_i^A R^T)^-1 d_i ,   d_i = b_i - (R a_i + t)

by Gauss-Newton on SE(3) with a left perturbation, re-associating nearest
neighbours at every iteration.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .se3 import exp_so3, hat_batch, make_T


def voxel_downsample(pts, size, return_index=False):
    """Keep the first point of every occupied voxel."""
    if len(pts) == 0:
        return (pts, np.zeros(0, int)) if return_index else pts
    key = np.floor(pts / size).astype(np.int64)
    key = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
    _, idx = np.unique(key, return_index=True)
    idx.sort()
    return (pts[idx], idx) if return_index else pts[idx]


def plane_covariances(pts, k=10, eps=1e-2, tree=None):
    """Plane-regularised covariances, unit normals and a planarity score per point."""
    tree = tree or cKDTree(pts)
    k = min(k, len(pts))
    _, nn = tree.query(pts, k=k)
    nb = pts[nn]
    d = nb - nb.mean(axis=1, keepdims=True)
    C = np.einsum("nki,nkj->nij", d, d) / k
    w, V = np.linalg.eigh(C)                       # ascending eigenvalues
    reg = np.array([eps, 1.0, 1.0])
    Creg = np.einsum("nij,j,nkj->nik", V, reg, V)
    planar = (w[:, 1] - w[:, 0]) / np.maximum(w[:, 2], 1e-12)   # ~0 for lines/blobs, high for planes
    line = w[:, 1] / np.maximum(w[:, 2], 1e-12)                 # ~0 for collinear neighbourhoods
    return Creg, V[:, :, 0], planar, line


def prepare(pts, voxel=0.4, k=10, max_points=None, rng=None, min_line=0.03):
    """Downsample, estimate covariances and drop collinear (ring-like) neighbourhoods."""
    p = voxel_downsample(pts, voxel)
    if len(p) < k + 1:
        return p, np.tile(np.eye(3), (len(p), 1, 1))
    C, _, _, line = plane_covariances(p, k)
    keep = line > min_line
    p, C = p[keep], C[keep]
    if max_points and len(p) > max_points:
        sel = (rng or np.random.default_rng(0)).choice(len(p), max_points, replace=False)
        p, C = p[sel], C[sel]
    return p, C


def gicp(src, src_cov, tgt, tgt_cov, T0, tgt_tree=None, max_corr=1.0, iters=20, tol=1e-4):
    """Register src onto tgt. Returns (T, info) with fitness/rmse of the final association."""
    tree = tgt_tree or cKDTree(tgt)
    R, t = T0[:3, :3].copy(), T0[:3, 3].copy()
    info = dict(converged=False, iters=0, fitness=0.0, rmse=np.inf, n=0, H=np.zeros((6, 6)), n_weak=0.0)
    if len(src) < 20 or len(tgt) < 20:
        return make_T(R, t), info
    for it in range(iters):
        p = src @ R.T + t
        dist, j = tree.query(p, distance_upper_bound=max_corr)
        m = np.isfinite(dist)
        if m.sum() < 20:
            break
        pm, d = p[m], tgt[j[m]] - p[m]
        M = np.linalg.inv(tgt_cov[j[m]] + R @ src_cov[m] @ R.T)
        e2 = np.einsum("ni,nij,nj->n", d, M, d)
        wgt = 1.0 / (1.0 + e2 / 4.0)                               # Cauchy weights on Mahalanobis error
        J = np.concatenate([hat_batch(pm), -np.broadcast_to(np.eye(3), (len(pm), 3, 3))], axis=2)  # dd/dxi
        JM = np.einsum("nij,nik->njk", J, M) * wgt[:, None, None]
        H = np.einsum("njk,nkl->jl", JM, J)
        b = np.einsum("njk,nk->j", JM, d)
        xi = -np.linalg.solve(H + 1e-6 * np.eye(6), b)
        dR = exp_so3(xi[:3])
        R, t = dR @ R, dR @ t + xi[3:]
        info["iters"] = it + 1
        if np.linalg.norm(xi) < tol:
            info["converged"] = True
            break
    p = src @ R.T + t
    dist, j = tree.query(p, distance_upper_bound=max_corr)
    m = np.isfinite(dist)
    if m.any():
        d = tgt[j[m]] - p[m]
        M = np.linalg.inv(tgt_cov[j[m]] + R @ src_cov[m] @ R.T)
        e2 = np.einsum("ni,nij,nj->n", d, M, d)       # e2 < 1 means < ~0.14 m off-plane (eps = 0.01)
        info["fitness"] = float((e2 < 1.0).sum() / len(src))
        info["rmse"] = float(np.sqrt(np.mean(e2[e2 < 1.0]) * 0.02)) if (e2 < 1.0).any() else np.inf
        info["n"] = int(m.sum())
        # information matrix for a perturbation about the sensor origin: (rotation, translation), world axes
        wgt = 1.0 / (1.0 + e2 / 4.0)
        J = np.concatenate([hat_batch(p[m] - t), -np.broadcast_to(np.eye(3), (int(m.sum()), 3, 3))], axis=2)
        H = np.einsum("nij,nik,nkl->jl", J * wgt[:, None, None], M, J)
        info["H"] = H
        # number of plane constraints along the weakest translation direction (one constraint ~ 1 / (2 eps))
        info["n_weak"] = float(np.linalg.eigvalsh(H[3:, 3:])[0] * 0.02)
    return make_T(R, t), info
