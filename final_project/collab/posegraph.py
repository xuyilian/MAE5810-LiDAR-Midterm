"""SE(3) pose-graph optimisation: sparse Gauss-Newton / Levenberg-Marquardt with robust loop edges.

Node i holds T_i = (R_i, t_i). An edge (i, j, Z) measures Z ~ T_i^-1 T_j with residual

    r_t = Rz^T (R_i^T (t_j - t_i) - t_z),     r_R = Log(Rz^T R_i^T R_j),

and nodes are perturbed as t_i <- t_i + R_i dt, R_i <- R_i Exp(dtheta).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .se3 import exp_so3, hat, log_so3


class PoseGraph:
    def __init__(self):
        self.nodes = []          # list of 4x4
        self.edges = []          # (i, j, Z 4x4, sqrt-information 6-vector, robust flag, kind)
        self.priors = []         # (i, T 4x4, sqrt-information 6-vector)

    def add_node(self, T):
        self.nodes.append(np.array(T, float))
        return len(self.nodes) - 1

    def add_edge(self, i, j, Z, sigma_t=0.05, sigma_r=0.01, robust=False, kind="odom"):
        w = np.array([1 / sigma_t] * 3 + [1 / sigma_r] * 3)
        self.edges.append((i, j, np.array(Z, float), w, robust, kind))

    def add_prior(self, i, T, sigma_t=0.01, sigma_r=0.005):
        self.priors.append((i, np.array(T, float), np.array([1 / sigma_t] * 3 + [1 / sigma_r] * 3)))

    def _linearize(self):
        rows, cols, vals, res = [], [], [], []
        k = 0

        def put(block, col):
            r, c = np.nonzero(block)
            rows.extend(k + r); cols.extend(col + c); vals.extend(block[r, c])

        chi2 = 0.0
        for i, j, Z, w, robust, _ in self.edges:
            Ri, ti, Rj, tj = self.nodes[i][:3, :3], self.nodes[i][:3, 3], self.nodes[j][:3, :3], self.nodes[j][:3, 3]
            Rz, tz = Z[:3, :3], Z[:3, 3]
            u = Ri.T @ (tj - ti)
            A = Ri.T @ Rj
            r = np.concatenate([Rz.T @ (u - tz), log_so3(Rz.T @ A)]) * w
            Ji, Jj = np.zeros((6, 6)), np.zeros((6, 6))
            Ji[:3, :3], Ji[:3, 3:] = -Rz.T, Rz.T @ hat(u)
            Jj[:3, :3] = Rz.T @ A
            Ji[3:, 3:], Jj[3:, 3:] = -A.T, np.eye(3)
            s = 1.0
            if robust:                              # Cauchy kernel via IRLS, c = 3 sigma
                s = 1.0 / np.sqrt(1.0 + float(r @ r) / 9.0)
            Ji, Jj, r = Ji * w[:, None] * s, Jj * w[:, None] * s, r * s
            put(Ji, 6 * i); put(Jj, 6 * j)
            res.append(r); chi2 += float(r @ r); k += 6
        for i, Tp, w in self.priors:
            Ri, ti = self.nodes[i][:3, :3], self.nodes[i][:3, 3]
            r = np.concatenate([Tp[:3, :3].T @ (ti - Tp[:3, 3]), log_so3(Tp[:3, :3].T @ Ri)]) * w
            J = np.zeros((6, 6))
            J[:3, :3], J[3:, 3:] = Tp[:3, :3].T @ Ri, np.eye(3)
            put(J * w[:, None], 6 * i)
            res.append(r); chi2 += float(r @ r); k += 6
        n = 6 * len(self.nodes)
        J = sp.csr_matrix((vals, (rows, cols)), shape=(k, n))
        return J, np.concatenate(res), chi2

    def optimize(self, iters=15, lam=1e-4):
        if not self.edges:
            return 0.0
        J, r, chi2 = self._linearize()
        for _ in range(iters):
            H = (J.T @ J).tocsc()
            g = J.T @ r
            dx = spsolve(H + lam * sp.identity(H.shape[0], format="csc"), -g)
            old = [T.copy() for T in self.nodes]
            for i, T in enumerate(self.nodes):
                d = dx[6 * i:6 * i + 6]
                T[:3, 3] = T[:3, 3] + T[:3, :3] @ d[:3]
                T[:3, :3] = T[:3, :3] @ exp_so3(d[3:])
            J2, r2, chi2_new = self._linearize()
            if chi2_new > chi2 * (1 + 1e-9):
                self.nodes = old
                lam *= 10.0
                if lam > 1e6:
                    break
                continue
            done = (chi2 - chi2_new) < 1e-6 * max(chi2, 1e-12) or np.linalg.norm(dx) < 1e-6
            J, r, chi2, lam = J2, r2, chi2_new, max(lam * 0.3, 1e-7)
            if done:
                break
        return chi2
