"""Occupancy grid, frontier detection and coordinated next-best-frontier assignment.

Active perception objective: coverage. Each robot repeatedly flies to the
frontier cluster maximising   U = (expected newly observed cells) - lambda * (path length),
and a teammate's assigned frontier discounts nearby frontiers (Burgard et al. 2005).
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy import ndimage

L_OCC, L_FREE, L_MIN, L_MAX = 0.85, -0.4, -2.5, 3.5


class OccGrid:
    def __init__(self, bounds=(-2.0, 58.0, -2.0, 38.0), res=0.5, z_band=(0.4, 3.6)):
        self.x0, self.x1, self.y0, self.y1 = bounds
        self.res, self.z_band = res, z_band
        self.nx = int(round((self.x1 - self.x0) / res))
        self.ny = int(round((self.y1 - self.y0) / res))
        self.L = np.zeros((self.nx, self.ny))

    def cell(self, xy):
        xy = np.atleast_2d(xy)
        i = np.floor((xy[:, 0] - self.x0) / self.res).astype(int)
        j = np.floor((xy[:, 1] - self.y0) / self.res).astype(int)
        return i, j

    def center(self, i, j):
        return np.array([self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res])

    def _flat(self, xy):
        i, j = self.cell(xy)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return np.unique(i[ok] * self.ny + j[ok])

    def update(self, T, pts_body, lidar, rng_kept, horiz_deg=6.0, free_cap=20.0):
        """Fuse one scan. `rng_kept` is the per-beam range with rejected/missing beams set to NaN."""
        R, o = T[:3, :3], T[:3, 3]
        w = pts_body @ R.T + o
        occ = w[(w[:, 2] > self.z_band[0]) & (w[:, 2] < self.z_band[1])]
        # free space: near-horizontal beams only, traced in 2D
        n_ch = len(lidar.el)
        sel = np.abs(np.degrees(lidar.el)) <= horiz_deg
        r = rng_kept.reshape(-1, n_ch)[:, sel].ravel()
        d = (lidar.d_loc.reshape(-1, n_ch, 3)[:, sel].reshape(-1, 3)) @ R.T
        hit = np.isfinite(r)
        r_miss = 0.6 * np.percentile(r[hit], 90) if hit.sum() > 20 else 2.0
        length = np.minimum(np.where(hit, r - 0.4, r_miss), free_cap)
        s = np.arange(0.2, free_cap, 0.25)
        S = np.minimum(s[None, :], length[:, None])
        xy = o[:2] + (S[:, :, None] * d[:, None, :2]).reshape(-1, 2)
        flat = self.L.ravel()
        f_free = self._flat(xy)
        f_occ = self._flat(occ[:, :2])
        flat[f_free] += L_FREE
        flat[f_occ] += L_OCC - L_FREE if len(f_occ) else 0.0
        np.clip(self.L, L_MIN, L_MAX, out=self.L)

    def merge(self, other):
        """Share maps: keep the more confident log-odds per cell (both grids are in the common frame)."""
        m = np.abs(other.L) > np.abs(self.L)
        self.L[m] = other.L[m]

    @property
    def free(self):
        return self.L < -0.3

    @property
    def occ(self):
        return self.L > 0.6

    def known_fraction(self, mask):
        """Fraction of the observable cells in `mask` classified free or occupied."""
        sub = self.L[mask]
        return float(np.mean((sub < -0.3) | (sub > 0.6)))


def observable_mask(grid: OccGrid, objects, arena):
    """Arena cells that are not buried inside an object (their interior can never be observed)."""
    from . import world
    I, J = np.meshgrid(np.arange(grid.nx), np.arange(grid.ny), indexing="ij")
    c = np.column_stack([grid.x0 + (I.ravel() + 0.5) * grid.res, grid.y0 + (J.ravel() + 0.5) * grid.res,
                         np.full(I.size, 0.5)])
    inside = (c[:, 0] > 0) & (c[:, 0] < arena[0]) & (c[:, 1] > 0) & (c[:, 1] < arena[1])
    sd = world.signed_distance(objects[1:], c)
    return (inside & (sd > -0.36)).reshape(grid.nx, grid.ny)


def _bfs(trav, start, mult=None):
    """Shortest paths on the 8-connected grid; `mult` is an optional per-cell traversal cost multiplier."""
    if mult is None:
        mult = np.ones(trav.shape)
    dist = np.full(trav.shape, np.inf)
    parent = np.full(trav.shape + (2,), -1, int)
    dist[start] = 0.0
    dq = deque([start])
    nbrs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    nx, ny = trav.shape
    while dq:                                   # SPFA-style relaxation, adequate on a small grid
        i, j = dq.popleft()
        dij = dist[i, j]
        for di, dj, c in nbrs:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and trav[a, b] and dij + c * mult[a, b] < dist[a, b] - 1e-9:
                dist[a, b] = dij + c * mult[a, b]
                parent[a, b] = (i, j)
                dq.append((a, b))
    return dist, parent


class Planner:
    def __init__(self, grid: OccGrid, lam=2.0, gain_radius=4.0, min_cluster=4, inflate=2, loc_range=np.inf, loc_weight=3.0):
        """`loc_range`: distance from mapped structure beyond which scan matching becomes poorly
        constrained (a fraction of the fog-limited sensing range). Cells farther than that cost more,
        so in fog the planned paths stay near walls and objects (localisability-aware planning)."""
        self.g, self.lam, self.min_cluster, self.inflate = grid, lam, min_cluster, inflate
        self.loc_range, self.loc_weight = loc_range, loc_weight
        k = int(gain_radius / grid.res)
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        self.disc = (xx ** 2 + yy ** 2 <= k * k).astype(float)

    def reach(self, xy):
        """Traversable mask and shortest-path field from xy. Returns None if the robot is boxed in."""
        g = self.g
        occ, free = g.occ, g.free
        blocked = ndimage.binary_dilation(occ, iterations=self.inflate)
        trav = free & ~blocked
        i, j = g.cell(xy)
        start = (int(np.clip(i[0], 0, g.nx - 1)), int(np.clip(j[0], 0, g.ny - 1)))
        if not trav[start]:                      # escape from an inflated cell
            ii, jj = np.nonzero(trav)
            if len(ii) == 0:
                return None
            k = np.argmin((ii - start[0]) ** 2 + (jj - start[1]) ** 2)
            if (ii[k] - start[0]) ** 2 + (jj[k] - start[1]) ** 2 > 36:
                return None
            start = (int(ii[k]), int(jj[k]))
        mult = None
        if np.isfinite(self.loc_range) and occ.any():
            d_occ = ndimage.distance_transform_edt(~occ) * g.res
            mult = 1.0 + self.loc_weight * np.clip((d_occ - self.loc_range) / self.loc_range, 0.0, 3.0)
        dist, parent = _bfs(trav, start, mult)
        return start, dist, parent, trav, ~(occ | free)

    def _path(self, cell, start, parent):
        path, cur = [cell], cell
        while cur != start:
            cur = tuple(parent[cur])
            path.append(cur)
        return np.array([self.g.center(a, b) for a, b in path[::-1]])

    def candidates(self, xy):
        """Frontier clusters reachable from xy: list of dict(cell, pos, cost_m, gain, path)."""
        g = self.g
        rc = self.reach(xy)
        if rc is None:
            return []
        start, dist, parent, trav, unknown = rc
        near_unknown = ndimage.binary_dilation(unknown, structure=np.ones((3, 3)))
        frontier = trav & near_unknown & np.isfinite(dist)
        lab, n = ndimage.label(frontier, structure=np.ones((3, 3)))
        gain_map = ndimage.convolve(unknown.astype(float), self.disc, mode="constant", cval=0.0)
        out = []
        for c in range(1, n + 1):
            ii, jj = np.nonzero(lab == c)
            if len(ii) < self.min_cluster:
                continue
            k = np.argmin((ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2)
            cell = (int(ii[k]), int(jj[k]))
            path = self._path(cell, start, parent)
            out.append(dict(cell=cell, pos=g.center(*cell), cost=dist[cell] * g.res,
                            gain=float(gain_map[cell]), path=path, trav=trav))
        return out

    def route(self, xy, targets):
        """Cheapest reachable inspection viewpoint (snapped to a traversable cell within 1 m)."""
        rc = self.reach(xy)
        if rc is None:
            return None
        start, dist, parent, trav, _ = rc
        g, best = self.g, None
        for vp in targets:
            i, j = g.cell(vp["pos"])
            i, j = int(i[0]), int(j[0])
            cand = [(a, b) for a in range(i - 2, i + 3) for b in range(j - 2, j + 3)
                    if 0 <= a < g.nx and 0 <= b < g.ny and np.isfinite(dist[a, b])]
            if not cand:
                continue
            cell = min(cand, key=lambda q: (q[0] - i) ** 2 + (q[1] - j) ** 2)
            if best is None or dist[cell] < best[0]:
                best = (dist[cell], cell, vp)
        if best is None:
            return None
        return dict(cell=best[1], pos=g.center(*best[1]), vp=best[2], cost=best[0] * g.res,
                    path=self._path(best[1], start, parent), trav=trav, inspect=True)

    def assign(self, robots_xy, claimed=(), radius=7.0, avoid=(), avoid_radius=2.0):
        """Greedy sequential assignment. `claimed` are goals already taken by teammates; `avoid` are
        frontier goals that were already visited without clearing them (unobservable pockets)."""
        cands = {r: [c for c in self.candidates(xy)
                     if all(np.linalg.norm(c["pos"] - a) > avoid_radius for a in avoid)]
                 for r, xy in robots_xy.items()}
        goals, taken = {}, [np.asarray(c) for c in claimed]
        for _ in robots_xy:
            best = (None, None, -np.inf)
            for r, cs in cands.items():
                if r in goals:
                    continue
                for c in cs:
                    disc = 1.0
                    for q in taken:
                        disc *= np.clip(np.linalg.norm(c["pos"] - q) / radius, 0.0, 1.0)
                    u = c["gain"] * disc - self.lam * c["cost"]
                    if u > best[2]:
                        best = (r, c, u)
            if best[0] is None:
                break
            goals[best[0]] = best[1]
            taken.append(best[1]["pos"])
        return goals


def object_viewpoints(grid: OccGrid, max_extent=5.0, standoff=2.5, n_views=2):
    """Inspection viewpoints around compact occupied blobs (candidate objects; walls are too large).

    Detection-driven active perception: each candidate is observed from `n_views` bearings so that
    every vertical face is seen at short range, which matters most when fog limits the sensing range.
    """
    lab, n = ndimage.label(grid.occ)                      # 4-connectivity keeps objects apart from walls
    out = []
    for c, sl in enumerate(ndimage.find_objects(lab), start=1):
        ext = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * grid.res
        ii, jj = np.nonzero(lab[sl] == c)
        if ext > max_extent or len(ii) < 2:               # walls are too large, single cells are thin poles
            continue
        ctr = grid.center(ii.mean() + sl[0].start, jj.mean() + sl[1].start) 
        rad = 0.5 * ext + standoff
        for a in np.arange(n_views) * 2 * np.pi / n_views + 0.5:
            out.append((ctr + rad * np.array([np.cos(a), np.sin(a)]), ctr))   # two views per centre share `ctr`
    return out


def shortcut(path, trav, grid, step=0.25):
    """Greedy line-of-sight path shortening on the traversable mask."""
    if len(path) <= 2:
        return path
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            n = max(2, int(np.linalg.norm(path[j] - path[i]) / step))
            seg = path[i] + np.linspace(0, 1, n)[:, None] * (path[j] - path[i])
            a, b = grid.cell(seg)
            if trav[a.clip(0, grid.nx - 1), b.clip(0, grid.ny - 1)].all():
                break
            j -= 1
        out.append(path[j])
        i = j
    return np.array(out)


def carrot(path, xy, lookahead=1.6):
    """Point `lookahead` metres ahead of the closest point on a polyline."""
    if len(path) == 1:
        return path[0]
    seg = np.diff(path, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    best_s, best_d = 0.0, np.inf
    for k in range(len(seg)):
        if L[k] < 1e-9:
            continue
        u = np.clip(np.dot(xy - path[k], seg[k]) / L[k] ** 2, 0, 1)
        d = np.linalg.norm(xy - (path[k] + u * seg[k]))
        if d < best_d:
            best_d, best_s = d, cum[k] + u * L[k]
    s = min(best_s + lookahead, cum[-1])
    k = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
    return path[k] + (s - cum[k]) / max(L[k], 1e-9) * seg[k]
