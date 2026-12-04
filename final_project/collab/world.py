"""Arena generation, exact surface distance, and ground-truth surface samples.

Scenes are lists of the base repository's object dictionaries (plane, box,
cylinder, sphere) so they feed `lidar_project.api.build_scene` unchanged.
"""
from __future__ import annotations

import numpy as np

from lidar_project import api

ARENA = (56.0, 36.0)          # x, y extent [m]
WALL_H = 6.0
START = {"A": (3.0, 6.0, 0.0), "B": (3.0, 12.0, 0.0)}   # x, y, yaw
# cuboids, distractors. New levels are appended so the layouts of the original three stay unchanged
# (the layout seed uses the level's position in this dict).
DENSITY = {"sparse": (5, 4), "medium": (9, 8), "dense": (13, 12),
           "very_sparse": (3, 2), "very_dense": (16, 15), "extreme": (19, 18)}
CUBOID_MATERIALS = ["concrete", "wood", "white_paint", "brick", "car_paint_black"]


def _box(label, x, y, sx, sy, h, yaw=0.0, material="concrete"):
    return dict(type="box", label=label, center=[x, y, h / 2], size=[sx, sy, h],
                yaw_deg=float(yaw), material=material)


# short cross walls ("stubs", centre x, y, size x, y): they give scan matching constraints along the bays
_STUBS = [(14, 8, 6, 0.4), (14, 18, 6, 0.4), (28, 18, 6, 0.4), (28, 30, 6, 0.4), (42, 8, 6, 0.4), (42, 18, 6, 0.4),
          (1.5, 18, 3, 0.4), (1.5, 30, 3, 0.4), (54.5, 18, 3, 0.4), (54.5, 30, 3, 0.4),
          (7, 1.5, 0.4, 3), (49, 1.5, 0.4, 3), (21, 34.5, 0.4, 3), (35, 34.5, 0.4, 3)]


def structure():
    """Ground, four outer walls, three interior partitions with door gaps, and cross-wall stubs."""
    X, Y, t = ARENA[0], ARENA[1], 0.4
    return [
        dict(type="plane", label="ground", point=[0, 0, 0], normal=[0, 0, 1], material="asphalt"),
        _box("wall_south", X / 2, -t / 2, X + 2 * t, t, WALL_H),
        _box("wall_north", X / 2, Y + t / 2, X + 2 * t, t, WALL_H),
        _box("wall_west", -t / 2, Y / 2, t, Y, WALL_H),
        _box("wall_east", X + t / 2, Y / 2, t, Y, WALL_H),
        _box("partition_1", 14.0, 12.0, t, 24.0, WALL_H, material="brick"),
        _box("partition_2", 28.0, 24.0, t, 24.0, WALL_H, material="brick"),
        _box("partition_3", 42.0, 12.0, t, 24.0, WALL_H, material="brick"),
    ] + [_box(f"stub_{i}", x, y, sx, sy, WALL_H, material="brick") for i, (x, y, sx, sy) in enumerate(_STUBS)]


N_STRUCTURE = 8 + len(_STUBS)  # ground + 4 outer walls + 3 partitions + stubs

_WALL_SEGS = np.array([  # 2D wall centre lines used for placement clearance
    [0, 0, 56, 0], [0, 36, 56, 36], [0, 0, 0, 36], [56, 0, 56, 36],
    [14, 0, 14, 24], [28, 12, 28, 36], [42, 0, 42, 24]]
    + [[x - sx / 2, y, x + sx / 2, y] if sx > sy else [x, y - sy / 2, x, y + sy / 2] for x, y, sx, sy in _STUBS], float)


def _seg_dist(p, seg):
    a, b = seg[:2], seg[2:]
    ab = b - a
    s = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return float(np.linalg.norm(p - (a + s * ab)))


def make_scene(density="medium", layout_seed=1):
    """Random cuboids (targets) and distractors with guaranteed clearances.

    About one third of the cuboids are pushed close to a wall (0.9 m gap) so
    one or two faces can never be observed: these are the partial-occlusion cases.
    """
    rng = np.random.default_rng(1000 + layout_seed + 17 * list(DENSITY).index(density))
    n_cub, n_dis = DENSITY[density]
    placed, objs = [], []   # placed: (x, y, bounding radius)

    def try_place(r, near_wall):
        for _ in range(4000):
            p = np.array([rng.uniform(1.5, ARENA[0] - 1.5), rng.uniform(1.5, ARENA[1] - 1.5)])
            dw = min(_seg_dist(p, s) for s in _WALL_SEGS) - 0.2
            if near_wall:
                if not (r + 0.9 <= dw <= r + 1.2):
                    continue
            elif dw < r + 2.2:
                continue
            if any(np.hypot(p[0] - sx, p[1] - sy) < 5.0 for sx, sy, _ in START.values()):
                continue
            if any(np.hypot(p[0] - q[0], p[1] - q[1]) < r + q[2] + 2.6 for q in placed):
                continue
            placed.append((p[0], p[1], r))
            return p
        raise RuntimeError("scene generation failed; lower the density")

    for i in range(n_cub):
        L, W, H = rng.uniform(1.2, 3.0), rng.uniform(0.8, 2.0), rng.uniform(0.8, 1.8)
        near = (i % 3 == 2)
        p = try_place(0.5 * np.hypot(L, W), near)
        objs.append(_box(f"cuboid_{i}", p[0], p[1], L, W, H, rng.uniform(0, 180),
                         CUBOID_MATERIALS[i % len(CUBOID_MATERIALS)]))
    for i in range(n_dis):
        kind = i % 3
        if kind == 0:
            r, h = rng.uniform(0.5, 0.9), rng.uniform(1.0, 2.0)
            p = try_place(r, False)
            objs.append(dict(type="cylinder", label=f"barrel_{i}", base=[p[0], p[1], 0.0], radius=r,
                             height=h, material="wood"))
        elif kind == 1:
            r = rng.uniform(0.6, 0.9)
            p = try_place(r, False)
            objs.append(dict(type="sphere", label=f"sphere_{i}", center=[p[0], p[1], r], radius=r,
                             material="aluminium"))
        else:
            p = try_place(0.2, False)
            objs.append(dict(type="cylinder", label=f"pillar_{i}", base=[p[0], p[1], 0.0], radius=0.2,
                             height=4.0, material="concrete"))
    return structure() + objs


def build(objects):
    return api.build_scene({"objects": objects})


def cuboid_truth(objects):
    """Ground-truth target boxes: centre (3), size (3), yaw [rad]."""
    out = []
    for o in objects:
        if o["label"].startswith("cuboid_"):
            out.append(dict(label=o["label"], center=np.array(o["center"], float),
                            size=np.array(o["size"], float), yaw=np.radians(o["yaw_deg"]),
                            material=o["material"]))
    return out


# ---------------------------------------------------------------- distances
def _sdf(o, p):
    if o["type"] == "plane":
        n = np.asarray(o["normal"], float)
        return (p - np.asarray(o["point"], float)) @ (n / np.linalg.norm(n))
    if o["type"] == "box":
        R = api.rot_z(np.radians(o.get("yaw_deg", 0.0)))
        q = np.abs((p - np.asarray(o["center"], float)) @ R) - 0.5 * np.asarray(o["size"], float)
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
    if o["type"] == "sphere":
        return np.linalg.norm(p - np.asarray(o["center"], float), axis=1) - o["radius"]
    b = np.asarray(o["base"], float)
    d = np.stack([np.hypot(p[:, 0] - b[0], p[:, 1] - b[1]) - o["radius"],
                  np.abs(p[:, 2] - b[2] - 0.5 * o["height"]) - 0.5 * o["height"]], 1)
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)


def signed_distance(objects, p):
    """Signed distance from points (N,3) to the nearest object surface (negative inside)."""
    p = np.atleast_2d(np.asarray(p, float))
    return np.min(np.stack([_sdf(o, p) for o in objects]), axis=0)


def surface_distance(objects, p):
    return np.abs(signed_distance(objects, p))


# ---------------------------------------------------------------- surface samples
def surface_samples(objects, spacing=0.25, z_max=3.5):
    """Observable ground-truth surface points (arena interior, z <= z_max) and their object index."""
    pts, ids = [], []
    for k, o in enumerate(objects):
        if o["type"] == "plane":
            g = np.mgrid[spacing:ARENA[0]:2 * spacing, spacing:ARENA[1]:2 * spacing].reshape(2, -1).T
            s = np.column_stack([g, np.zeros(len(g))])
        elif o["type"] == "box":
            h = 0.5 * np.asarray(o["size"], float)
            R = api.rot_z(np.radians(o.get("yaw_deg", 0.0)))
            faces = []
            for ax in range(3):
                for sgn in (-1, 1):
                    if ax == 2 and sgn < 0:
                        continue
                    u, v = [a for a in range(3) if a != ax]
                    gu = np.arange(-h[u] + spacing / 2, h[u], spacing)
                    gv = np.arange(-h[v] + spacing / 2, h[v], spacing)
                    G = np.array(np.meshgrid(gu, gv)).reshape(2, -1).T
                    f = np.zeros((len(G), 3))
                    f[:, u], f[:, v], f[:, ax] = G[:, 0], G[:, 1], sgn * h[ax]
                    faces.append(f)
            s = np.vstack(faces) @ R.T + np.asarray(o["center"], float)
        elif o["type"] == "sphere":
            n = max(40, int(4 * np.pi * o["radius"] ** 2 / spacing ** 2))
            i = np.arange(n) + 0.5
            ph, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
            s = o["radius"] * np.column_stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)])
            s = s + np.asarray(o["center"], float)
        else:
            r, hgt, b = o["radius"], o["height"], np.asarray(o["base"], float)
            na = max(8, int(2 * np.pi * r / spacing))
            a = np.linspace(0, 2 * np.pi, na, endpoint=False)
            zz = np.arange(spacing / 2, hgt, spacing)
            A, Z = np.meshgrid(a, zz)
            side = np.column_stack([r * np.cos(A.ravel()), r * np.sin(A.ravel()), Z.ravel()])
            g = np.mgrid[-r:r + 1e-9:spacing, -r:r + 1e-9:spacing].reshape(2, -1).T
            g = g[np.hypot(g[:, 0], g[:, 1]) <= r]
            s = np.vstack([side, np.column_stack([g, np.full(len(g), hgt)])]) + b
        pts.append(s)
        ids.append(np.full(len(s), k))
    pts, ids = np.vstack(pts), np.concatenate(ids)
    keep = ((pts[:, 0] > -0.01) & (pts[:, 0] < ARENA[0] + 0.01) & (pts[:, 1] > -0.01)
            & (pts[:, 1] < ARENA[1] + 0.01) & (pts[:, 2] <= z_max) & (pts[:, 2] > -0.01))
    pts, ids = pts[keep], ids[keep]
    # drop samples buried in another object (e.g. ground under a box, wall ends)
    buried = np.zeros(len(pts), bool)
    probe = pts + np.where(pts[:, 2:3] < 1e-6, [[0.0, 0.0, 0.05]], [[0.0, 0.0, 0.0]])  # lift ground samples
    for k, o in enumerate(objects):
        buried |= (ids != k) & (_sdf(o, probe) < -0.02)
    return pts[~buried], ids[~buried]
