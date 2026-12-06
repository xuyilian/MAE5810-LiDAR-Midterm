"""Fog-level and obstacle-level scenarios: closed-loop missions with playback logs.

    python scenarios.py sweep                      # fog sweep + obstacle sweep (single and collab, seeds 1-2)
    python scenarios.py sweep --only fog --seeds 1
    python scenarios.py custom --visibility 40     # any fog level [m]; add --density dense, --mode single
    python scenarios.py custom --density extreme   # clear air, densest obstacle layout
    python scenarios.py grid                       # every fog level in GRID_FOG with every obstacle level (seed 1)

Fog scenario:       medium obstacle layout, visibility from clear air down to 12 m.
Obstacle scenario:  clear air, 3 to 19 cuboid targets (plus as many distractors).
Everything else (robot, sensor, controller, planner, wind) is held fixed, so a change in the
results is caused by the varied condition. Each run is written to data/scenarios/<name>.json
with its metrics and a compact playback log; make_scenario_media.py turns them into the
interactive explorer, figures and videos.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from collab import world
from collab.mission import run_mission
from collab.sensor import drone_lidar_config, resolve_environment
from lidar_project import api

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "scenarios")

FOG_LEVELS = ["clear", 200, 100, 70, 50, 35, 25, 18, 12]          # visibility [m]
OBSTACLE_LEVELS = ["very_sparse", "sparse", "medium", "dense", "very_dense", "extreme"]
GRID_FOG = ["clear", 100, 50, 25, 12]                              # fog levels crossed with every obstacle level
MODES = ["single", "collab"]
FRAME_DT = 2.0                                                     # playback frame spacing [s]


def env_name(v):
    return resolve_environment(v)[0]


def run_name(mode, density, env, seed):
    return f"{mode}__{density}__{env_name(env)}__seed{seed}"


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


MAX_POINTS = 16000          # LiDAR map points kept per mission for playback (both robots together)


def compact_log(res):
    """Playback log small enough to embed in a web page, with full 3D geometry.

    grid:    per frame, the cells whose class changed (index * 4 + class; 0 free, 1 unknown, 2 occupied), uint16
    frames:  true position [x, y, z] of each robot and its current goal, every FRAME_DT seconds
    points:  LiDAR map points in the optimised map frame, 0.25 m voxels with 0.3 m < z < 3.5 m, int16 decimetres
             (xyz) with the time the voxel was first mapped (t, half seconds), sorted by t; at most MAX_POINTS
    objects: ground-truth scene objects (boxes, cylinders, spheres) in 3D; dets / truth: 3D oriented boxes
    """
    lg = res["_log"]
    frames, last_t = [], -1e9
    for f in lg["frames"]:
        if f["t"] - last_t >= FRAME_DT - 1e-6 or f is lg["frames"][-1]:
            frames.append(f)
            last_t = f["t"]
    prev = np.ones(0, np.int16)
    grid, track = [], []
    r3 = lambda v: [round(float(x), 2) for x in v]
    for f in frames:
        L = list(f["grid"].values())[0].astype(float) / 10.0
        cls = np.where(L < -0.3, 0, np.where(L > 0.6, 2, 1)).astype(np.int16).T.ravel()   # row = y
        changed = np.flatnonzero(cls != prev) if len(prev) else np.flatnonzero(cls != 1)
        grid.append(_b64((changed * 4 + cls[changed]).astype(np.uint16)))
        prev = cls
        track.append(dict(t=f["t"], p={n: r3(f["true"][n]) for n in f["true"]},
                          g={n: (None if f["goal"][n] is None else r3(f["goal"][n][:2])) for n in f["goal"]}))
    vox = {n: {} for n in res["path_len"]}
    for kf in sorted(lg["keyframes"], key=lambda k: k["t"]):
        P = kf["pts"]
        P = P[(P[:, 2] > 0.3) & (P[:, 2] < 3.5)]
        seen = vox[kf["robot"]]
        for key in map(tuple, np.floor(P / 0.25).astype(int)):
            seen.setdefault(key, kf["t"])
    total = sum(len(v) for v in vox.values())
    keep = min(1.0, MAX_POINTS / max(total, 1))
    rng = np.random.default_rng(0)
    pts = {}
    for n, seen in vox.items():
        if not seen:
            pts[n] = dict(xyz="", t="", n_voxels=0)
            continue
        k = np.array(list(seen.keys()), float)
        t = np.array(list(seen.values()))
        m = rng.random(len(k)) < keep
        k, t = k[m], t[m]
        o = np.argsort(t, kind="stable")
        xyz = np.round((k[o] + 0.5) * 2.5).astype(np.int16)                  # decimetres
        pts[n] = dict(xyz=_b64(xyz), t=_b64(np.round(t[o] * 2).astype(np.uint16)), n_voxels=len(seen))
    objs = []
    for o in lg["objects"][world.N_STRUCTURE:]:
        if o["type"] == "box":
            objs.append(dict(k="box", c=r3(o["center"]), s=r3(o["size"]), yaw=float(np.radians(o["yaw_deg"])),
                             label=o["label"], mat=o.get("material", "")))
        elif o["type"] == "cylinder":
            objs.append(dict(k="circle", c=r3(o["base"]), r=o["radius"], h=o["height"], label=o["label"]))
        else:
            objs.append(dict(k="sphere", c=r3(o["center"]), r=o["radius"], label=o["label"]))
    box = lambda d: dict(c=r3(d["center"]), s=r3(d["size"]), yaw=round(float(d["yaw"]), 4))
    return dict(grid_shape=[80, 120], grid_origin=[-2.0, -2.0], grid_res=0.5, frames=track, grid=grid,
                points=pts, objects=objs, dets=[box(d) for d in lg["dets"]], truth=[box(d) for d in lg["truth"]])


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def run_one(args):
    mode, density, env, seed, scenario = args
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, run_name(mode, density, env, seed) + ".json")
    if os.path.exists(path):
        r = json.load(open(path))
        r["scenarios"] = sorted(set(r.get("scenarios", [])) | {scenario})
        json.dump(r, open(path, "w"))
        return r
    res = run_mission(mode, density, seed, env, log=True)
    out = _clean(res)
    out["playback"] = compact_log(res)
    cfg = drone_lidar_config(res["visibility_m"])
    out["r_eff"] = float(min(api.max_range_estimate(cfg, 0.2), cfg.max_range_m))   # fog-limited range, 20 % target
    out["n_cuboids"], out["n_distractors"] = world.DENSITY[density]
    out["scenarios"] = [scenario]
    json.dump(out, open(path, "w"))
    return out


def jobs(only=None, seeds=(1, 2)):
    out = []
    if only in (None, "fog"):
        out += [(m, "medium", v, s, "fog") for s in seeds for v in FOG_LEVELS for m in MODES]
    if only in (None, "obstacles"):
        out += [(m, d, "clear", s, "obstacles") for s in seeds for d in OBSTACLE_LEVELS for m in MODES]
    # the shared case (medium, clear air) appears in both sweeps; run it once
    seen, uniq = {}, []
    for j in out:
        k = run_name(*j[:4])
        if k in seen:
            continue
        seen[k] = True
        uniq.append(j)
    return uniq


def report(r):
    d, m = r["detection"], r["map"]
    return (f"{r['mode']:7s} {r['density']:11s} {r['env']:13s} seed {r['seed']}: time {r['t_end']:5.0f} s  "
            f"t95 {r['t95']:5.0f} s  completeness {m['completeness']:.3f}  map RMSE {m['rmse']:.3f} m  "
            f"ATE {r['ate_rmse']:.3f} m  recall {d['recall']:.2f}  precision {d['precision']:.2f}  "
            f"false returns {100 * r['false_rate_raw']:.2f} % -> {100 * r['false_rate_filtered']:.3f} %  "
            f"collisions {r['collisions']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sw = sub.add_parser("sweep")
    sw.add_argument("--only", choices=["fog", "obstacles"])
    sw.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    sw.add_argument("--workers", type=int, default=os.cpu_count())
    gd = sub.add_parser("grid")
    gd.add_argument("--fog", nargs="+", default=None, help="visibilities in metres (or clear); default GRID_FOG")
    gd.add_argument("--seeds", type=int, nargs="+", default=[1])
    gd.add_argument("--workers", type=int, default=os.cpu_count())
    cu = sub.add_parser("custom")
    cu.add_argument("--visibility", default="clear", help="visibility in metres, or clear/light_fog/moderate_fog/dense_fog")
    cu.add_argument("--density", default="medium", choices=list(world.DENSITY))
    cu.add_argument("--mode", default="both", choices=["single", "collab", "both"])
    cu.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "grid":
        num = lambda v: v if v == "clear" else float(v)
        fog = GRID_FOG if a.fog is None else [num(v) for v in a.fog]
        todo = [(m, d, v, s, "grid") for s in a.seeds for d in OBSTACLE_LEVELS for v in fog for m in MODES]
    elif a.cmd == "sweep":
        todo = jobs(a.only, tuple(a.seeds))
    if a.cmd in ("grid", "sweep"):
        print(f"{len(todo)} missions", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(run_one, todo):
                print(report(r), flush=True)
    else:
        v = a.visibility
        try:
            v = float(v)
        except ValueError:
            pass
        modes = MODES if a.mode == "both" else [a.mode]
        with ProcessPoolExecutor(len(modes)) as ex:
            for r in ex.map(run_one, [(m, a.density, v, a.seed, "custom") for m in modes]):
                print(report(r), flush=True)
        print("rebuild the explorer with: python make_scenario_media.py")


if __name__ == "__main__":
    main()
