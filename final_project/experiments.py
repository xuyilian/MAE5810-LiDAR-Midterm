"""Run the evaluation matrix and write one JSON per run plus a summary CSV.

    python experiments.py                 # full matrix (54 runs)
    python experiments.py --quick         # one seed
    python experiments.py --workers 4

Study 1 (environment): 3 modes x 4 visibility levels x 3 seeds, medium obstacle density.
Study 2 (clutter):     3 modes x {sparse, dense} x 2 seeds, clear air (medium/clear is shared with study 1).
Study 3 (ablation):    collaborative mode without the object-inspection phase, clear and dense fog, 3 seeds.
Each seed changes the object layout, the sensor/IMU noise and the wind.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from collab.mission import run_mission

MODES = ["single", "independent", "collab"]
ENVS = ["clear", "light_fog", "moderate_fog", "dense_fog"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "runs")


def matrix(seeds=(1, 2, 3)):
    runs = [(m, "medium", s, e, True) for e in ENVS for m in MODES for s in seeds]
    runs += [(m, d, s, "clear", True) for d in ("sparse", "dense") for m in MODES for s in seeds[:2]]
    runs += [("collab", "medium", s, e, False) for e in ("clear", "dense_fog") for s in seeds]
    return runs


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
    mode, density, seed, env, inspect, out = args if len(args) == 6 else (*args, OUT)
    path = os.path.join(out, f"{mode}__{density}__{env}__seed{seed}{'' if inspect else '__noinspect'}.json")
    if os.path.exists(path):
        return json.load(open(path))
    res = _clean(run_mission(mode, density, seed, env, inspect=inspect))
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(path, "w"))
    return res


SUMMARY = ["mode", "density", "env", "seed", "inspect", "visibility_m", "completed", "t_done", "t_end", "t_explored", "n_viewpoints", "t90", "t95",
           "coverage_final", "ate_rmse", "ate_odom_rmse", "collisions", "false_rate_raw", "false_rate_filtered",
           "returns_per_scan"]


def summary_row(r):
    row = {k: r.get(k) for k in SUMMARY}
    row["path_total"] = sum(r["path_len"].values())
    row.update({f"map_{k}": v for k, v in r["map"].items()})
    row.update({f"det_{k}": v for k, v in r["detection"].items() if k != "matches"})
    row.update({f"loops_{k}": v for k, v in r["loops"].items()})
    row["reg_fail"] = r["frontend"]["reg_fail"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=None, help="write runs here instead of data/runs (e.g. to check reproducibility)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = os.path.abspath(a.out)
    runs = matrix((1,) if a.quick else (1, 2, 3))
    with ProcessPoolExecutor(a.workers) as ex:
        results = []
        for r in ex.map(run_one, [(*x, OUT) for x in runs]):
            results.append(r)
            print(f"{r['mode']:12s} {r['density']:7s} {r['env']:13s} seed {r['seed']} inspect={r['inspect']}  t95={r['t95']:.0f}s "
                  f"compl={r['map']['completeness']:.3f} recall={r['detection']['recall']:.2f}", flush=True)
    rows = [summary_row(r) for r in results]
    with open(os.path.join(os.path.dirname(OUT), "summary.csv" if not a.out else os.path.basename(OUT) + "_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
