"""Report figures and summary tables from data/runs/*.json, data/studies.json and data/video/*.pkl.

    python make_figures.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "outputs", "figures")
MODES = ["single", "independent", "collab"]
MODE_LABEL = {"single": "single quadcopter", "independent": "two, independent + post-fusion", "collab": "two, collaborative"}
MODE_COL = {"single": "#8a8f98", "independent": "#3b7dd8", "collab": "#d1582a"}
ENVS = ["clear", "light_fog", "moderate_fog", "dense_fog"]
ENV_LABEL = {"clear": "clear", "light_fog": "100 m", "moderate_fog": "50 m", "dense_fog": "25 m"}
DENS = ["sparse", "medium", "dense"]
W = 7.2

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titlelocation": "left", "xtick.direction": "out",
                     "ytick.direction": "out", "font.family": "DejaVu Sans"})


def load_runs():
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, "data", "runs", "*.json")))]


def get(r, key):
    if key == "path_total":
        return sum(r["path_len"].values())
    cur = r
    for k in key.split("."):
        cur = cur[k]
    return np.nan if cur is None else cur


def sel(runs, **kw):
    kw.setdefault("inspect", True)
    return [r for r in runs if all(r[k] == v for k, v in kw.items())]


def letter(ax, s):
    ax.text(-0.16, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def strip(ax, runs, groups, gkey, key, scale=1.0, fixed=None):
    """Seeds as dots, mean as a horizontal tick, one colour per system mode."""
    fixed = fixed or {}
    for gi, g in enumerate(groups):
        for mi, m in enumerate(MODES):
            vals = np.array([get(r, key) for r in sel(runs, mode=m, **{gkey: g}, **fixed)], float) * scale
            x = gi + (mi - 1) * 0.24
            ok = np.isfinite(vals)
            ax.plot(np.full(ok.sum(), x), vals[ok], "o", ms=3.2, color=MODE_COL[m], alpha=0.55, mec="none", zorder=3)
            if ok.any():
                ax.plot([x - 0.09, x + 0.09], [vals[ok].mean()] * 2, "-", lw=1.8, color=MODE_COL[m], zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.margins(x=0.08, y=0.12)


def mode_legend(fig, y=1.0):
    h = [plt.Line2D([], [], marker="o", ls="-", lw=1.8, ms=4, color=MODE_COL[m], label=MODE_LABEL[m]) for m in MODES]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=3, columnspacing=1.6)


def panel_grid(runs, specs, groups, gkey, glabels, fixed, name, ncols=3, xlabel=None):
    nrows = int(np.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, 2.25 * nrows), squeeze=False)
    for k, (ax, (key, title, ylabel, scale)) in enumerate(zip(axes.ravel(), specs)):
        strip(ax, runs, groups, gkey, key, scale, fixed)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticklabels(glabels if k >= len(specs) - ncols else [""] * len(groups))
        if xlabel and k >= len(specs) - ncols:
            ax.set_xlabel(xlabel)
        if ylabel == "%" and ("Recall" in title or "Precision" in title):
            ax.set_ylim(80, 102)
        letter(ax, "abcdefghi"[k])
    for ax in axes.ravel()[len(specs):]:
        ax.axis("off")
    mode_legend(fig, 0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.98), w_pad=1.6, h_pad=1.4)
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def fig_coverage(runs):
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.3), sharey=True)
    tg = np.arange(0, 400, 1.0)
    for ax, e in zip(axes, ENVS):
        for m in MODES:
            cur = []
            for r in sel(runs, mode=m, env=e, density="medium"):
                t, c = r["coverage_curve"]
                cur.append(np.interp(tg, t, c, right=c[-1]))
                ax.plot(t, 100 * np.array(c), "-", lw=0.6, color=MODE_COL[m], alpha=0.35)
            if cur:
                ax.plot(tg, 100 * np.mean(cur, axis=0), "-", lw=1.8, color=MODE_COL[m])
        ax.set_title("clear air" if e == "clear" else f"fog, visibility {ENV_LABEL[e]}")
        ax.set_xlim(0, 200)
        ax.set_ylim(0, 102)
        ax.set_xlabel("time (s)")
        ax.axhline(95, color="0.6", lw=0.6, ls=":")
    axes[0].set_ylabel("observable area mapped (%)")
    mode_legend(fig, 0.97)
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=0.6)
    fig.savefig(os.path.join(FIG, "coverage_vs_time.png"))
    plt.close(fig)


def fig_sensor(st):
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.6))
    ax = axes[0, 0]
    env = st["environment"]
    a = np.array([e["alpha"] for e in env])
    for name, c, lab in (("wood", "#d1582a", "wood, ρ = 0.45"), ("concrete", "#30343b", "concrete, ρ = 0.30"),
                         ("asphalt", "#3b7dd8", "asphalt, ρ = 0.10")):
        ax.plot(a, [e[f"rmax_theory_{name}"] for e in env], "-", color=c, lw=1.2, label=lab)
        ax.plot(a, [e[f"rmax_sim_{name}"] for e in env], "o", color=c, ms=3.5, mfc="none")
    ax.set_xscale("log"); ax.set_xlabel("extinction α (1/m)"); ax.set_ylabel("max. detection range (m)")
    ax.set_title("Detection range"); ax.legend(loc="lower left", fontsize=7)
    ax.set_xticks([1e-3, 1e-2, 1e-1]); ax.minorticks_off()
    ax = axes[0, 1]
    V = np.array([e["visibility"] or 2e4 for e in env], float)
    fogv = [e for e in env if e["visibility"] and e["visibility"] <= 100]
    Vf = [e["visibility"] for e in fogv]
    ax.plot(Vf, [100 * e["pfa_theory"] for e in fogv], "-", color="#30343b", lw=1.2, label="model")
    ax.plot(Vf, [100 * e["pfa_sim"] for e in fogv], "o", color="#d1582a", ms=3.5, mfc="none", label="simulated, raw")
    ax.plot(Vf, [100 * e["pfa_after_filter"] for e in fogv], "s", color="#3b7dd8", ms=3, label="simulated, filtered")
    ax.set_xlabel("visibility V (m)"); ax.set_ylabel("false returns (% of beams)"); ax.set_title("Fog backscatter")
    ax.legend(loc="upper right", fontsize=7)
    ax = axes[0, 2]
    for Vv, c in ((None, "#30343b"), (40, "#3b7dd8"), (20, "#d1582a")):
        rows = [r for r in st["range_noise"] if r["visibility"] == Vv]
        ax.plot([r["range"] for r in rows], [100 * r["sigma_theory"] for r in rows], "-", color=c, lw=1.2,
                label="clear" if Vv is None else f"V = {Vv} m")
        ok = [r for r in rows if r["sigma_sim"] is not None]
        ax.plot([r["range"] for r in ok], [100 * r["sigma_sim"] for r in ok], "o", color=c, ms=3.5, mfc="none")
    ax.set_xlabel("range (m)"); ax.set_ylabel("range noise σ (cm)"); ax.set_title("Range noise"); ax.legend(fontsize=7)
    ax.set_ylim(0, 6)
    ax = axes[1, 0]
    d = st["pose"]["distance"]
    ax.plot([r["distance"] for r in d], [r["n"] for r in d], "o-", color="#30343b", ms=3.5, lw=1, label="simulated")
    ax.plot([r["distance"] for r in d], [r["n_pred_front"] for r in d], "--", color="#d1582a", lw=1, label="solid-angle estimate")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("distance to cuboid (m)"); ax.set_ylabel("returns on cuboid")
    ax.set_xticks([3, 6, 12, 24]); ax.set_xticklabels(["3", "6", "12", "24"]); ax.minorticks_off()
    ax.set_title("Robot position"); ax.legend(fontsize=7)
    ax = axes[1, 1]
    v = [r for r in st["velocity"] if r["yaw_rate"] == 0]
    ax.plot([r["speed"] for r in v], [100 * r["err_raw_mean"] for r in v], "o-", color="#d1582a", ms=3.5, lw=1, label="raw scan")
    ax.plot([r["speed"] for r in v], [100 * r["err_deskew_mean"] for r in v], "s-", color="#3b7dd8", ms=3, lw=1, label="de-skewed")
    ax.set_xlabel("speed (m/s)"); ax.set_ylabel("mean point error (cm)"); ax.set_title("Robot velocity (scan skew)"); ax.set_ylim(0, None); ax.legend(fontsize=7)
    ax = axes[1, 2]
    mats = ["white_paint", "wood", "concrete", "brick", "car_paint_black"]
    for Vv, c, lab in ((None, "#30343b", "clear"), (40, "#3b7dd8", "V = 40 m"), (20, "#d1582a", "V = 20 m")):
        rows = {r["material"]: r for r in st["target"] if r["visibility"] == Vv and r["distance"] == 14.0}
        ax.plot(range(len(mats)), [rows[m]["n_mean"] for m in mats], "o-", color=c, ms=3.5, lw=1, label=lab)
    ax.set_xticks(range(len(mats))); ax.set_xticklabels(["white\n0.85", "wood\n0.45", "concr.\n0.30", "brick\n0.25", "black\n0.05"])
    ax.set_xlabel("target material, diffuse reflectance"); ax.set_ylabel("returns on cuboid at 14 m"); ax.set_ylim(0, None); ax.set_title("Target reflectance")
    ax.legend(fontsize=7)
    for k, ax in enumerate(axes.ravel()):
        letter(ax, "abcdef"[k])
    fig.tight_layout(w_pad=1.4, h_pad=1.6)
    fig.savefig(os.path.join(FIG, "sensor_dependencies.png"))
    plt.close(fig)


def fig_maps():
    from collab.metrics import _corners
    cases = [("collab", "clear", "Collaborative, clear air"), ("collab", "dense_fog", "Collaborative, dense fog (V = 25 m)")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9))
    for ax, (m, e, title) in zip(axes, cases):
        p = os.path.join(HERE, "data", "video", f"{m}__{e}.pkl")
        if not os.path.exists(p):
            continue
        r = pickle.load(open(p, "rb"))
        lg = r["_log"]
        P, C = [], []
        for n, c in (("A", "#1f6fb4"), ("B", "#d1582a")):
            Q = np.vstack([k["pts"][::4] for k in lg["keyframes"] if k["robot"] == n])
            Q = Q[(Q[:, 2] > 0.3) & (Q[:, 2] < 3.5)]
            P.append(Q); C += [c] * len(Q)
            tr = np.array([f["true"][n] for f in lg["frames"]])
            ax.plot(tr[:, 0], tr[:, 1], "-", lw=0.7, color=c, zorder=4)
        P, C = np.vstack(P), np.array(C)
        order = np.random.default_rng(0).permutation(len(P))[:120000]     # interleave so neither robot hides the other
        ax.scatter(P[order, 0], P[order, 1], s=0.15, c=C[order], alpha=0.5, linewidths=0, rasterized=True, zorder=2)
        for g in lg["truth"]:
            ax.add_patch(Polygon(_corners(np.array(g["center"]), np.array(g["size"]), g["yaw"]), closed=True, fill=False,
                                 ec="k", lw=0.8, ls="--", zorder=5))
        for b in lg["dets"]:
            ax.add_patch(Polygon(_corners(np.array(b["center"]), np.array(b["size"]), b["yaw"]), closed=True, fill=False,
                                 ec="#12a150", lw=1.4, zorder=6))
        d = r["detection"]
        ax.set_title(f"{title}: {d['tp']}/{r['n_truth']} cuboids, {d['fp']} false")
        ax.set_aspect("equal"); ax.set_xlim(-1, 57); ax.set_ylim(-1, 37); ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    h = [plt.Line2D([], [], color="#1f6fb4", lw=1, label="quadcopter A path / points"),
         plt.Line2D([], [], color="#d1582a", lw=1, label="quadcopter B path / points"),
         plt.Line2D([], [], color="k", lw=0.8, ls="--", label="true cuboid"),
         plt.Line2D([], [], color="#12a150", lw=1.4, label="detected cuboid")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(FIG, "fused_map_examples.png"))
    plt.close(fig)


def tables(runs):
    keys = [("t_done", "mission time (s)"), ("t95", "time to 95 % area (s)"), ("path_total", "total path (m)"),
            ("map.completeness", "map completeness"), ("map.completeness_objects", "object-surface completeness"),
            ("map.rmse", "map RMSE (m)"), ("ate_rmse", "trajectory RMSE (m)"), ("detection.recall", "recall"),
            ("detection.precision", "precision"), ("detection.iou", "3D IoU"), ("detection.loc_err", "localisation error (m)"),
            ("detection.yaw_err", "orientation error (deg)"), ("detection.dim_err", "dimension error (m)"),
            ("loops.inter", "inter-robot loop closures"), ("false_rate_raw", "false returns, raw"),
            ("false_rate_filtered", "false returns, filtered"), ("collisions", "collision samples")]
    rows = []
    for dens, env in [("medium", e) for e in ENVS] + [("sparse", "clear"), ("dense", "clear")]:
        for m in MODES:
            rs = sel(runs, mode=m, env=env, density=dens)
            if not rs:
                continue
            row = dict(density=dens, env=env, mode=m, n=len(rs))
            for k, lab in keys:
                v = np.array([get(r, k) for r in rs], float)
                row[lab] = round(float(np.nanmean(v)), 4) if np.isfinite(v).any() else ""
                row[lab + " sd"] = round(float(np.nanstd(v)), 4) if np.isfinite(v).any() else ""
            rows.append(row)
    with open(os.path.join(HERE, "data", "summary_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return rows


def main():
    os.makedirs(FIG, exist_ok=True)
    runs = load_runs()
    env_fixed, den_fixed = dict(density="medium"), dict(env="clear")
    envl = [ENV_LABEL[e] for e in ENVS]
    panel_grid(runs, [("t_done", "Mission time", "s", 1), ("t95", "Time to map 95 % of area", "s", 1),
                      ("path_total", "Total distance flown", "m", 1),
                      ("map.completeness_objects", "Object-surface completeness", "%", 100),
                      ("map.rmse", "Map surface error (RMSE)", "cm", 100), ("ate_rmse", "Trajectory error (RMSE)", "cm", 100)],
               ENVS, "env", envl, env_fixed, "mapping_vs_environment.png", xlabel="visibility")
    panel_grid(runs, [("detection.recall", "Recall", "%", 100), ("detection.precision", "Precision", "%", 100),
                      ("detection.iou", "3D IoU of matched cuboids", "", 1),
                      ("detection.loc_err", "Localisation error", "cm", 100),
                      ("detection.yaw_err", "Orientation error", "deg", 1), ("detection.dim_err", "Dimension error", "cm", 100)],
               ENVS, "env", envl, env_fixed, "detection_vs_environment.png", xlabel="visibility")
    panel_grid(runs, [("t_done", "Mission time", "s", 1), ("map.completeness_objects", "Object-surface completeness", "%", 100),
                      ("ate_rmse", "Trajectory error (RMSE)", "cm", 100), ("detection.recall", "Recall", "%", 100),
                      ("detection.iou", "3D IoU of matched cuboids", "", 1), ("detection.loc_err", "Localisation error", "cm", 100)],
               DENS, "density", ["sparse\n5 cuboids", "medium\n9 cuboids", "dense\n13 cuboids"], den_fixed,
               "performance_vs_clutter.png")
    fig_coverage(runs)
    sp = os.path.join(HERE, "data", "studies.json")
    if os.path.exists(sp):
        fig_sensor(json.load(open(sp)))
    fig_maps()
    tables(runs)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
