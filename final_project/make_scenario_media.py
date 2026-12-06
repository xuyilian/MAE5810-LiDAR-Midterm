"""Figures, videos and the interactive explorer for the fog-level and obstacle-level scenarios.

    python make_scenario_media.py              # everything
    python make_scenario_media.py --no-video   # skip the MP4s

Reads data/scenarios/*.json (written by scenarios.py) and writes
    outputs/scenario_explorer.html             self-contained page: fog and obstacle sliders (any simulated
                                               combination), playback, results
    outputs/figures/fog_sweep_results.png
    outputs/figures/obstacle_sweep_results.png
    outputs/fog_scenarios.mp4, outputs/obstacle_scenarios.mp4
    data/scenario_summary.csv
"""
from __future__ import annotations

import argparse
import base64
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Polygon

from collab import world
from collab.metrics import _corners
from scenarios import FOG_LEVELS, OBSTACLE_LEVELS, env_name

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "outputs", "report_assets")      # sweep figures + results tables, kept for the report
MODE_COL = {"single": "#8a8f99", "collab": "#d1582a"}          # same as make_figures.py
MODE_NAME = {"single": "One quadcopter", "collab": "Two quadcopters, collaborative"}
ROBOT_COL = {"A": "#1f6fb4", "B": "#d1582a"}
OBST_NAME = {"very_sparse": "very sparse", "sparse": "sparse", "medium": "medium", "dense": "dense",
             "very_dense": "very dense", "extreme": "extreme"}

METRICS = [  # key, label, scale, unit, better
    ("t_end", "Mission time", 1, "s", "low"),
    ("t95", "Time to 95 % of area", 1, "s", "low"),
    ("map.completeness", "Map completeness", 100, "%", "high"),
    ("map.completeness_objects", "Object-surface completeness", 100, "%", "high"),
    ("map.rmse", "Map RMSE", 100, "cm", "low"),
    ("ate_rmse", "Trajectory RMSE", 100, "cm", "low"),
    ("detection.recall", "Cuboid recall", 100, "%", "high"),
    ("detection.precision", "Cuboid precision", 100, "%", "high"),
    ("detection.iou", "Mean 3D IoU", 100, "%", "high"),
    ("false_rate_raw", "Fog false returns (raw)", 100, "%", "low"),
    ("false_rate_filtered", "False returns after filter", 100, "%", "low"),
    ("returns_per_scan", "Surface returns per scan", 1, "", "high"),
    ("path_total", "Total flight path", 1, "m", "low"),
    ("collisions", "Collision samples", 1, "", "low"),
]


def get(r, key):
    if key == "path_total":
        return sum(r["path_len"].values())
    cur = r
    for k in key.split("."):
        cur = cur[k]
    return float("nan") if cur is None else float(cur)


def load():
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, "data", "scenarios", "*.json")))]


def vis_key(r):
    return np.inf if r["visibility_m"] is None else r["visibility_m"]


def fog_label(v):
    return "clear air" if v is None or not np.isfinite(v) else f"{v:g} m"


def groups(runs):
    """scenario -> ordered list of (level id, label, runs at that level)."""
    fog, obs, custom = {}, {}, {}
    for r in runs:
        if r["density"] == "medium":
            fog.setdefault(r["env"], []).append(r)
        if r["env"] == "clear":
            obs.setdefault(r["density"], []).append(r)
        if r["density"] != "medium" and r["env"] != "clear":
            custom.setdefault(f"{r['density']}|{r['env']}", []).append(r)
    out = {}
    out["fog"] = [(k, fog_label(vis_key(v[0])), v) for k, v in sorted(fog.items(), key=lambda kv: -vis_key(kv[1][0]))]
    order = {d: i for i, d in enumerate(world.DENSITY)}
    rank = lambda d: world.DENSITY[d][0] + 0.01 * order[d]
    out["obstacles"] = [(k, f"{OBST_NAME.get(k, k)} ({world.DENSITY[k][0]} cuboids)", v)
                        for k, v in sorted(obs.items(), key=lambda kv: rank(kv[0]))]
    if custom:
        out["custom"] = [(k, f"{fog_label(vis_key(v[0]))} fog, {OBST_NAME.get(v[0]['density'], v[0]['density'])} obstacles", v)
                         for k, v in sorted(custom.items())]
    return out


# ---------------------------------------------------------------- summary + figures
def summary(gr):
    rows = []
    for sc, levels in gr.items():
        for lid, lab, rs in levels:
            for m in ("single", "collab"):
                sel = [r for r in rs if r["mode"] == m]
                if not sel:
                    continue
                row = dict(scenario=sc, level=lab, mode=m, n=len(sel), visibility_m=sel[0]["visibility_m"],
                           density=sel[0]["density"], lidar_range_20pct_m=round(sel[0]["r_eff"], 2))
                for k, name, sc_, unit, _ in METRICS:
                    v = np.array([get(r, k) for r in sel]) * sc_
                    row[f"{name} ({unit})" if unit else name] = round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else ""
                rows.append(row)
    with open(os.path.join(HERE, "data", "scenario_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def sweep_figure(levels, xlabel, name, keys, logx=False):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    n = len(keys)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.1 * ((n + 1) // 2), 5.6), constrained_layout=True)
    x = np.arange(len(levels))
    for ax, key in zip(axes.ravel(), keys):
        k, lab, scale, unit, _ = next(m for m in METRICS if m[0] == key)
        for m in ("single", "collab"):
            ys = [[get(r, k) * scale for r in rs if r["mode"] == m] for _, _, rs in levels]
            mu = np.array([np.nanmean(y) if len(y) else np.nan for y in ys])
            for xi, y in zip(x, ys):
                ax.plot([xi] * len(y), y, "o", ms=3, color=MODE_COL[m], alpha=0.35)
            ax.plot(x, mu, "-o", ms=4, lw=1.8, color=MODE_COL[m], label=MODE_NAME[m])
        ax.set_title(f"{lab}" + (f" ({unit})" if unit else ""), fontsize=9)
        ax.set_xticks(x, [l.split(" (")[0] for _, l, _ in levels], rotation=35, ha="right", fontsize=8)
        ax.grid(axis="y", lw=0.4, alpha=0.5)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes.ravel()[0].legend(frameon=False, fontsize=8)
    fig.supxlabel(xlabel, fontsize=9)
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- video
def decode_grid(pb, upto):
    cls = np.ones(pb["grid_shape"][0] * pb["grid_shape"][1], np.uint8)
    for g in pb["grid"][:upto + 1]:
        v = np.frombuffer(base64.b64decode(g), np.uint16) if g else np.zeros(0, np.uint16)
        cls[v >> 2] = v & 3
    return cls.reshape(pb["grid_shape"])


def decode_points(pb, n):
    p = pb["points"][n]
    if not p["xyz"]:
        return np.zeros((0, 2)), np.zeros(0)
    xy = np.frombuffer(base64.b64decode(p["xyz"]), np.int16).reshape(-1, 3)[:, :2] / 10.0
    t = np.frombuffer(base64.b64decode(p["t"]), np.uint16) / 2.0
    return xy, t


def render_video(cases, out, title):
    """cases: list of (panel title, run). Collaborative runs, one panel each, played in sync."""
    import imageio_ffmpeg
    from matplotlib.animation import FFMpegWriter
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    nc = 2 if len(cases) <= 4 else 3
    nr = int(np.ceil(len(cases) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(6.4 * nc, 4.35 * nr + 0.5), dpi=100)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.03, hspace=0.16)
    cmap = ListedColormap(["#ffffff", "#c9ccd1", "#30343b"])
    art = []
    for ax, (lab, r) in zip(axes.ravel(), cases):
        pb = r["playback"]
        for o in pb["objects"]:
            if o["k"] == "box":
                ax.add_patch(Polygon(_corners(np.array(o["c"]), np.array(o["s"]), o["yaw"]), closed=True, fill=False,
                                     ec="0.35", lw=0.6, zorder=3))
            else:
                ax.add_patch(Circle(o["c"][:2], o["r"], fill=False, ec="0.35", lw=0.6, zorder=3))
        im = ax.imshow(np.ones((2, 2)), extent=(-2, 58, -2, 38), origin="lower", cmap=cmap, vmin=0, vmax=2,
                       interpolation="nearest", zorder=1)
        V = r["visibility_m"]
        fog_a = 0.0 if V is None else min(0.5, 0.1 + 5.0 / V)
        robots = list(r["path_len"])
        pts = {n: decode_points(pb, n) for n in robots}
        a = dict(ax=ax, r=r, pb=pb, im=im, pts=pts, lab=lab,
                 sc={n: ax.plot([], [], ".", ms=1.2, color=ROBOT_COL[n], alpha=0.5, zorder=4)[0] for n in robots},
                 trail={n: ax.plot([], [], "-", lw=1.2, color=ROBOT_COL[n], zorder=5)[0] for n in robots},
                 drone={n: ax.plot([], [], "o", ms=8, mfc=ROBOT_COL[n], mec="k", mew=0.8, zorder=7)[0] for n in robots},
                 ring={n: ax.add_patch(Circle((0, 0), r["r_eff"], fill=False, ec=ROBOT_COL[n], lw=1.0, ls="--",
                                              zorder=6, visible=V is not None)) for n in robots},
                 ttl=ax.set_title("", fontsize=11, loc="left"), boxes=False)
        if fog_a > 0:
            ax.add_patch(plt.Rectangle((-2, -2), 60, 40, color="#9fb3c8", alpha=fog_a, zorder=2, lw=0))
        ax.set_xlim(-1, 57); ax.set_ylim(-1, 37); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        art.append(a)
    for ax in axes.ravel()[len(cases):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    T = max(a["pb"]["frames"][-1]["t"] for a in art) + 8
    writer = FFMpegWriter(fps=12, bitrate=2600)
    with writer.saving(fig, out, dpi=100):
        for t in np.arange(1.0, T, 1.0):
            for a in art:
                fr = a["pb"]["frames"]
                i = max(0, np.searchsorted([f["t"] for f in fr], t, side="right") - 1)
                f, done = fr[i], t > fr[-1]["t"]
                a["im"].set_data(decode_grid(a["pb"], i))
                for n in a["sc"]:
                    xy, tt = a["pts"][n]
                    P = xy[tt <= t]
                    a["sc"][n].set_data(P[:, 0], P[:, 1])
                    tr = np.array([q["p"][n][:2] for q in fr[:i + 1]])
                    a["trail"][n].set_data(tr[:, 0], tr[:, 1])
                    a["drone"][n].set_data([tr[-1, 0]], [tr[-1, 1]])
                    a["ring"][n].center = tuple(tr[-1])
                    a["ring"][n].set_visible(a["ring"][n].get_visible() and not done)
                d = a["r"]["detection"]
                if done and not a["boxes"]:
                    for b in a["pb"]["dets"]:
                        a["ax"].add_patch(Polygon(_corners(np.array(b["c"]), np.array(b["s"]), b["yaw"]), closed=True,
                                                  fill=False, ec="#12a150", lw=2.4, zorder=8))
                    a["boxes"] = True
                cov = np.interp(min(t, fr[-1]["t"]), *a["r"]["coverage_curve"])
                state = (f"done in {fr[-1]['t']:.0f} s: {d['tp']}/{a['r']['n_truth']} cuboids, {d['fp']} false, "
                         f"map {100 * a['r']['map']['completeness']:.1f} %" if done
                         else f"t = {f['t']:.0f} s, area mapped {100 * cov:.0f} %")
                a["ttl"].set_text(f"{a['lab']}\n{state}")
            writer.grab_frame()
    plt.close(fig)


def _box_faces(c, s, yaw):
    """Six faces of an oriented box (centre c, size s, yaw about z)."""
    l, w, h = 0.5 * np.asarray(s, float)
    cz, sz = np.cos(yaw), np.sin(yaw)
    xy = np.array([[l, w], [-l, w], [-l, -w], [l, -w]]) @ np.array([[cz, sz], [-sz, cz]]) + np.asarray(c[:2], float)
    lo = np.column_stack([xy, np.full(4, c[2] - h)])
    hi = np.column_stack([xy, np.full(4, c[2] + h)])
    return [lo, hi] + [np.array([lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]]) for i in range(4)]


def _prism_faces(c, r, z0, h, n=10):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])
    lo, hi = np.column_stack([ring, np.full(n, z0)]), np.column_stack([ring, np.full(n, z0 + h)])
    return [hi] + [np.array([lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]]) for i in range(n)]


def _box_edges(c, s, yaw):
    f = _box_faces(c, s, yaw)
    lo, hi = f[0], f[1]
    segs = [np.vstack([lo, lo[:1]]), np.vstack([hi, hi[:1]])] + [np.array([lo[i], hi[i]]) for i in range(4)]
    return segs


def render_video_3d(cases, out, title, sim_per_frame=2.0):
    """3D perspective replay: translucent walls, ghosted ground truth, LiDAR point clouds at their true height
    (shaded by height), quadcopters at flight altitude with drop lines, fog-limited reach on the floor, fog tint."""
    import imageio_ffmpeg
    from matplotlib.animation import FFMpegWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    nc = 2 if len(cases) <= 4 else 3
    nr = int(np.ceil(len(cases) / nc))
    FW, FH = 6.4 * nc, 4.0 * nr + 0.5
    fig = plt.figure(figsize=(FW, FH), dpi=100, facecolor="#0a2540")
    top = 1 - 0.5 / FH
    walls = [o for o in world.structure() if o["type"] == "box"]
    bands = [(0.3, 1.3, 0.55), (1.3, 2.3, 0.78), (2.3, 3.6, 1.0)]          # height band -> brightness
    art = []
    for k, (lab, r) in enumerate(cases):
        row, cidx = divmod(k, nc)
        pb, V = r["playback"], r["visibility_m"]
        fogk = 0.0 if V is None else min(0.8, 0.2 + 4.0 / V)
        bg = tuple(np.array(matplotlib.colors.to_rgb("#06182c")) * (1 - fogk) + np.array(matplotlib.colors.to_rgb("#a8bccf")) * fogk)
        ch = top / nr                                                     # cell height (figure fraction)
        x0, y0 = cidx / nc, top - (row + 1) * ch
        fig.patches.append(plt.Rectangle((x0 + 0.003, y0 + 0.004), 1 / nc - 0.006, ch - 0.008, transform=fig.transFigure,
                                         facecolor=bg, edgecolor="#24476d", lw=0.8, zorder=-10))
        sq = (FW / nc) / FH                                                # square axes as wide as the cell
        ax = fig.add_axes([x0, y0 + ch / 2 - sq / 2 - 0.03, 1 / nc, sq], projection="3d", computed_zorder=False)
        ax.set_facecolor((0, 0, 0, 0))
        ax.set_axis_off()
        ax.set_xlim(0, 56); ax.set_ylim(0, 36); ax.set_zlim(0, 6)
        ax.set_box_aspect((56, 36, 9), zoom=0.86)
        ax.view_init(elev=34, azim=-58)
        floor = Poly3DCollection([np.array([[-1, -1, 0], [57, -1, 0], [57, 37, 0], [-1, 37, 0]])],
                                 facecolor=(0.82, 0.88, 0.94, 1.0 - 0.45 * fogk), edgecolor="none", zorder=0)
        ax.add_collection3d(floor)
        wf = [f for o in walls for f in _box_faces(o["center"], o["size"], np.radians(o.get("yaw_deg", 0.0)))]
        ax.add_collection3d(Poly3DCollection(wf, facecolor=(0.45, 0.58, 0.72, 0.28), edgecolor=(0.62, 0.76, 0.9, 0.35),
                                             lw=0.3, zorder=1))
        gf = []
        for o in pb["objects"]:
            if o["k"] == "box":
                gf += _box_faces(o["c"], o["s"], o["yaw"])
            elif o["k"] == "circle":
                gf += _prism_faces(o["c"], o["r"], o["c"][2], o["h"])
            else:
                gf += _prism_faces(o["c"], o["r"], o["c"][2] - o["r"], 2 * o["r"])
        ax.add_collection3d(Poly3DCollection(gf, facecolor=(0.56, 0.83, 1.0, 0.18), edgecolor=(0.56, 0.83, 1.0, 0.45),
                                             lw=0.4, zorder=2))
        robots = list(r["path_len"])
        pts = {}
        for n in robots:
            p = pb["points"][n]
            xyz = (np.frombuffer(base64.b64decode(p["xyz"]), np.int16).reshape(-1, 3) / 10.0) if p["xyz"] else np.zeros((0, 3))
            tt = (np.frombuffer(base64.b64decode(p["t"]), np.uint16) / 2.0) if p["t"] else np.zeros(0)
            pts[n] = (xyz, tt)
        base = {n: np.array(matplotlib.colors.to_rgb(ROBOT_COL[n])) for n in robots}
        a = dict(ax=ax, r=r, pb=pb, pts=pts, lab=lab, V=V, boxes=False,
                 cloud={(n, b): ax.plot([], [], [], ".", ms=1.3, color=tuple(base[n] * f + (1 - f) * 0.15), zorder=3)[0]
                        for n in robots for b, (_, _, f) in enumerate(bands)},
                 trail={n: ax.plot([], [], [], "-", lw=1.3, color=ROBOT_COL[n], zorder=4)[0] for n in robots},
                 drop={n: ax.plot([], [], [], ":", lw=1.0, color="white", zorder=4)[0] for n in robots},
                 reach={n: ax.plot([], [], [], "-", lw=0.9, color="white", alpha=0.8, zorder=4)[0] for n in robots},
                 drone={n: ax.plot([], [], [], "o", ms=8, mfc=ROBOT_COL[n], mec="k", mew=0.8, zorder=6)[0] for n in robots},
                 ttl=fig.text(x0 + 0.012, y0 + ch - 0.018, "", fontsize=11, va="top",
                              color="white" if fogk < 0.45 else "#06182c"))
        art.append(a)
    fig.suptitle(title, fontsize=12, color="white")
    ang = np.linspace(0, 2 * np.pi, 72)
    T = max(a["pb"]["frames"][-1]["t"] for a in art) + 8
    writer = FFMpegWriter(fps=12, bitrate=3200)
    with writer.saving(fig, out, dpi=100):
        for t in np.arange(1.0, T, sim_per_frame):
            for a in art:
                fr = a["pb"]["frames"]
                i = max(0, int(np.searchsorted([f["t"] for f in fr], t, side="right")) - 1)
                f, done = fr[i], t > fr[-1]["t"]
                for n in a["trail"]:
                    xyz, tt = a["pts"][n]
                    P = xyz[tt <= t]
                    for b, (z0, z1, _) in enumerate(bands):
                        Q = P[(P[:, 2] >= z0) & (P[:, 2] < z1)]
                        a["cloud"][(n, b)].set_data_3d(Q[:, 0], Q[:, 1], Q[:, 2])
                    tr = np.array([q["p"][n] for q in fr[:i + 1]])
                    a["trail"][n].set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])
                    x, y, z = tr[-1]
                    a["drone"][n].set_data_3d([x], [y], [z])
                    a["drop"][n].set_data_3d([x, x], [y, y], [z, 0.02])
                    if a["V"] is not None and not done:
                        re = a["r"]["r_eff"]
                        cx, cy = np.clip(x + re * np.cos(ang), 0, 56), np.clip(y + re * np.sin(ang), 0, 36)
                        a["reach"][n].set_data_3d(cx, cy, np.full_like(cx, 0.03))
                    else:
                        a["reach"][n].set_data_3d([], [], [])
                d = a["r"]["detection"]
                if done and not a["boxes"]:
                    for b in a["pb"]["dets"]:
                        for seg in _box_edges(b["c"], b["s"], b["yaw"]):
                            a["ax"].plot(seg[:, 0], seg[:, 1], seg[:, 2], "-", color="#2ee59d", lw=1.8, zorder=7)
                    a["boxes"] = True
                cov = np.interp(min(t, fr[-1]["t"]), *a["r"]["coverage_curve"])
                state = (f"done in {fr[-1]['t']:.0f} s: {d['tp']}/{a['r']['n_truth']} cuboids, map {100 * a['r']['map']['completeness']:.0f} %"
                         if done else f"t = {f['t']:.0f} s, area explored {100 * cov:.0f} %")
                a["ttl"].set_text(f"{a['lab']}\n{state}")
            writer.grab_frame()
    plt.close(fig)


def gif_preview(mp4, gif, width=720, speedup=2.0, fps=8, colors=96):
    """Animated GIF preview of an MP4 for the README (GitHub plays GIFs inline, not relative MP4s)."""
    import subprocess
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    vf = (f"setpts=PTS/{speedup},fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
          f"[a]palettegen=max_colors={colors}:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
    subprocess.run([ff, "-loglevel", "error", "-y", "-i", mp4, "-vf", vf, "-loop", "0", gif], check=True)


# ---------------------------------------------------------------- explorer
def explorer(runs, out, web=None):
    """Interactive page with two sliders (fog, obstacles); every simulated combination is one cell.

    out: self-contained HTML with every replay embedded (works offline).
    web: optional folder for a hosted copy: index.html plus play/<fog>__<obstacles>.json fetched on demand.
    """
    lite = lambda r: {k: r[k] for k in ("mode", "density", "env", "seed", "visibility_m", "extinction", "p_false_alarm",
                                       "r_eff", "n_truth", "n_cuboids", "n_distractors", "t_end", "completed",
                                       "coverage_curve")} | {
        "m": {k: (None if not np.isfinite(get(r, k)) else round(get(r, k), 5)) for k, *_ in METRICS}}
    walls = [dict(c=o["center"], s=o["size"], yaw=float(np.radians(o.get("yaw_deg", 0.0))))
             for o in world.structure() if o["type"] == "box"]
    fog, obs = {}, {}
    for r in runs:
        fog.setdefault(r["env"], r)
        obs.setdefault(r["density"], r)
    order = {d: i for i, d in enumerate(world.DENSITY)}
    fog_ax = [dict(id=k, label=fog_label(vis_key(r)), tick="clear" if r["visibility_m"] is None else f"{r['visibility_m']:g}",
                   vis=r["visibility_m"], r_eff=r["r_eff"], ext=r["extinction"])
              for k, r in sorted(fog.items(), key=lambda kv: -vis_key(kv[1]))]
    obs_ax = [dict(id=k, name=OBST_NAME.get(k, k), label=f"{OBST_NAME.get(k, k)} ({world.DENSITY[k][0]} cuboids)",
                   tick=str(world.DENSITY[k][0]), nc=world.DENSITY[k][0], nd=world.DENSITY[k][1])
              for k in sorted(obs, key=lambda d: world.DENSITY[d][0] + 0.01 * order[d])]
    cells, plays = {}, {}
    for r in runs:
        key = f"{r['env']}|{r['density']}"
        c = cells.setdefault(key, dict(id=key, runs=[]))
        c["runs"].append(lite(r))
        if r["seed"] == 1:
            plays.setdefault(key, {})[r["mode"]] = r["playback"]
    data = dict(metrics=[dict(key=k, label=l, scale=s, unit=u, better=b) for k, l, s, u, b in METRICS],
                walls=walls, arena=list(world.ARENA), fog=fog_ax, obs=obs_ax, cells=cells,
                start=["fog_25m" if "fog_25m" in fog else fog_ax[0]["id"], "dense" if "dense" in obs else obs_ax[0]["id"]])
    tpl = open(os.path.join(HERE, "explorer_template.html")).read()
    three = open(os.path.join(HERE, "vendor", "three.min.js")).read()      # three.js r128 (MIT), inlined for offline use
    page = lambda d: tpl.replace("/*__DATA__*/null", json.dumps(d, separators=(",", ":"))).replace("/*__THREE__*/", three)
    if web:
        os.makedirs(os.path.join(web, "play"), exist_ok=True)
        for key, pb in plays.items():
            name = "play/" + key.replace("|", "__") + ".json"
            json.dump(pb, open(os.path.join(web, name), "w"), separators=(",", ":"))
            cells[key]["file"] = name
        open(os.path.join(web, "index.html"), "w").write(page(data))
        for key in plays:
            del cells[key]["file"]
    for key, pb in plays.items():
        cells[key]["play"] = pb
    html = page(data)
    open(out, "w").write(html)
    return len(html)


def readme_table(levels, fog):
    """Markdown results table for one sweep: means over seeds, one quadcopter vs the collaborative pair."""
    def mu(rs, m, k, scale=1.0):
        v = np.array([get(r, k) for r in rs if r["mode"] == m], float) * scale
        return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    head = ("| Visibility | LiDAR reach | Mission time<br>1 quad → 2 quads | Time saved | Map complete<br>(2 quads) "
            "| Position error<br>(2 quads) | Cuboids found<br>1 quad / 2 quads | Fog false returns |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|") if fog else (
            "| Obstacle level | Cuboids + distractors | Mission time<br>1 quad → 2 quads | Time saved | Map complete<br>(2 quads) "
            "| Position error<br>(2 quads) | Cuboids found<br>1 quad / 2 quads | Collision samples<br>1 quad / 2 quads |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|")
    rows = [head]
    for _, lab, rs in levels:
        r0 = rs[0]
        t1, t2 = mu(rs, "single", "t_end"), mu(rs, "collab", "t_end")
        n = r0["n_truth"]
        found = lambda m: mu(rs, m, "detection.recall") * n
        cells = [f"**{lab}**" if fog else f"**{lab.split(' (')[0]}**",
                 f"{r0['r_eff']:.0f} m" if fog else f"{r0['n_cuboids']} + {r0['n_distractors']}",
                 f"{t1:.0f} s → {t2:.0f} s", f"{100 * (1 - t2 / t1):.0f} %",
                 f"{100 * mu(rs, 'collab', 'map.completeness'):.1f} %", f"{100 * mu(rs, 'collab', 'ate_rmse'):.0f} cm",
                 f"{found('single'):.1f} / {found('collab'):.1f} of {n}"]
        cells.append(f"{100 * mu(rs, 'collab', 'false_rate_raw'):.2f} %" if fog
                     else f"{mu(rs, 'single', 'collisions'):.1f} / {mu(rs, 'collab', 'collisions'):.1f}")
        rows.append("| " + " | ".join(cells) + " |")
    nseed = len({r["seed"] for _, _, rs in levels for r in rs})
    rows.append(f"\n<sub>Means over {nseed} seeds per level (seeds change the obstacle layout, sensor and IMU noise, and wind). "
                f"Generated by <code>make_scenario_media.py</code> from <code>data/scenarios/</code>.</sub>")
    return "\n".join(rows)


def write_results(gr):
    """outputs/report_assets/scenario_results.md: both sweeps as tables, findings and figures, for the report."""
    md = f"""# Scenario results (for the report)

Generated by `make_scenario_media.py` from `data/scenarios/`; regenerate after adding runs. Per-level means for
every metric are in `data/scenario_summary.csv`. The baseline-study figures are in `../figures/`.

## Fog level

Medium obstacle layout (9 cuboids, 8 distractors). Only the visibility changes; robot, sensor, controller, planner
and wind are identical at every level.

{readme_table(gr["fog"], True)}

Fog shortens the usable LiDAR range. While it stays long enough, both setups find every cuboid and the
collaborative pair finishes sooner. Below that, scans hold too little structure for scan matching, the position
estimate drifts (position error column), map points land in the wrong place, and the fitted boxes stop matching
the true cuboids. Exploration still covers almost the whole floor: the failure is localization, not planning.

![Metrics versus visibility](fog_sweep_results.png)

## Obstacle level

Clear air. Only the number of objects changes.

{readme_table(gr["obstacles"], False)}

![Metrics versus obstacle level](obstacle_sweep_results.png)
"""
    open(os.path.join(FIG, "scenario_results.md"), "w").write(md)


def _render_job(job):
    fn, cases, out, title = job
    fn(cases, out, title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--web", help="also write a hosted copy (index.html + play/*.json loaded on demand) to this folder")
    a = ap.parse_args()
    runs = load()
    gr = groups(runs)
    os.makedirs(FIG, exist_ok=True)
    summary(gr)
    keys = ["t_end", "t95", "map.completeness", "map.completeness_objects", "map.rmse", "ate_rmse",
            "detection.recall", "detection.iou", "false_rate_raw", "returns_per_scan"]
    sweep_figure(gr["fog"], "visibility (fog density increases to the right)", "fog_sweep_results.png", keys)
    sweep_figure(gr["obstacles"], "obstacle level (clear air)", "obstacle_sweep_results.png",
                 [k for k in keys if k != "false_rate_raw"] + ["path_total", "collisions"])
    write_results(gr)
    size = explorer(runs, os.path.join(HERE, "outputs", "scenario_explorer.html"), web=a.web)
    print(f"explorer: {size / 1e6:.1f} MB")
    if not a.no_video:
        pick = lambda lv, ids: [(lab, next(r for r in rs if r["mode"] == "collab" and r["seed"] == 1))
                                for lid, lab, rs in lv if lid in ids]
        fog_ids = [env_name(v) for v in ("clear", 70, 35, 25, 18, 12)]
        fog_cases = [(f"Visibility {l}", r) for l, r in pick(gr["fog"], fog_ids)]
        obs_cases = [(f"Obstacles: {l}", r) for l, r in pick(gr["obstacles"], OBSTACLE_LEVELS)]
        fog_t = "Fog level vs collaborative LiDAR mapping (medium obstacles)"
        obs_t = "Obstacle level vs collaborative LiDAR mapping (clear air)"
        out = lambda n: os.path.join(HERE, "outputs", n)
        jobs = [(render_video_3d, fog_cases, out("fog_scenarios.mp4"),
                 fog_t + ". White ring = fog-limited LiDAR reach, green = detected cuboids"),
                (render_video_3d, obs_cases, out("obstacle_scenarios.mp4"), obs_t + ". Green = detected cuboids"),
                (render_video, fog_cases, out("fog_scenarios_top.mp4"),
                 fog_t + ". Haze = fog, dashed ring = LiDAR range on a 20 % target, green = detected cuboids"),
                (render_video, obs_cases, out("obstacle_scenarios_top.mp4"), obs_t + ". Green = detected cuboids")]
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(len(jobs)) as ex:
            list(ex.map(_render_job, jobs))
        print("wrote outputs/{fog,obstacle}_scenarios.mp4 (3D) and *_top.mp4 (top view)")
    gifs = os.path.join(HERE, "outputs", "previews")
    os.makedirs(gifs, exist_ok=True)
    for name in ("fog_scenarios", "obstacle_scenarios", "collaborative_slam_demo"):
        mp4 = os.path.join(HERE, "outputs", name + ".mp4")
        if os.path.exists(mp4):
            gif_preview(mp4, os.path.join(gifs, name + ".gif"))
    print("wrote outputs/previews/*.gif")


if __name__ == "__main__":
    main()
