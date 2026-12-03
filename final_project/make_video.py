"""Demo video: single vs collaborative mapping, clear air vs dense fog (2 x 2 panels, top view).

    python make_video.py            # simulates the four missions with logging, then renders MP4
"""
from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Polygon

from collab import world
from collab.metrics import _corners
from collab.mission import run_mission

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [("single", "clear"), ("collab", "clear"), ("single", "dense_fog"), ("collab", "dense_fog")]
TITLES = {"single": "One quadcopter", "collab": "Two quadcopters, collaborative"}
ENVN = {"clear": "clear air", "dense_fog": "dense fog (visibility 25 m)"}
COL = {"A": "#1f6fb4", "B": "#d1582a"}
SPEED = 12          # simulated seconds per video second


def simulate(case, density="medium", seed=1):
    path = os.path.join(HERE, "data", "video", f"{case[0]}__{case[1]}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    res = run_mission(case[0], density, seed, case[1], log=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(res, open(path, "wb"))
    return res


def draw_truth(ax, objects):
    for o in objects[1:]:
        if o["type"] == "box":
            ax.add_patch(Polygon(_corners(np.array(o["center"]), np.array(o["size"]), np.radians(o["yaw_deg"])),
                                 closed=True, fill=False, ec="0.35", lw=0.6, zorder=3))
        else:
            c = o["base"] if o["type"] == "cylinder" else o["center"]
            ax.add_patch(Circle(c[:2], o["radius"], fill=False, ec="0.35", lw=0.6, zorder=3))


def render(results, out):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6), dpi=100)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.03, wspace=0.04, hspace=0.14)
    cmap = ListedColormap(["#ffffff", "#c9ccd1", "#30343b"])        # free, unknown, occupied
    T = max(r["_log"]["frames"][-1]["t"] for r in results) + 6
    art = []
    for ax, r, case in zip(axes.ravel(), results, CASES):
        lg = r["_log"]
        draw_truth(ax, lg["objects"])
        im = ax.imshow(np.ones((2, 2)), extent=(-2, 58, -2, 38), origin="lower", cmap=cmap, vmin=0, vmax=2,
                       interpolation="nearest", zorder=1)
        pts = {n: ax.plot([], [], ".", ms=1.2, color=COL[n], alpha=0.5, zorder=4)[0] for n in r["path_len"]}
        trail = {n: ax.plot([], [], "-", lw=1.2, color=COL[n], zorder=5)[0] for n in r["path_len"]}
        drone = {n: ax.plot([], [], "o", ms=8, mfc=COL[n], mec="k", mew=0.8, zorder=7)[0] for n in r["path_len"]}
        goal = {n: ax.plot([], [], "*", ms=11, mfc="#f2c200", mec=COL[n], mew=1.0, zorder=6)[0] for n in r["path_len"]}
        ttl = ax.set_title("", fontsize=12, loc="left")
        ax.set_xlim(-1, 57); ax.set_ylim(-1, 37); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        art.append(dict(ax=ax, r=r, case=case, im=im, pts=pts, trail=trail, drone=drone, goal=goal, ttl=ttl, boxes=False))
    fig.suptitle("Collaborative 3D LiDAR SLAM, map fusion and cuboid detection  |  grey = unknown, white = free, "
                 "dots = fused LiDAR map, stars = active-perception goals", fontsize=11)
    writer = FFMpegWriter(fps=12, bitrate=2600)
    with writer.saving(fig, out, dpi=100):
        for t in np.arange(0.5, T, SPEED / 12.0):
            for a in art:
                lg = a["r"]["_log"]
                fr = [f for f in lg["frames"] if f["t"] <= t]
                if not fr:
                    continue
                f = fr[-1]
                done = t > lg["frames"][-1]["t"]
                L = list(f["grid"].values())[0].astype(float) / 10.0
                a["im"].set_data(np.where(L < -0.3, 0, np.where(L > 0.6, 2, 1)).T)
                cov, tt = np.interp(min(t, lg["frames"][-1]["t"]), a["r"]["coverage_curve"][0], a["r"]["coverage_curve"][1]), f["t"]
                for n in a["pts"]:
                    P = [k["pts"][::6] for k in lg["keyframes"] if k["robot"] == n and k["t"] <= t]
                    if P:
                        P = np.vstack(P)
                        P = P[(P[:, 2] > 0.3) & (P[:, 2] < 3.5)]
                        a["pts"][n].set_data(P[:, 0], P[:, 1])
                    tr = np.array([q["true"][n] for q in fr])
                    a["trail"][n].set_data(tr[:, 0], tr[:, 1])
                    a["drone"][n].set_data([tr[-1, 0]], [tr[-1, 1]])
                    g = f["goal"][n]
                    a["goal"][n].set_data(([g[0]], [g[1]]) if (g is not None and not done) else ([], []))
                d = a["r"]["detection"]
                if done and not a["boxes"]:
                    for b in lg["dets"]:
                        a["ax"].add_patch(Polygon(_corners(np.array(b["center"]), np.array(b["size"]), b["yaw"]), closed=True,
                                                  fill=False, ec="#12a150", lw=2.4, zorder=8))
                    a["boxes"] = True
                state = (f"finished at {lg['frames'][-1]['t']:.0f} s: {d['tp']}/{a['r']['n_truth']} cuboids detected, "
                         f"{d['fp']} false" if done else f"t = {tt:.0f} s, area mapped {100 * cov:.0f} %")
                a["ttl"].set_text(f"{TITLES[a['case'][0]]}, {ENVN[a['case'][1]]}\n{state}")
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        results = list(ex.map(simulate, CASES))
    os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
    render(results, os.path.join(HERE, "outputs", "collaborative_slam_demo.mp4"))
    print("wrote outputs/collaborative_slam_demo.mp4")
