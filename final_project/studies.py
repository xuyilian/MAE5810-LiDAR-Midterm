"""Controlled single-scan studies: how the measurement depends on environment, robot state and target.

Writes data/studies.json. Every study compares a simulated quantity with the closed-form
prediction derived from the sensor model, so the report can verify the model by inspection.
"""
from __future__ import annotations

import json
import os

import numpy as np

from collab import sensor, world
from collab.se3 import rot_zyx
from collab.slam import filter_scan
from lidar_project import api

HERE = os.path.dirname(os.path.abspath(__file__))
GROUND = dict(type="plane", label="ground", point=[0, 0, 0], normal=[0, 0, 1], material="asphalt")


def target_scene(dist=8.0, yaw=30.0, material="concrete", size=(2.0, 1.2, 1.4)):
    box = dict(type="box", label="cuboid_0", center=[dist, 0.0, size[2] / 2], size=list(size),
               yaw_deg=yaw, material=material)
    wall = dict(type="box", label="wall", center=[70.0, 0, 3], size=[0.4, 60, 6], yaw_deg=0, material="concrete")
    return [GROUND, box, wall]


def on_target(lidar, scan):
    return int(((scan["label"] == 1) & scan["valid"]).sum())


def study_environment():
    """Maximum detection range and false-alarm rate versus visibility: simulation vs LiDAR equation."""
    out = []
    for V in [None, 400, 200, 100, 50, 40, 25, 20, 15]:
        cfg = sensor.drone_lidar_config(V)
        row = dict(visibility=V, alpha=cfg.extinction_per_m, pfa_theory=sensor.false_alarm_probability(cfg, sensor.FogParams()))
        for name, rho in (("wood", 0.45), ("concrete", 0.30), ("asphalt", 0.10)):
            row[f"rmax_theory_{name}"] = min(api.max_range_estimate(cfg, rho), cfg.max_range_m)
            # simulate: a large wall facing the sensor, moved outwards until fewer than half the central beams return
            lo, hi = 1.0, cfg.max_range_m
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                objs = [dict(type="box", label="wall", center=[mid + 0.2, 0, 0], size=[0.4, 200, 200], yaw_deg=0, material=name)]
                L = sensor.DroneLidar(cfg, seed=3)
                sc = L.scan(world.build(objs), [0, 0, 0], 0, 0, 0, [0, 0, 0], 0)
                central = (np.abs(L.d_loc[:, 1]) < 0.05) & (np.abs(L.d_loc[:, 2]) < 0.05) & (L.d_loc[:, 0] > 0)
                frac = np.mean(sc["valid"][central] & ~sc["is_false"][central])
                lo, hi = (mid, hi) if frac > 0.5 else (lo, mid)
            row[f"rmax_sim_{name}"] = lo
        L = sensor.DroneLidar(cfg, seed=5)
        sc = L.scan(world.build([GROUND]), [0, 0, 60.0], 0, 0, 0, [0, 0, 0], 0)   # empty sky: only backscatter
        row["pfa_sim"] = float(sc["is_false"].mean())
        keep = filter_scan(L, sc)
        row["pfa_after_filter"] = float((keep & sc["is_false"]).mean())
        out.append(row)
    return out


def study_range_noise():
    """Range standard deviation versus range and visibility: simulation vs sigma_r(SNR)."""
    out = []
    for V in [None, 40, 20]:
        cfg = sensor.drone_lidar_config(V)
        for R in [3, 6, 10, 15, 20, 30]:
            objs = [dict(type="box", label="wall", center=[R + 0.2, 0, 0], size=[0.4, 200, 200], yaw_deg=0, material="concrete")]
            errs = []
            for s in range(4):
                L = sensor.DroneLidar(cfg, seed=s)
                sc = L.scan(world.build(objs), [0, 0, 0], 0, 0, 0, [0, 0, 0], 0)
                central = (np.abs(L.d_loc[:, 1]) < 0.1) & (np.abs(L.d_loc[:, 2]) < 0.1) & (L.d_loc[:, 0] > 0) & sc["valid"] & ~sc["is_false"]
                true_r = R / L.d_loc[central, 0]
                errs.append(sc["range"][central] - true_r)
            errs = np.concatenate(errs) if errs else np.zeros(0)
            P = api.received_power(cfg, 0.30, 1.0, R)
            snr = P / cfg.noise_rms_w
            sig = np.sqrt(cfg.range_floor_sigma_m ** 2 + (0.5 * api.C_LIGHT * cfg.pulse_rise_ns * 1e-9) ** 2 / (2 * snr))
            out.append(dict(visibility=V, range=R, snr=float(snr), sigma_theory=float(sig),
                            sigma_sim=float(errs.std()) if len(errs) > 20 else None, n=int(len(errs))))
    return out


def study_pose():
    """Returns on a cuboid versus distance, altitude and tilt (position / orientation dependence)."""
    out = dict(distance=[], altitude=[], pitch=[])
    cfg = sensor.drone_lidar_config(None)
    size = (2.0, 1.2, 1.4)
    for d in [3, 4, 6, 8, 12, 16, 24, 32]:
        L = sensor.DroneLidar(cfg, seed=1)
        n = on_target(L, L.scan(world.build(target_scene(d, 0.0, size=size)), [0, 0, 2.2], 0, 0, 0, [0, 0, 0], 0))
        # small-angle prediction: visible front face (W x H) subtends W/d by H/d radians
        d_face = d - size[0] / 2
        pred = (size[1] / d_face) / np.radians(1.0) * (size[2] / d_face) / np.radians(40.0 / 23.0)
        out["distance"].append(dict(distance=d, n=n, n_pred_front=float(pred)))
    for h in [1.0, 1.5, 2.2, 3.0, 4.0, 6.0]:
        L = sensor.DroneLidar(cfg, seed=1)
        sc = L.scan(world.build(target_scene(8.0, 0.0, size=size)), [0, 0, h], 0, 0, 0, [0, 0, 0], 0)
        top = int(((sc["label"] == 1) & sc["valid"] & (np.abs(sc["range"] * L.d_loc[:, 2] + h - size[2]) < 0.05)).sum())
        g = sc["valid"] & (sc["label"] == 0)
        rg = sc["range"][g] * np.hypot(L.d_loc[g, 0], L.d_loc[g, 1])
        out["altitude"].append(dict(altitude=h, n=on_target(L, sc), n_top=top,
                                    ground_inner_radius=float(rg.min()) if g.any() else None,
                                    ground_inner_theory=float(h / np.tan(np.radians(30.0)))))
    for p in [-20, -10, 0, 10, 20]:
        L = sensor.DroneLidar(cfg, seed=1)
        sc = L.scan(world.build(target_scene(8.0, 0.0, size=size)), [0, 0, 2.2], 0, np.radians(p), 0, [0, 0, 0], 0)
        out["pitch"].append(dict(pitch_deg=p, n=on_target(L, sc)))
    return out


def study_velocity():
    """Rolling-scan skew versus speed and yaw rate, before and after IMU de-skewing."""
    out = []
    objs = world.make_scene("medium", 1)
    scene = world.build(objs)
    cfg = sensor.drone_lidar_config(None)
    for v, w in [(0, 0), (1, 0), (2, 0), (4, 0), (0, 0.5), (0, 1.0), (2, 1.0), (4, 1.5)]:
        L = sensor.DroneLidar(cfg, seed=2)
        p0, yaw = np.array([7.0, 18.0, 2.2]), 0.4
        vel = np.array([v * np.cos(yaw), v * np.sin(yaw), 0.0])
        sc = L.scan(scene, p0, yaw, 0, 0, vel, w)
        m = sc["valid"]
        R0 = rot_zyx(yaw, 0, 0)
        raw = sensor.beam_points(L, sc, m)
        fixed = sensor.deskew(L, raw, m, R0, vel, w)
        e_raw = world.surface_distance(objs, raw @ R0.T + p0)
        e_fix = world.surface_distance(objs, fixed @ R0.T + p0)
        t_mid = 0.5 * cfg.scan_period_s
        out.append(dict(speed=v, yaw_rate=w, err_raw_mean=float(e_raw.mean()), err_raw_p95=float(np.percentile(e_raw, 95)),
                        err_deskew_mean=float(e_fix.mean()), err_deskew_p95=float(np.percentile(e_fix, 95)),
                        displacement_theory=float(v * cfg.scan_period_s), mean_range=float(sc["range"][m].mean()),
                        arc_theory=float(w * t_mid * sc["range"][m].mean())))
    return out


def study_target():
    """Returns on a cuboid versus material, orientation and visibility (target characteristics)."""
    out = []
    for V in [None, 40, 20]:
        cfg = sensor.drone_lidar_config(V)
        for mat in ["white_paint", "wood", "concrete", "brick", "car_paint_black"]:
            for d in [6.0, 10.0, 14.0]:
                ns = []
                for yaw in [0, 30, 60]:
                    L = sensor.DroneLidar(cfg, seed=1)
                    ns.append(on_target(L, L.scan(world.build(target_scene(d, yaw, mat)), [0, 0, 2.2], 0, 0, 0, [0, 0, 0], 0)))
                rho = api.MATERIALS[mat].rho_d
                out.append(dict(visibility=V, material=mat, rho_d=rho, distance=d, n_mean=float(np.mean(ns)), n_by_yaw=ns,
                                rmax_theory=float(min(api.max_range_estimate(cfg, rho), cfg.max_range_m))))
    return out


if __name__ == "__main__":
    res = dict(environment=study_environment(), range_noise=study_range_noise(), pose=study_pose(),
               velocity=study_velocity(), target=study_target())
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "data", "studies.json"), "w"), indent=1)
    print("wrote data/studies.json")
