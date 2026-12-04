"""Closed-loop mission simulation: dynamics -> IMU/LiDAR -> SLAM -> exploration -> evaluation.

Modes
  single       one quadcopter explores and maps alone
  independent  two quadcopters explore without communication; maps are fused afterwards (map-to-map GICP)
  collab       two quadcopters share keyframes and the occupancy map online: inter-robot loop
               closures, one joint pose graph, coordinated frontier assignment
"""
from __future__ import annotations

import time

import numpy as np

from lidar_project import api

from . import detect, explore, metrics, world
from .quad import ImuParams, QuadParams, Quadrotor, Wind, controller
from .se3 import apply_T, euler_zyx, inv_T, make_T, rot_zyx
from .sensor import DroneLidar, drone_lidar_config, false_alarm_probability, resolve_environment
from .slam import Backend, Frontend, fuse_maps

ALTITUDE = {"A": 2.2, "B": 3.0}
DT, SCAN_DT, PLAN_DT, OPT_DT = 0.01, 0.5, 1.0, 5.0


class Robot:
    def __init__(self, name, seed, cfg, wind_on, start_err):
        x, y, yaw = world.START[name]
        self.name = name
        self.quad = Quadrotor([x, y, ALTITUDE[name]], yaw, QuadParams(), ImuParams(), seed=seed * 10 + ord(name))
        self.lidar = DroneLidar(cfg, seed=seed * 100 + ord(name))
        self.wind = Wind(seed=seed * 7 + ord(name), gust_std=0.5 if wind_on else 0.0,
                         mean=(0.8, 0.3, 0.0) if wind_on else (0, 0, 0))
        self.T_true0 = make_T(self.quad.R, self.quad.p)
        err = np.eye(4)
        if start_err is not None:
            err = make_T(rot_zyx(start_err[2], 0, 0), [start_err[0], start_err[1], 0.0])
        self.T_start = err @ self.T_true0                   # believed start pose
        self.fe = Frontend(name, self.T_start, self.quad.imu, seed=seed)
        self.goal, self.path, self.goal_t = None, None, 0.0
        self.p_des = self.T_start[:3, 3].copy()             # odom frame
        self.yaw_des = yaw + (start_err[2] if start_err is not None else 0.0)
        self.idle = 0
        self.path_len, self.collisions, self.min_clear = 0.0, 0, np.inf
        self.kf_true = []
        self.t_explored = None


def run_mission(mode="collab", density="medium", seed=1, env="clear", t_max=700.0, log=False,
                wind=True, v_ref=1.8, verbose=False, inspect=True):
    t_wall = time.time()
    rng = np.random.default_rng(seed)
    objects = world.make_scene(density, seed)
    scene = world.build(objects)
    env, visibility = resolve_environment(env)          # named level, or any visibility in metres
    cfg = drone_lidar_config(visibility)
    names = ["A"] if mode == "single" else ["A", "B"]
    b_err = np.array([rng.normal(0, 0.4), rng.normal(0, 0.4), rng.normal(0, np.radians(4.0))])
    robots = {n: Robot(n, seed, cfg, wind, None if n == "A" else b_err) for n in names}
    if mode == "independent":
        backends = {n: Backend([n], n, robots[n].T_start) for n in names}
        grids = {n: explore.OccGrid() for n in names}
    else:
        be, gr = Backend(names, "A", robots["A"].T_start), explore.OccGrid()
        backends, grids = {n: be for n in names}, {n: gr for n in names}
    r_eff = min(api.max_range_estimate(cfg, 0.2), cfg.max_range_m)      # fog-limited range on a 20 % target
    loc_range = 0.4 * r_eff if r_eff < 30.0 else np.inf
    planners = {n: explore.Planner(grids[n], loc_range=loc_range) for n in names}
    uniq_backends = list({id(b): b for b in backends.values()}.values())
    prm = QuadParams()
    obs_mask = explore.observable_mask(explore.OccGrid(), objects, world.ARENA)
    shared_visits = []
    visited = {n: (shared_visits if mode == "collab" else []) for n in names}
    shared_spent = []
    spent = {n: (shared_spent if mode == "collab" else []) for n in names}
    e_clip = v_ref * prm.kv / prm.kp

    cov_t, cov_v, frames = [], [], []
    t_done, n_steps = None, int(t_max / DT)
    scan_every, plan_every, opt_every = int(SCAN_DT / DT), int(PLAN_DT / DT), int(OPT_DT / DT)

    def Tg(r):                                  # current estimate in the map frame
        return backends[r.name].T_corr[r.name] @ r.fe.eskf.T

    for k in range(n_steps):
        t = k * DT
        for bi, r in enumerate(robots.values()):
            q, ek = r.quad, r.fe.eskf
            if k % scan_every == (bi * scan_every) // 2:
                yaw, pitch, roll = euler_zyx(q.R)
                scan = r.lidar.scan(scene, q.p, yaw, pitch, roll, q.v, (q.R @ q.w)[2])
                kf, keep, pts = r.fe.process(r.lidar, scan, t)
                if kf is not None:
                    r.kf_true.append(q.p.copy())
                    backends[r.name].add_keyframe(kf)
                grids[r.name].update(Tg(r), pts, r.lidar, np.where(keep, scan["range"], np.nan))
            if k % 10 == 0:                     # 10 Hz guidance
                T = Tg(r)
                xy = T[:3, 3][:2]
                if r.path is not None:
                    c = explore.carrot(r.path, xy)
                    d = c - xy
                    n = np.linalg.norm(d)
                    if n > 0.3:
                        want = np.arctan2(d[1], d[0])
                        yaw_now = euler_zyx(T[:3, :3])[0]
                        r.yaw_des_map = yaw_now + np.clip((want - yaw_now + np.pi) % (2 * np.pi) - np.pi, -0.5, 0.5)
                    tgt = xy + d * min(1.0, e_clip / max(n, 1e-9))
                else:
                    tgt = xy if not hasattr(r, "hold") else r.hold
                Tci = inv_T(backends[r.name].T_corr[r.name])
                r.p_des = apply_T(Tci, np.array([tgt[0], tgt[1], ALTITUDE[r.name]]))
                r.p_des[2] = ALTITUDE[r.name]
                if hasattr(r, "yaw_des_map"):
                    r.yaw_des = r.yaw_des_map + euler_zyx(Tci[:3, :3])[0]
            thrust, torque = controller(prm, q.J, ek.p, ek.v, ek.R, ek.w_hat, r.p_des, np.zeros(3), r.yaw_des)
            p_prev = q.p.copy()
            q.step(thrust, torque, r.wind.step(DT), DT)
            r.path_len += float(np.linalg.norm(q.p - p_prev))
            am, wm = q.read_imu(DT)
            ek.predict(am, wm, DT)

        if k % opt_every == opt_every - 1:
            for b in uniq_backends:
                b.optimize()

        if k % plan_every == plan_every // 2:
            for r in robots.values():
                xy = Tg(r)[:3, 3][:2]
                clear = float(world.signed_distance(objects[1:], r.quad.p[None])[0])
                r.min_clear = min(r.min_clear, clear)
                r.collisions += int(clear < prm.radius)
                reached = r.goal is not None and np.linalg.norm(r.goal["pos"] - xy) < 1.2
                stale = r.goal is not None and (t - r.goal_t) > 12.0
                if r.goal is not None and r.goal.get("inspect") and (reached or (t - r.goal_t) > 40.0):
                    r.goal["vp"]["done"] = True
                stale = stale and (not r.goal.get("inspect") or (t - r.goal_t) > 40.0)
                if r.goal is None or reached or stale:
                    others = [o.goal for o in robots.values() if o is not r and o.goal is not None and mode == "collab"]
                    if r.goal is not None and not r.goal.get("inspect"):
                        spent[r.name].append(r.goal["pos"])        # visited frontier: do not chase it again
                    g = planners[r.name].assign({r.name: xy}, [o["pos"] for o in others if not o.get("inspect")],
                                                avoid=spent[r.name]).get(r.name)
                    if g is None and inspect:            # exploration exhausted: inspect candidate objects
                        if r.t_explored is None:
                            r.t_explored = t
                        vps = visited[r.name]
                        for pos, ctr in explore.object_viewpoints(grids[r.name]):
                            if all(np.linalg.norm(ctr - v["ctr"]) > 2.5 or v["ctr"] is ctr for v in vps):
                                vps.append(dict(pos=pos, ctr=ctr, done=False))
                        busy = [id(o["vp"]) for o in others if o.get("inspect")]
                        todo = [v for v in vps if not v["done"] and id(v) not in busy]
                        g = planners[r.name].route(xy, todo)
                        if g is None:                    # remaining viewpoints are unreachable
                            for v in todo:
                                v["done"] = True
                    if g is None:
                        r.idle += 1
                        r.goal, r.path, r.hold = None, None, xy.copy()
                    else:
                        r.idle = 0
                        r.goal, r.goal_t = g, t
                        r.path = (explore.shortcut(g["path"], g["trav"], grids[r.name]) if not np.isfinite(loc_range)
                                  else g["path"])
            if mode == "independent":
                u = explore.OccGrid()
                for g in grids.values():
                    u.merge(g)
                known = u.known_fraction(obs_mask)
            else:
                known = grids[names[0]].known_fraction(obs_mask)
            cov_t.append(t); cov_v.append(known)
            if log:
                frames.append(dict(t=t, true={n: r.quad.p.copy() for n, r in robots.items()},
                                   est={n: Tg(r)[:3, 3].copy() for n, r in robots.items()},
                                   goal={n: (None if r.goal is None else r.goal["pos"].copy()) for n, r in robots.items()},
                                   grid={n: np.round(grids[n].L * 10).astype(np.int8) for n in
                                         (names if mode == "independent" else names[:1])}))
            if verbose and int(t) % 20 == 0:
                print(f"t={t:5.0f} known={known:.3f} kfs={[len(r.fe.kfs) for r in robots.values()]}", flush=True)
            if t > 15 and all(r.idle >= 3 for r in robots.values()):
                t_done = t
                break

    for b in uniq_backends:
        b.dirty = True
        b.optimize()
    t_end = t
    cov_t, cov_v = np.array(cov_t), np.array(cov_v)

    # ---------------------------------------------------------------- maps
    fuse_info, T_fuse = None, np.eye(4)
    if mode == "independent":
        mA, mB = backends["A"].global_map(), backends["B"].global_map()
        T_fuse, fuse_info = fuse_maps(mA, mB, robots["B"].T_start[:3, 3])
        gmap = np.vstack([mA, apply_T(T_fuse, mB)])
        maps = {"A": mA, "B": apply_T(T_fuse, mB)}
    else:
        gmap = uniq_backends[0].global_map()
        maps = {n: uniq_backends[0].global_map([n]) for n in names}

    gt_pts, gt_ids = world.surface_samples(objects)
    truth = world.cuboid_truth(objects)
    res = dict(mode=mode, density=density, seed=seed, env=env, visibility_m=visibility,
               extinction=cfg.extinction_per_m, p_false_alarm=false_alarm_probability(cfg, robots["A"].lidar.fog),
               n_robots=len(names), t_done=t_done, t_end=t_end, completed=t_done is not None,
               coverage_final=float(cov_v[-1]), wall_s=None, inspect=inspect,
               t_explored=max((r.t_explored if r.t_explored is not None else t_end) for r in robots.values()),
               n_viewpoints=int(sum(len(v) for v in {id(v): v for v in visited.values()}.values())))
    for frac in (0.9, 0.95):
        hit = np.flatnonzero(cov_v >= frac)
        res[f"t{int(frac * 100)}"] = float(cov_t[hit[0]]) if len(hit) else float("nan")
    res["coverage_curve"] = [cov_t.tolist(), cov_v.tolist()]
    res["path_len"] = {n: r.path_len for n, r in robots.items()}
    res["collisions"] = int(sum(r.collisions for r in robots.values()))
    res["min_clearance"] = float(min(r.min_clear for r in robots.values()))
    res["map"] = metrics.map_quality(gmap, objects, gt_pts, gt_ids)

    # trajectory error: optimised keyframes vs truth (map frame is anchored at A's surveyed start)
    est, odo, tru = [], [], []
    for n, r in robots.items():
        b = backends[n]
        Tx = T_fuse if (mode == "independent" and n == "B") else np.eye(4)
        est += [apply_T(Tx, b.T_opt(kf)[:3, 3]) for kf in r.fe.kfs]
        odo += [kf.T_odom[:3, 3] for kf in r.fe.kfs]
        tru += r.kf_true
    res["ate_rmse"], res["ate_max"] = metrics.ate(est, tru)
    k0 = 0
    res["ate_by_robot"] = {}
    for n, r in robots.items():
        k1 = k0 + len(r.fe.kfs)
        res["ate_by_robot"][n] = metrics.ate(est[k0:k1], tru[k0:k1])[0]
        k0 = k1
    res["ate_odom_rmse"], _ = metrics.ate(odo, tru)
    res["keyframes"] = {n: len(r.fe.kfs) for n, r in robots.items()}
    res["loops"] = {k: int(sum(b.loops[k] for b in uniq_backends)) for k in ("intra", "inter", "rejected")}
    st = {k: int(sum(r.fe.stats[k] for r in robots.values())) for k in robots["A"].fe.stats}
    res["frontend"] = st
    res["false_rate_raw"] = st["false_in"] / max(st["false_in"] + st["true_in"], 1)
    res["false_rate_filtered"] = st["false_kept"] / max(st["false_kept"] + st["true_kept"], 1)
    res["true_kept_frac"] = st["true_kept"] / max(st["true_in"], 1)
    res["returns_per_scan"] = st["true_in"] / max(st["scans"], 1)
    if fuse_info is not None:
        res["fuse_fitness"] = fuse_info["fitness"]

    # ---------------------------------------------------------------- detection
    dets = detect.detect_cuboids(gmap, seed=seed)
    res["detection"] = metrics.evaluate_detections(dets, truth)
    res["n_truth"] = len(truth)
    if len(names) == 2:
        for n in names:
            res[f"detection_{n}_only"] = metrics.evaluate_detections(detect.detect_cuboids(maps[n], seed=seed), truth)
            res[f"map_{n}_only"] = metrics.map_quality(maps[n], objects, gt_pts, gt_ids)
    res["wall_s"] = time.time() - t_wall
    if log:
        ser = lambda d: dict(center=np.asarray(d["center"]).tolist(), size=np.asarray(d["size"]).tolist(), yaw=float(d["yaw"]))
        kf_log = []
        for n, r in robots.items():
            Tx = T_fuse if (mode == "independent" and n == "B") else np.eye(4)
            for kf in r.fe.kfs:
                Tk = Tx @ backends[n].T_opt(kf)
                kf_log.append(dict(robot=n, t=kf.t, origin=Tk[:3, 3].copy(), pts=apply_T(Tk, kf.full).astype(np.float32)))
        res["_log"] = dict(frames=frames, keyframes=kf_log, objects=objects, dets=[ser(d) for d in dets],
                           truth=[ser(g) for g in truth], map=gmap.astype(np.float32))
    return res
