"""Known-answer checks.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collab import gicp, metrics, posegraph, se3, sensor, world  # noqa: E402
from lidar_project import api  # noqa: E402


class Core(unittest.TestCase):
    def test_gicp_recovers_known_motion(self):
        objs = world.make_scene("medium", 1)
        scene = world.build(objs)
        L = sensor.DroneLidar(sensor.drone_lidar_config(None), seed=1)
        a = L.scan(scene, [3, 6, 2.2], 0.0, 0, 0, [0, 0, 0], 0)
        b = L.scan(scene, [3.6, 6.3, 2.3], 0.1, 0, 0, [0, 0, 0], 0)
        pa, ca = gicp.prepare(sensor.beam_points(L, a), 0.4, max_points=1500)
        pb, cb = gicp.prepare(sensor.beam_points(L, b), 0.4, max_points=1500)
        T, info = gicp.gicp(pb, cb, pa, ca, np.eye(4))
        self.assertLess(np.linalg.norm(T[:3, 3] - [0.6, 0.3, 0.1]), 0.03)
        self.assertLess(abs(se3.euler_zyx(T[:3, :3])[0] - 0.1), 0.005)
        self.assertGreater(info["n_weak"], 40)

    def test_pose_graph_closes_loop(self):
        rng = np.random.default_rng(0)
        truth = [np.eye(4)]
        for _ in range(39):
            truth.append(truth[-1] @ se3.make_T(se3.rot_zyx(2 * np.pi / 40, 0, 0), [1, 0, 0]))
        g = posegraph.PoseGraph()
        est = [np.eye(4)]
        g.add_node(est[0]); g.add_prior(0, est[0])
        for i in range(1, 40):
            Z = se3.inv_T(truth[i - 1]) @ truth[i] @ se3.make_T(se3.exp_so3(rng.normal(0, 0.01, 3)), rng.normal(0, 0.03, 3))
            est.append(est[-1] @ Z)
            g.add_node(est[i]); g.add_edge(i - 1, i, Z)
        before = np.linalg.norm(est[-1][:3, 3] - truth[-1][:3, 3])
        g.add_edge(39, 0, se3.inv_T(truth[39]) @ truth[0], robust=True, kind="intra")
        g.optimize()
        after = np.linalg.norm(g.nodes[-1][:3, 3] - truth[-1][:3, 3])
        self.assertLess(after, 0.3 * before)

    def test_iou(self):
        a = dict(center=np.array([0, 0, .5]), size=np.array([2, 1, 1.]), yaw=0.0)
        b = dict(center=np.array([1, 0, .5]), size=np.array([2, 1, 1.]), yaw=0.0)
        self.assertAlmostEqual(metrics.iou_3d(a, a), 1.0, places=9)
        self.assertAlmostEqual(metrics.iou_3d(a, b), 1 / 3, places=9)
        self.assertAlmostEqual(metrics.iou_3d(a, dict(center=a["center"], size=a["size"], yaw=np.pi / 2)), 1 / 3, places=9)

    def test_range_limit_matches_lambert_form(self):
        from scipy.special import lambertw
        for V in (100.0, 50.0, 25.0):
            cfg = sensor.drone_lidar_config(V, max_range_m=500.0)
            K = cfg.link_const / (np.pi * cfg.snr_threshold * cfg.noise_rms_w)
            a = cfg.extinction_per_m
            closed = float(np.real(lambertw(a * np.sqrt(K * 0.3)))) / a
            self.assertAlmostEqual(closed, api.max_range_estimate(cfg, 0.3), places=3)

    def test_fog_false_alarm_is_monotone(self):
        p = [sensor.false_alarm_probability(sensor.drone_lidar_config(V), sensor.FogParams()) for V in (100, 50, 25, 20)]
        self.assertTrue(all(x < y for x, y in zip(p, p[1:])))
        self.assertAlmostEqual(p[-1], 0.06, delta=0.005)

    def test_surface_distance(self):
        objs = world.structure()
        self.assertAlmostEqual(float(world.surface_distance(objs, [[5.0, 5.0, 1.0]])[0]), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
