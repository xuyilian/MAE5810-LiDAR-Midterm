"""Quadrotor rigid-body dynamics, geometric tracking controller, wind and IMU."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .se3 import exp_so3, rot_zyx

G = 9.81
E3 = np.array([0.0, 0.0, 1.0])


@dataclass
class QuadParams:
    mass: float = 1.2
    inertia: tuple = (0.012, 0.012, 0.022)
    drag: float = 0.30               # linear rotor/body drag [kg/s]
    radius: float = 0.30             # collision radius [m]
    kp: float = 4.0
    kv: float = 3.6
    k_att: float = 18.0              # attitude natural frequency [rad/s]
    zeta_att: float = 0.8
    max_tilt: float = np.radians(30)
    thrust_max: float = 2.2          # x weight


@dataclass
class ImuParams:
    accel_noise: float = 0.02        # m/s^2/sqrt(Hz)
    gyro_noise: float = 0.001        # rad/s/sqrt(Hz)
    accel_bias: float = 0.05         # initial bias std [m/s^2]
    gyro_bias: float = 0.004         # initial bias std [rad/s]
    accel_bias_rw: float = 0.002     # m/s^3/sqrt(Hz)
    gyro_bias_rw: float = 0.0001     # rad/s^2/sqrt(Hz)


class Wind:
    """Mean wind plus Ornstein-Uhlenbeck gusts (horizontal)."""

    def __init__(self, mean=(0.8, 0.3, 0.0), gust_std=0.5, tau=3.0, seed=0):
        self.mean = np.asarray(mean, float)
        self.std, self.tau = gust_std, tau
        self.rng = np.random.default_rng(seed)
        self.g = np.zeros(3)

    def step(self, dt):
        n = self.rng.normal(0.0, 1.0, 3)
        n[2] *= 0.3
        self.g += -self.g / self.tau * dt + self.std * np.sqrt(2.0 * dt / self.tau) * n
        return self.mean + self.g


class Quadrotor:
    """State: position p, velocity v (world), attitude R (body->world), body rates w.

        m dv/dt = -m g e3 + T R e3 - c_d (v - v_wind)
        dR/dt   = R [w]x
        J dw/dt = tau - w x J w
    """

    def __init__(self, p0, yaw0, params: QuadParams | None = None, imu: ImuParams | None = None, seed=0):
        self.prm = params or QuadParams()
        self.imu = imu or ImuParams()
        self.J = np.asarray(self.prm.inertia, float)
        self.p = np.asarray(p0, float).copy()
        self.v = np.zeros(3)
        self.R = rot_zyx(yaw0, 0.0, 0.0)
        self.w = np.zeros(3)
        self.rng = np.random.default_rng(seed)
        self.ba = self.rng.normal(0.0, self.imu.accel_bias, 3)
        self.bg = self.rng.normal(0.0, self.imu.gyro_bias, 3)
        self.acc = np.zeros(3)

    def step(self, thrust, torque, wind, dt):
        prm = self.prm
        acc = -G * E3 + (thrust / prm.mass) * self.R[:, 2] - (prm.drag / prm.mass) * (self.v - wind)
        wdot = (torque - np.cross(self.w, self.J * self.w)) / self.J
        self.w = self.w + wdot * dt
        self.R = self.R @ exp_so3(self.w * dt)
        self.p = self.p + self.v * dt + 0.5 * acc * dt * dt
        self.v = self.v + acc * dt
        self.acc = acc
        if self.p[2] < 0.05:                       # ground contact
            self.p[2], self.v[2] = 0.05, max(self.v[2], 0.0)

    def read_imu(self, dt):
        """Specific force and angular rate in the body frame with bias and white noise."""
        im = self.imu
        self.ba += im.accel_bias_rw * np.sqrt(dt) * self.rng.normal(0, 1, 3)
        self.bg += im.gyro_bias_rw * np.sqrt(dt) * self.rng.normal(0, 1, 3)
        f = self.R.T @ (self.acc + G * E3)
        am = f + self.ba + im.accel_noise / np.sqrt(dt) * self.rng.normal(0, 1, 3)
        wm = self.w + self.bg + im.gyro_noise / np.sqrt(dt) * self.rng.normal(0, 1, 3)
        return am, wm


def controller(prm: QuadParams, J, p, v, R, w, p_des, v_des, yaw_des):
    """Geometric SE(3) tracking controller (Lee, Leok, McClamroch 2010), evaluated on estimates."""
    a = prm.kp * (p_des - p) + prm.kv * (v_des - v)
    a[2] = np.clip(a[2], -3.0, 4.0)
    lim = G * np.tan(prm.max_tilt)
    h = np.hypot(a[0], a[1])
    if h > lim:
        a[:2] *= lim / h
    f = a + G * E3
    thrust = float(np.clip(prm.mass * (f @ R[:, 2]), 0.0, prm.thrust_max * prm.mass * G))
    b3 = f / np.linalg.norm(f)
    b1c = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0])
    b2 = np.cross(b3, b1c)
    b2 /= np.linalg.norm(b2)
    Rd = np.column_stack([np.cross(b2, b3), b2, b3])
    E = Rd.T @ R - R.T @ Rd
    eR = 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
    torque = -J * prm.k_att ** 2 * eR - J * 2.0 * prm.zeta_att * prm.k_att * w + np.cross(w, J * w)
    return thrust, torque
