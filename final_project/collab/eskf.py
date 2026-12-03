"""Error-state Kalman filter: IMU strapdown prediction, LiDAR (GICP) pose update.

Nominal state x = (p, v, R, b_a, b_g); error state dx = (dp, dv, dtheta, db_a, db_g)
with R_true = R Exp(dtheta).
"""
from __future__ import annotations

import numpy as np

from .quad import G, E3
from .se3 import exp_so3, hat, log_so3, make_T


class ESKF:
    def __init__(self, p0, R0, imu, pose_sigma=(0.02, 0.005)):
        self.p = np.asarray(p0, float).copy()
        self.v = np.zeros(3)
        self.R = np.asarray(R0, float).copy()
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.P = np.diag([1e-4] * 3 + [1e-4] * 3 + [1e-4] * 3 + [imu.accel_bias ** 2] * 3 + [imu.gyro_bias ** 2] * 3)
        self.imu = imu
        self.Rm = np.diag([pose_sigma[0] ** 2] * 3 + [pose_sigma[1] ** 2] * 3)
        self.w_hat = np.zeros(3)
        self._acc_dt = 0.0
        self._a_body = np.zeros(3)

    def predict(self, am, wm, dt, cov_every=0.04):
        a_b = am - self.ba
        self.w_hat = wm - self.bg
        a = self.R @ a_b - G * E3
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        self.R = self.R @ exp_so3(self.w_hat * dt)
        self._acc_dt += dt
        self._a_body = a_b
        if self._acc_dt >= cov_every - 1e-9:
            self._propagate_cov(self._acc_dt)
            self._acc_dt = 0.0

    def _propagate_cov(self, dt):
        F = np.eye(15)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -self.R @ hat(self._a_body) * dt
        F[3:6, 9:12] = -self.R * dt
        F[6:9, 6:9] = exp_so3(-self.w_hat * dt)
        F[6:9, 12:15] = -np.eye(3) * dt
        im = self.imu
        q = np.concatenate([np.zeros(3), np.full(3, (3 * im.accel_noise) ** 2 * dt),
                            np.full(3, (3 * im.gyro_noise) ** 2 * dt),
                            np.full(3, im.accel_bias_rw ** 2 * dt), np.full(3, im.gyro_bias_rw ** 2 * dt)])
        self.P = F @ self.P @ F.T + np.diag(q)

    def update_pose(self, T_meas, H_reg=None, kappa=10.0):
        """Fuse a 6-DoF pose measurement (position, orientation) from scan registration.

        If the registration information matrix H_reg (rotation, translation about the sensor, world axes)
        is given, the measurement covariance is kappa * H_reg^-1 plus a floor, so directions the scan
        geometry does not constrain (e.g. along a corridor wall in fog) are left to the IMU.
        """
        Rm = self.Rm
        if H_reg is not None:
            C = kappa * np.linalg.inv(H_reg + 1e-3 * np.eye(6))
            A = np.zeros((6, 6))
            A[0:3, 3:6] = np.eye(3)             # position <- translation
            A[3:6, 0:3] = self.R.T              # local rotation error <- world rotation
            Rm = A @ C @ A.T + self.Rm
        scale = 1.0
        y = np.concatenate([T_meas[:3, 3] - self.p, log_so3(self.R.T @ T_meas[:3, :3])])
        H = np.zeros((6, 15))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 6:9] = np.eye(3)
        S = H @ self.P @ H.T + Rm * scale
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        self.p += dx[0:3]
        self.v += dx[3:6]
        self.R = self.R @ exp_so3(dx[6:9])
        self.ba += dx[9:12]
        self.bg += dx[12:15]
        A = np.eye(15) - K @ H
        self.P = A @ self.P @ A.T + K @ (Rm * scale) @ K.T
        return y

    @property
    def T(self):
        return make_T(self.R, self.p)
