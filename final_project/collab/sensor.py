"""Quadcopter-mounted LiDAR: the midterm sensor model plus fog backscatter.

The base model (`lidar_project.model.sensor.LidarSensor`) supplies ray casting,
the LiDAR range equation with two-way Beer-Lambert extinction, threshold
detection, SNR-dependent range noise and rolling-scan motion skew. Its README
states that weather is attenuation only. This module adds

  * the Koschmieder relation between visibility and extinction, and
  * a stochastic fog-backscatter false-return model,

without modifying the base code. The backscatter suppression factor is an
illustrative, uncalibrated receiver parameter, in the same spirit as the base
model's illustrative materials.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from lidar_project import api
from lidar_project.model.sensor import C_LIGHT

CLEAR_EXTINCTION = 2.0e-4     # base default, ~20 km visibility
ENVIRONMENTS = {              # name -> meteorological visibility [m] (None = clear air)
    "clear": None, "light_fog": 100.0, "moderate_fog": 50.0, "dense_fog": 25.0}


def resolve_environment(env):
    """Environment name or numeric visibility [m] -> (name, visibility or None for clear air).

    Named levels are in ENVIRONMENTS; any other fog density is given as a number (40)
    or as its name ("fog_40m"), so missions can be run on a continuous fog scale.
    """
    if isinstance(env, str):
        if env in ENVIRONMENTS:
            return env, ENVIRONMENTS[env]
        if env.startswith("fog_") and env.endswith("m"):
            return env, float(env[4:-1])
        raise KeyError(f"unknown environment {env!r}")
    V = float(env)
    if V <= 0:
        raise ValueError("visibility must be positive")
    return f"fog_{V:g}m", V


def extinction_from_visibility(visibility_m):
    """Koschmieder: alpha = ln(1/0.02) / V = 3.912 / V."""
    return CLEAR_EXTINCTION if visibility_m is None else 3.912 / float(visibility_m)


def drone_lidar_config(visibility_m=None, **overrides):
    base = dict(n_channels=24, vfov_lower_deg=-30.0, vfov_upper_deg=10.0, measurements_per_cycle=360,
                n_beam_samples=1, rotations_per_s=10.0, max_range_m=60.0,
                air_extinction_per_m=extinction_from_visibility(visibility_m), return_mode="strongest")
    base.update(overrides)
    return api.build_sensor(base)


@dataclass
class FogParams:
    lidar_ratio_sr: float = 20.0        # extinction-to-backscatter ratio S of water droplets
    overlap_range_m: float = 2.0        # transmitter/receiver overlap: G(r) = 1 - exp(-(r/r_o)^2)
    suppression: float = 7.9e-4         # receiver soft-target rejection, set so p_fa = 6 % at V = 20 m (illustrative)
    max_range_m: float = 15.0           # backscatter is evaluated on [min_range, max_range]
    n_bins: int = 60


def backscatter_profile(cfg, fog: FogParams):
    """Mean fog-backscatter echo power versus range [W].

    P_bs(r) = kappa * P_t A_r eta * beta * (c tau / 2) * G(r) / r^2 * exp(-2 alpha r),
    with beta = alpha_fog / S. It is the soft-target form of the LiDAR equation:
    the scattering volume replaces the surface term rho cos(theta) / pi.
    """
    alpha = cfg.extinction_per_m
    beta = max(alpha - CLEAR_EXTINCTION, 0.0) / fog.lidar_ratio_sr
    r = np.linspace(cfg.min_range_m, fog.max_range_m, fog.n_bins)
    G = 1.0 - np.exp(-(r / fog.overlap_range_m) ** 2)
    depth = 0.5 * C_LIGHT * cfg.pulse_fwhm_ns * 1e-9
    P = fog.suppression * cfg.link_const * beta * depth * G / r ** 2 * np.exp(-2.0 * alpha * r)
    return r, P


def false_alarm_probability(cfg, fog: FogParams):
    """Per-beam probability of a detectable backscatter echo (speckle ~ Exp(1), noise ignored)."""
    r, P = backscatter_profile(cfg, fog)
    if P.max() <= 0:
        return 0.0
    w = P / P.sum()
    thr = cfg.snr_threshold * cfg.noise_rms_w
    return float(np.sum(w * np.exp(-thr / np.maximum(P, 1e-300))))


class DroneLidar:
    """One spinning LiDAR rigidly mounted at the quadcopter body origin."""

    def __init__(self, cfg, seed=0, fog: FogParams | None = None):
        self.cfg = cfg
        self.fog = fog or FogParams()
        self.sensor = api.LidarSensor(cfg, seed=seed)
        self.rng = np.random.default_rng(seed + 7919)
        self.el = np.radians(cfg.elevations_deg())
        self.az = np.radians(cfg.azimuths_deg())
        AZ, EL = np.meshgrid(self.az, self.el, indexing="ij")
        self.d_loc = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], -1).reshape(-1, 3)
        self.t_fire = ((np.degrees(AZ) - cfg.hfov_start_deg) / 360.0 * cfg.scan_period_s).ravel()
        self._r, self._P = backscatter_profile(cfg, self.fog)
        self._cdf = np.cumsum(self._P) / self._P.sum() if self._P.max() > 0 else None

    def scan(self, scene, position, yaw, pitch, roll, velocity, yaw_rate):
        """One sweep starting at the given pose. Angles in radians (R = Rz Ry Rx).

        Returns per-beam arrays over all N = n_az * n_ch beams (azimuth-major order):
        range (NaN = no return), power, truth flags, plus the fixed beam geometry.
        Points are r * d_loc in the *moving* sensor frame, i.e. still motion-skewed.
        """
        cfg = self.cfg
        self.sensor.pose = api.SensorPose(position=tuple(position), roll_deg=np.degrees(roll),
                                          pitch_deg=np.degrees(pitch), yaw_deg=np.degrees(yaw),
                                          velocity=tuple(velocity), yaw_rate_deg_s=np.degrees(yaw_rate))
        pc = self.sensor.scan(scene)
        N = len(self.d_loc)
        rng_img = pc.range_image.T.ravel()            # back to azimuth-major beam order
        found = np.isfinite(rng_img)
        rng_m = np.full(N, np.nan)
        power = np.zeros(N)
        label = np.full(N, -1)
        rng_m[found], power[found], label[found] = pc.range_m, pc.power_w, pc.label_id
        is_false = np.zeros(N, bool)

        if self._cdf is not None:                     # fog backscatter
            k = np.searchsorted(self._cdf, self.rng.random(N)).clip(0, len(self._r) - 1)
            p_bs = self._P[k] * self.rng.exponential(1.0, N)
            p_meas = p_bs + (self.rng.normal(0.0, cfg.noise_rms_w, N) if cfg.noise_enabled else 0.0)
            det = p_meas >= cfg.snr_threshold * cfg.noise_rms_w
            if cfg.return_mode == "first":
                win = det & (~found | (self._r[k] < rng_m))
            else:                                     # strongest (default); 'last' keeps the surface
                win = det & (~found | (p_meas > power)) if cfg.return_mode == "strongest" else det & ~found
            jitter = self.rng.uniform(-0.5, 0.5, N) * (self._r[1] - self._r[0])
            rng_m[win] = (self._r[k] + jitter)[win]
            power[win], label[win], is_false[win] = p_meas[win], -1, True
        return dict(range=rng_m, power=power, label=label, is_false=is_false, valid=np.isfinite(rng_m),
                    label_names=pc.label_names)


def beam_points(lidar: DroneLidar, scan, mask=None):
    m = scan["valid"] if mask is None else mask
    return scan["range"][m, None] * lidar.d_loc[m]


def corrected_reflectivity(cfg, rng_m, power):
    """Range- and extinction-compensated apparent reflectance rho*cos(theta)."""
    return power * np.pi * rng_m ** 2 / cfg.link_const * np.exp(2.0 * cfg.extinction_per_m * rng_m)


def deskew(lidar: DroneLidar, pts, mask, R_body, v_world, yaw_rate):
    """Undo rolling-scan skew with the *estimated* motion: express points in the scan-start body frame.

    During the sweep the base model moves the sensor as o(t) = o + v t and
    R(t) = Rz(psi_dot t) R_0, so p_start = R_0^T (v t + Rz(psi_dot t) R_0 p_s).
    """
    t = lidar.t_fire[mask]
    a = yaw_rate * t
    c, s = np.cos(a), np.sin(a)
    w = pts @ R_body.T
    w = np.stack([c * w[:, 0] - s * w[:, 1], s * w[:, 0] + c * w[:, 1], w[:, 2]], 1) + np.outer(t, v_world)
    return w @ R_body
