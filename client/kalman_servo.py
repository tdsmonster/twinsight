"""kalman_servo.py — pure-math 2D visual-servo filtering, response curve and gain calibration.

No hardware / driver dependencies: NumPy (+ OpenCV only for PhaseCalibrator).

* KalmanFilter2D  — constant-velocity Kalman filter on [x, y, vx, vy] with velocity damping,
                    velocity clamp, warm-up and pipeline-delay feed-forward (predict(lookahead_s)).
* SpeedCurve      — three-segment non-linear gain curve with a hard, stateless dead-zone.
* PhaseCalibrator — cv2.phaseCorrelate based pixel/command gain estimation.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


# =========================================================================== Kalman
@dataclass(frozen=True)
class Estimate:
    x: float
    y: float
    vx: float
    vy: float
    horizon_s: float      # how far ahead of the last measurement this estimate is
    warm: bool            # False while still inside warm-up (no velocity extrapolation)


class KalmanFilter2D:
    """Constant-velocity Kalman filter, state ``[x, y, vx, vy]`` (both axes in one 4D state).

    Parameters
    ----------
    process_noise_pos / process_noise_vel : continuous white-noise spectral densities for
        position (px^2/s) and velocity (px^2/s^3). Q is scaled by dt.
    measurement_noise : measurement variance in px^2 (default 35.0 ~ +-6px 1-sigma: strongly
        smooths +-1..3px box jitter).
    velocity_damping : velocity decay rate in 1/s; v <- v * exp(-velocity_damping * dt) every
        propagation step and during look-ahead (0 = pure constant velocity).
    max_velocity : clamp of |v| in px/s (None/0 disables).
    warmup_frames : number of initial measurements during which velocity is NOT extrapolated.
    reset_timeout_s : if no measurement for this long, the filter resets itself (None disables).
    """

    def __init__(
        self,
        process_noise_pos: float = 1.0,
        process_noise_vel: float = 4000.0,
        measurement_noise: float = 35.0,
        velocity_damping: float = 0.0,
        max_velocity: Optional[float] = 5000.0,
        warmup_frames: int = 2,
        reset_timeout_s: Optional[float] = 0.5,
        initial_velocity_var: float = 1e6,
    ):
        if measurement_noise <= 0:
            raise ValueError("measurement_noise must be > 0")
        self.process_noise_pos = float(process_noise_pos)
        self.process_noise_vel = float(process_noise_vel)
        self.measurement_noise = float(measurement_noise)
        self.velocity_damping = float(velocity_damping)
        self.max_velocity = max_velocity
        self.warmup_frames = int(warmup_frames)
        self.reset_timeout_s = reset_timeout_s
        self.initial_velocity_var = float(initial_velocity_var)
        self._H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        self._R = np.eye(2) * self.measurement_noise
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.x = np.zeros(4)
        self.P = np.diag([self.measurement_noise, self.measurement_noise,
                          self.initial_velocity_var, self.initial_velocity_var])
        self.n_updates = 0
        self.t_last: Optional[float] = None
        self.last_delay_s = 0.0
        self.resets = getattr(self, "resets", -1) + 1

    @property
    def initialized(self) -> bool:
        return self.n_updates > 0

    @property
    def warm(self) -> bool:
        return self.n_updates > self.warmup_frames

    def is_stale(self, now: Optional[float] = None) -> bool:
        if self.t_last is None or self.reset_timeout_s is None:
            return False
        now = time.perf_counter() if now is None else now
        return now - self.t_last > self.reset_timeout_s

    # ------------------------------------------------------------------ core
    def _transition(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        d = math.exp(-self.velocity_damping * dt) if self.velocity_damping > 0 else 1.0
        # position integrates the damped velocity exactly: int_0^dt e^{-c t} dt
        if self.velocity_damping > 0:
            g = (1.0 - d) / self.velocity_damping
        else:
            g = dt
        F = np.array([[1, 0, g, 0], [0, 1, 0, g], [0, 0, d, 0], [0, 0, 0, d]], dtype=float)
        qp, qv = self.process_noise_pos, self.process_noise_vel
        # discretised continuous white-noise acceleration model + independent position noise
        Q = np.zeros((4, 4))
        dt2, dt3 = dt * dt, dt * dt * dt
        for i in (0, 1):
            Q[i, i] = qp * dt + qv * dt3 / 3.0
            Q[i, i + 2] = Q[i + 2, i] = qv * dt2 / 2.0
            Q[i + 2, i + 2] = qv * dt
        return F, Q

    def _clamp_velocity(self) -> None:
        if not self.max_velocity:
            return
        speed = math.hypot(self.x[2], self.x[3])
        if speed > self.max_velocity:
            self.x[2:] *= self.max_velocity / speed

    def update(self, zx: float, zy: float, t: Optional[float] = None,
               delay_s: Optional[float] = None) -> Estimate:
        """Fuse a measurement taken at time ``t`` (the frame's capture/send time).

        ``delay_s`` (pipeline lag measured by udp_pipeline) is remembered and used by
        ``predict`` as the default feed-forward horizon.
        """
        t = time.perf_counter() if t is None else t
        if delay_s is not None:
            self.last_delay_s = float(delay_s)
        if self.t_last is not None and self.reset_timeout_s is not None and t - self.t_last > self.reset_timeout_s:
            keep = self.last_delay_s
            self.reset()
            self.last_delay_s = keep
        z = np.array([zx, zy], dtype=float)
        if self.n_updates == 0:
            self.x[:] = (z[0], z[1], 0.0, 0.0)
            self.P = np.diag([self.measurement_noise, self.measurement_noise,
                              self.initial_velocity_var, self.initial_velocity_var])
        else:
            dt = max(t - self.t_last, 1e-6)
            F, Q = self._transition(dt)
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q
            H = self._H
            y = z - H @ self.x
            S = H @ self.P @ H.T + self._R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(4) - K @ H) @ self.P
            self.P = 0.5 * (self.P + self.P.T)
            self._clamp_velocity()
        self.n_updates += 1
        self.t_last = t
        return self.predict(0.0, delay_s=0.0)

    def predict(self, lookahead_s: float = 0.0, delay_s: Optional[float] = None,
                now: Optional[float] = None) -> Optional[Estimate]:
        """Estimate the target position ``delay_s + lookahead_s`` after the last measurement.

        ``delay_s`` defaults to the last pipeline delay handed to ``update`` (module 1's
        ``delay_s``), so ``predict(extra)`` == "where is the target *now* + extra".
        If ``now`` is given, the age of the last measurement (now - t_last) is used instead of
        ``delay_s`` (useful when the measurement timestamp is the capture time).
        Returns None when uninitialised or timed out (auto-reset).
        """
        if not self.initialized:
            return None
        if now is not None and self.is_stale(now):
            self.reset()
            return None
        if now is not None and self.t_last is not None:
            base = max(0.0, now - self.t_last)
        else:
            base = self.last_delay_s if delay_s is None else float(delay_s)
        h = max(0.0, base + float(lookahead_s))
        x, y, vx, vy = (float(v) for v in self.x)
        if not self.warm:
            return Estimate(x, y, 0.0, 0.0, h, False)
        if self.velocity_damping > 0:
            c = self.velocity_damping
            d = math.exp(-c * h)
            g = (1.0 - d) / c
        else:
            d, g = 1.0, h
        return Estimate(x + vx * g, y + vy * g, vx * d, vy * d, h, True)


# =========================================================================== SpeedCurve
class SpeedCurve:
    """Three-segment non-linear multiplier ``m(d)`` for a pixel error ``d``.

    * ``d <= deadzone``                      -> exactly 0.0 (no residual, no hidden state)
    * ``deadzone < d < snap_radius``         -> ``min_mult * snap_boost`` (fast final convergence)
    * ``snap_radius <= d < near_radius``     -> power ease ``p(d) = 1 - (1 - d/near_radius)**exponent``,
      affinely rescaled so it starts at the snap value and ends at 1.0 (continuous at both ends)
    * ``d >= near_radius``                   -> linear from 1.0 at ``near_radius`` to ``max_mult`` at
      ``far_radius`` (clamped beyond)

    The curve is a pure function of the *current* error: there is deliberately no global
    sub-pixel residual accumulator, so inside the dead-zone the output is a hard 0.
    """

    def __init__(self, deadzone: float = 1.0, snap_radius: float = 4.0, near_radius: float = 40.0,
                 far_radius: float = 300.0, min_mult: float = 0.35, max_mult: float = 1.8,
                 snap_boost: float = 1.5, exponent: float = 2.0):
        if not (0 <= deadzone <= snap_radius < near_radius < far_radius):
            raise ValueError("require 0 <= deadzone <= snap_radius < near_radius < far_radius")
        if exponent <= 0:
            raise ValueError("exponent must be > 0")
        self.deadzone = float(deadzone)
        self.snap_radius = float(snap_radius)
        self.near_radius = float(near_radius)
        self.far_radius = float(far_radius)
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)
        self.snap_boost = float(snap_boost)
        self.exponent = float(exponent)
        self._snap_val = self.min_mult * self.snap_boost
        self._p_snap = self._power(self.snap_radius)

    def configure(
        self,
        *,
        deadzone: Optional[float] = None,
        snap_radius: Optional[float] = None,
        near_radius: Optional[float] = None,
        far_radius: Optional[float] = None,
        min_mult: Optional[float] = None,
        max_mult: Optional[float] = None,
        snap_boost: Optional[float] = None,
        exponent: Optional[float] = None,
    ) -> None:
        dz = self.deadzone if deadzone is None else max(0.0, float(deadzone))
        sr = self.snap_radius if snap_radius is None else max(dz, float(snap_radius))
        nr = self.near_radius if near_radius is None else max(sr + 1.0, float(near_radius))
        fr = self.far_radius if far_radius is None else max(nr + 1.0, float(far_radius))
        self.deadzone = dz
        self.snap_radius = sr
        self.near_radius = nr
        self.far_radius = fr
        if min_mult is not None:
            self.min_mult = max(0.05, float(min_mult))
        if max_mult is not None:
            self.max_mult = max(0.5, float(max_mult))
        if snap_boost is not None:
            self.snap_boost = max(0.1, float(snap_boost))
        if exponent is not None:
            self.exponent = max(0.2, float(exponent))
        self._snap_val = self.min_mult * self.snap_boost
        self._p_snap = self._power(self.snap_radius)

    def _power(self, d: float) -> float:
        return 1.0 - (1.0 - d / self.near_radius) ** self.exponent

    def __call__(self, distance: float) -> float:
        d = abs(float(distance))
        if d <= self.deadzone:
            return 0.0
        if d < self.snap_radius:
            return self._snap_val
        if d < self.near_radius:
            denom = 1.0 - self._p_snap
            u = (self._power(d) - self._p_snap) / denom if denom > 1e-12 else 1.0
            return self._snap_val + (1.0 - self._snap_val) * u
        u = min(1.0, (d - self.near_radius) / (self.far_radius - self.near_radius))
        return 1.0 + (self.max_mult - 1.0) * u

    multiplier = __call__

    def step(self, dx: float, dy: float, gain: float = 1.0, quantize: bool = False) -> Tuple[float, float]:
        """Per-tick move command for an error vector. Stateless: identical inputs -> identical outputs.

        With ``quantize=True`` the command is rounded to integer counts *without* carrying the
        rounding residual to the next tick.
        """
        d = math.hypot(dx, dy)
        m = self(d)
        if m == 0.0:
            return (0, 0) if quantize else (0.0, 0.0)
        mx, my = dx * m * gain, dy * m * gain
        if quantize:
            return int(round(mx)), int(round(my))
        return mx, my


# =========================================================================== PhaseCalibrator
Delta = Union[float, Sequence[float]]


def _to_gray_f32(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 3:
        if a.shape[2] == 4:
            a = a[:, :, :3]
        a = a.astype(np.float32)
        a = a[:, :, 0] * 0.114 + a[:, :, 1] * 0.587 + a[:, :, 2] * 0.299  # BGR
    return np.ascontiguousarray(a, dtype=np.float32)


def _center_crop(a: np.ndarray, ratio: float) -> np.ndarray:
    if not (0 < ratio <= 1):
        raise ValueError("crop_ratio must be in (0, 1]")
    h, w = a.shape[:2]
    ch, cw = max(8, int(round(h * ratio))), max(8, int(round(w * ratio)))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return a[y0:y0 + ch, x0:x0 + cw]


def measure_shift(frame_before: np.ndarray, frame_after: np.ndarray,
                  crop_ratio: float = 0.6) -> Tuple[float, float, float]:
    """Sub-pixel translation (dx, dy, response) of ``frame_after`` relative to ``frame_before``."""
    import cv2

    a = _center_crop(_to_gray_f32(frame_before), crop_ratio)
    b = _center_crop(_to_gray_f32(frame_after), crop_ratio)
    if a.shape != b.shape:
        raise ValueError("frames must have identical shape")
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return float(dx), float(dy), float(resp)


def estimate_gain(frame_before: np.ndarray, frame_after: np.ndarray, input_delta: Delta,
                  crop_ratio: float = 0.6) -> Union[float, Tuple[float, float]]:
    """Gain ``K = actual_pixel_shift / input_delta``.

    * scalar ``input_delta`` -> scalar K = |shift| / |input_delta| (signed by the dominant axis
      agreement of the measured shift with the input sign).
    * ``(dx, dy)`` input     -> per-axis (Kx, Ky); an axis with zero input yields ``nan``.
    """
    sx, sy, _ = measure_shift(frame_before, frame_after, crop_ratio)
    return _gain_from_shift(sx, sy, input_delta)


def _gain_from_shift(sx: float, sy: float, input_delta: Delta) -> Union[float, Tuple[float, float]]:
    if np.isscalar(input_delta):
        d = float(input_delta)
        if d == 0:
            raise ValueError("input_delta must be non-zero")
        mag = math.hypot(sx, sy)
        dominant = sx if abs(sx) >= abs(sy) else sy
        sign = 1.0 if (dominant >= 0) == (d >= 0) else -1.0
        return sign * mag / abs(d)
    dx, dy = (float(v) for v in input_delta)
    kx = sx / dx if dx != 0 else float("nan")
    ky = sy / dy if dy != 0 else float("nan")
    return kx, ky


class PhaseCalibrator:
    """Collects several (before, after, input_delta) samples and reports the median gain."""

    def __init__(self, crop_ratio: float = 0.6, min_response: float = 0.05):
        self.crop_ratio = crop_ratio
        self.min_response = min_response
        self.samples: List[Union[float, Tuple[float, float]]] = []
        self.rejected = 0

    estimate_gain = staticmethod(estimate_gain)

    def add_sample(self, frame_before, frame_after, input_delta: Delta) -> Optional[Union[float, Tuple[float, float]]]:
        sx, sy, resp = measure_shift(frame_before, frame_after, self.crop_ratio)
        if resp < self.min_response:
            self.rejected += 1
            return None
        k = _gain_from_shift(sx, sy, input_delta)
        self.samples.append(k)
        return k

    def gain(self) -> Optional[Union[float, Tuple[float, float]]]:
        if not self.samples:
            return None
        if np.isscalar(self.samples[0]):
            return float(np.median(np.asarray(self.samples, dtype=float)))
        arr = np.asarray(self.samples, dtype=float)
        return float(np.nanmedian(arr[:, 0])), float(np.nanmedian(arr[:, 1]))

    def reset(self) -> None:
        self.samples.clear()
        self.rejected = 0
