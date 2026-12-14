# -*- coding: utf-8 -*-
"""
speed_comp.py — 闭环发鼠量速度前馈 + 姿态自适应 + 过零阻尼与近心轴锁

设计依据（移植并经 165Hz 闭环仿真验证）：
1. SpeedCompensation（源自 saga-capture-aim SpeedCompensation.h）：
   - 不依赖全局图像坐标系或卡尔曼平滑，直接统计过去 ~120ms 实际下发给鼠标的位移速率；
   - 必须通过连续同向跟踪确认门控（>= 4 帧 & >= 35ms，且图像相对位移 trend 未在急速拉近）才激活，
     确保静态甩枪拉镜阶段绝对不提前介入；
   - 采用“慢起快放”（tau_up=0.12s, tau_down=0.025s）与反向快速解除机制，兼顾消除 2~3px 稳态滞后与急停少超调。
2. adjust_aim_y_for_posture（源自 Axiom-AI-Aimbot ai_aiming.py）：
   - 当目标框宽高比 w/h >= 1.25（蹲伏/趴卧/滑铲）时，自动把向上抬枪比例 body_y_offset 退回躯干中心，避免打空气。
3. apply_anti_overshoot（源自 Delta-Force-Makcu mouse_ctrl.py）：
   - 误差过零瞬间（error * last_error < 0）在非持续稳态跟随时衰减输出并清空亚像素残差；
   - 进入近心半径（<= 15px）且主轴误差远超副轴（ratio > 2.2）时适度压低副轴增益，抑制画圆椭圆轨。
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple


class SpeedCompensation:
    """基于实际发鼠速率的闭环前馈控制器（零图像额外开销）。"""

    __slots__ = (
        'strength', 'tau_up', 'tau_down',
        '_rate_x', '_rate_y', '_trend_x', '_trend_y',
        '_dir_x', '_dir_y', '_dur_x', '_dur_y',
        '_samples_x', '_samples_y', '_active_x', '_active_y',
        '_prev_ex', '_prev_ey', '_last_t',
    )

    def __init__(self, strength: float = 0.72, tau_up: float = 0.12, tau_down: float = 0.025) -> None:
        self.strength = max(0.0, min(0.95, float(strength)))
        self.tau_up = max(0.02, float(tau_up))
        self.tau_down = max(0.005, float(tau_down))
        self.reset()

    def reset(self) -> None:
        self._rate_x = 0.0
        self._rate_y = 0.0
        self._trend_x = 0.0
        self._trend_y = 0.0
        self._dir_x = 0
        self._dir_y = 0
        self._dur_x = 0.0
        self._dur_y = 0.0
        self._samples_x = 0
        self._samples_y = 0
        self._active_x = False
        self._active_y = False
        self._prev_ex: Optional[float] = None
        self._prev_ey: Optional[float] = None
        self._last_t: Optional[float] = None

    @property
    def active(self) -> Tuple[bool, bool]:
        return (self._active_x, self._active_y)

    def lead_offset(self, lead_ms: float, max_lead_px: float = 30.0) -> Tuple[float, float]:
        """仅在已确认稳态跟踪时输出轻量速度前瞻偏移（用于补偿双机半个 RTT 的图像年龄差）。"""
        ms = max(0.0, float(lead_ms or 0.0))
        if ms <= 0.0:
            return 0.0, 0.0
        dt_l = ms * 0.001
        cap = max(1.0, float(max_lead_px))
        lx = max(-cap, min(cap, self._rate_x * dt_l)) if self._active_x else 0.0
        ly = max(-cap, min(cap, self._rate_y * dt_l)) if self._active_y else 0.0
        return lx, ly

    def step(
        self,
        err_x: float,
        err_y: float,
        cmd_x_prev: float,
        cmd_y_prev: float,
        now: float,
        same_target: bool = True,
        lead_ms: float = 0.0,
    ) -> Tuple[float, float]:
        if not same_target or self._last_t is None:
            self.reset()
            self._last_t = now
            self._prev_ex = err_x
            self._prev_ey = err_y
            return 0.0, 0.0

        dt = now - self._last_t
        if dt <= 1e-4:
            return 0.0, 0.0
        if dt > 0.125:
            self.reset()
            self._last_t = now
            self._prev_ex = err_x
            self._prev_ey = err_y
            return 0.0, 0.0

        self._last_t = now
        if self._prev_ex is None or self._prev_ey is None:
            self._prev_ex = err_x
            self._prev_ey = err_y
            return 0.0, 0.0

        delta_x = err_x - self._prev_ex
        delta_y = err_y - self._prev_ey
        self._prev_ex = err_x
        self._prev_ey = err_y

        fx = self._advance_axis('x', err_x, delta_x, cmd_x_prev / dt, dt, lead_ms)
        fy = self._advance_axis('y', err_y, delta_y, cmd_y_prev / dt, dt, lead_ms)
        return fx, fy

    def _advance_axis(self, ax: str, err: float, delta: float, cmd_rate: float, dt: float, lead_ms: float = 0.0) -> float:
        vis_rate = delta / dt
        a_tr = 1.0 - math.exp(-dt / 0.030)
        prev_trend = getattr(self, f'_trend_{ax}')
        trend = prev_trend + (vis_rate - prev_trend) * a_tr

        prev_rate = getattr(self, f'_rate_{ax}')
        clamped_cmd = max(-2000.0, min(2000.0, cmd_rate))
        tau = self.tau_up if (abs(clamped_cmd) > abs(prev_rate) and clamped_cmd * prev_rate >= 0.0) else self.tau_down
        a_rt = 1.0 - math.exp(-dt / tau)
        rate = prev_rate + (clamped_cmd - prev_rate) * a_rt

        active = getattr(self, f'_active_{ax}')
        d_prev = getattr(self, f'_dir_{ax}')
        dur = getattr(self, f'_dur_{ax}')
        samples = getattr(self, f'_samples_{ax}')

        if not active:
            d = 1 if rate > 4.0 else (-1 if rate < -4.0 else 0)
            persistent = (err * d > 0.0) and (abs(trend) <= max(35.0, abs(rate) * 0.45))
            if d == 0 or d != d_prev:
                dur = 0.0
                samples = 0
                d_prev = d
            if persistent and d != 0:
                dur += dt
                samples += 1
                if samples >= 4 and dur >= 0.035:
                    active = True
            else:
                dur = max(0.0, dur - dt * 0.5)
        else:
            d_act = 1 if rate >= 0.0 else -1
            if abs(rate) < 4.0 and abs(trend) < 25.0:
                rate = 0.0
                active = False
                dur = 0.0
                samples = 0
            elif err * d_act < -(0.5 + abs(rate) * max(0.0, float(lead_ms)) * 0.001) and trend * d_act < -15.0:
                rate = 0.0
                active = False
                dur = 0.0
                samples = 0

        setattr(self, f'_trend_{ax}', trend)
        setattr(self, f'_rate_{ax}', rate)
        setattr(self, f'_active_{ax}', active)
        setattr(self, f'_dir_{ax}', d_prev)
        setattr(self, f'_dur_{ax}', dur)
        setattr(self, f'_samples_{ax}', samples)

        if not active or self.strength <= 0.0:
            return 0.0
        return rate * dt * self.strength


def effective_y_offset(tw: float, th: float, body_y_offset: float, posture_aware: bool = True) -> float:
    """根据检测框宽高比自适应调整瞄准高度偏移：蹲伏/趴卧目标退回框中心。"""
    off = float(body_y_offset or 0.0)
    if not posture_aware or tw <= 0.0 or th <= 0.0:
        return off
    aspect = float(tw) / float(th)
    if aspect >= 1.25:
        return 0.0
    if aspect > 1.0:
        blend = (1.25 - aspect) / 0.25
        return off * blend
    return off


def apply_anti_overshoot(
    fx: float,
    fy: float,
    ex: float,
    ey: float,
    last_ex: float,
    last_ey: float,
    ff_x: float = 0.0,
    ff_y: float = 0.0,
    mover: Optional[Any] = None,
    zero_cross_damp: float = 0.45,
    axis_lock_ratio: float = 2.2,
    axis_lock_scale: float = 0.45,
    close_radius: float = 15.0,
) -> Tuple[float, float]:
    """过零阻尼（清残差）+ 近心单轴锁定（抑制椭圆画圆）。"""
    if ex * last_ex < 0.0:
        fx *= zero_cross_damp
        if mover is not None:
            lock = getattr(mover, '_lock', None) or getattr(mover, '_rem_lock', None)
            if lock is not None:
                with lock:
                    if hasattr(mover, '_rem_x'):
                        mover._rem_x = 0.0
            elif hasattr(mover, '_rem_x'):
                mover._rem_x = 0.0

    if ey * last_ey < 0.0:
        fy *= zero_cross_damp
        if mover is not None:
            lock = getattr(mover, '_lock', None) or getattr(mover, '_rem_lock', None)
            if lock is not None:
                with lock:
                    if hasattr(mover, '_rem_y'):
                        mover._rem_y = 0.0
            elif hasattr(mover, '_rem_y'):
                mover._rem_y = 0.0

    dist = math.hypot(ex, ey)
    if dist < close_radius:
        ax, ay = abs(ex), abs(ey)
        if ax > ay * axis_lock_ratio and abs(ff_y) < 0.15:
            fy *= axis_lock_scale
        elif ay > ax * axis_lock_ratio and abs(ff_x) < 0.15:
            fx *= axis_lock_scale

    return fx, fy
