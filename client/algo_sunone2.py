# -*- coding: utf-8 -*-
"""
algo_sunone2.py — 忠实复刻 SunOner/sunone_aimbot_2 核心追踪与鼠标控制算法
============================================================================
源码对照：
  1. sunone_aimbot_2/mouse/AimbotTarget.cpp:
      * mergeHeadBody: 将落入身体上半区域([-15%~+115% w, -20%~+65% h])的头框并入身体框，
        以身体框维持稳定轨迹身份，以头框偏移作为 pivot 瞄点
      * MultiTargetTracker: 匈牙利最优分配 (hungarianMinimize) + 预测位置/IoU/速度/miss 门控 +
        锁人状态宽容 (+8帧、1.6x搜索门控) + 指数平滑速度估计 + 失帧外推速度衰减
  2. sunone_aimbot_2/include/aim_kalman.h:
      * AimKalman2D: 独立 X/Y 轴常速度卡尔曼滤波 + 速度阻尼 exp(-damping*dt) + 预热帧门控 +
        观测延迟 lookahead += observation_delay 自动前馈
  3. sunone_aimbot_2/mouse/mouse.cpp & nodes/node_graph.cpp:
      * MotionCompensation: 记录已发鼠的时间戳队列，按观测抓取时间扣减自运动位移
      * graphSpeedCurve: 极近吸附(snap_boost) + 近身幂曲线 + 远距线性三段速度曲线
      * pixelsToCounts + applyMouseSpeed + WindMouse (buildWindSteps, 可选开关)
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Hungarian Minimum Cost Assignment (AimbotTarget.cpp:143-220)
# ---------------------------------------------------------------------------
def hungarian_minimize(costs: Sequence[Sequence[float]]) -> List[int]:
    n = len(costs)
    if n == 0:
        return []
    m = len(costs[0])
    if m == 0:
        return [-1] * n

    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row = costs[i0 - 1]
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = row[j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            assignment[p[j] - 1] = j - 1
    return assignment


# ---------------------------------------------------------------------------
# 2. MultiTargetTracker + mergeHeadBody (AimbotTarget.cpp:127-711)
# ---------------------------------------------------------------------------
@dataclass
class TargetSelectionSettings:
    class_player: int = 0
    class_head: int = 1
    filter_classes: bool = True
    prefer_head: bool = True
    merge_head_body: bool = True
    apply_offsets: bool = True
    body_offset: float = 0.15   # 相对框中心或顶部的偏移语义：原版为 box.y + h * body_offset (0.15=从顶向下15%)
    head_offset: float = 0.50   # 注意：原版默认 0.05(头顶偏上) 或中心 0.50，按需调参
    max_missed_frames: int = 6


@dataclass
class LockedTargetInfo:
    track_id: int = -1
    observed_this_frame: bool = False
    missed_frames: int = 0
    confidence: float = 0.0
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    x: float = 0.0       # 左上角 x
    y: float = 0.0       # 左上角 y
    w: float = 0.0
    h: float = 0.0
    class_id: int = -1
    pivot_x: float = 0.0
    pivot_y: float = 0.0


@dataclass
class _DetectionCandidate:
    x: float
    y: float
    w: float
    h: float
    class_id: int
    confidence: float
    pivot_x: float
    pivot_y: float


@dataclass
class _TrackState:
    id: int
    x: float
    y: float
    w: float
    h: float
    vx: float
    vy: float
    class_id: int
    confidence: float
    hits: int
    missed: int
    observed_this_frame: bool
    pivot_x: float
    pivot_y: float
    last_update: float


def _rect_iou(ax: float, ay: float, aw: float, ah: float,
              bx: float, by: float, bw: float, bh: float) -> float:
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    ua = aw * ah + bw * bh - inter
    if ua <= 1e-6:
        return 0.0
    return inter / ua


class MultiTargetTrackerSunone2:
    """对应 sunone_aimbot_2 MultiTargetTracker（输入框格式为中心点 dicts: x, y, w, h, conf, cls）。"""

    def __init__(self, settings: Optional[TargetSelectionSettings] = None) -> None:
        self.settings = settings or TargetSelectionSettings()
        self.tracks: List[_TrackState] = []
        self.next_id: int = 1
        self.locked_track_id: int = -1
        self.max_missed_frames: int = self.settings.max_missed_frames
        self.frame_dt_mean_s: float = 1.0 / 90.0
        self.last_tracker_frame_t: Optional[float] = None

    def reset(self) -> None:
        self.tracks.clear()
        self.next_id = 1
        self.locked_track_id = -1
        self.frame_dt_mean_s = 1.0 / 90.0
        self.last_tracker_frame_t = None

    def _find_idx(self, tid: int) -> int:
        for i, t in enumerate(self.tracks):
            if t.id == tid:
                return i
        return -1

    def _allowed_missed(self, t: _TrackState) -> int:
        return self.max_missed_frames + (8 if t.id == self.locked_track_id else 0)

    def _prune_dead(self) -> None:
        self.tracks = [t for t in self.tracks if t.missed <= self._allowed_missed(t)]

    def _choose_best(self, screen_w: float, screen_h: float) -> int:
        if not self.tracks:
            return -1
        cx = screen_w * 0.5
        cy = screen_h * 0.5
        best_idx = -1
        best_score = float("inf")
        for i, t in enumerate(self.tracks):
            if t.missed > self._allowed_missed(t):
                continue
            dist = math.hypot(t.pivot_x - cx, t.pivot_y - cy)
            hit_bonus = min(5, t.hits) * 4.0
            miss_penalty = t.missed * 50.0
            score = dist + miss_penalty - hit_bonus
            if score < best_score:
                best_score = score
                best_idx = i
        return best_idx

    def update(
        self,
        dets_in: Sequence[Dict[str, Any]],
        screen_w: float,
        screen_h: float,
        observation_time: float,
        disable_headshot: bool = False,
        keep_current_lock: bool = True,
    ) -> Optional[LockedTargetInfo]:
        s = self.settings
        self.max_missed_frames = max(0, min(120, int(s.max_missed_frames)))
        now = float(observation_time)
        if self.last_tracker_frame_t is not None:
            fdt = now - self.last_tracker_frame_t
            if not math.isfinite(fdt) or fdt <= 0.0:
                fallback = max(1.0 / 500.0, min(0.25, self.frame_dt_mean_s))
                now = self.last_tracker_frame_t + fallback
                fdt = fallback
            fdt = max(1.0 / 500.0, min(0.25, fdt))
            self.frame_dt_mean_s = self.frame_dt_mean_s * 0.88 + fdt * 0.12
        self.last_tracker_frame_t = now

        class_player = s.class_player
        class_head = s.class_head
        body_off = s.body_offset if s.apply_offsets else 0.5
        head_off = s.head_offset if s.apply_offsets else 0.5

        for t in self.tracks:
            t.observed_this_frame = False

        dets: List[_DetectionCandidate] = []
        for d in dets_in:
            cls = int(d.get("cls", d.get("class_id", 0)))
            if disable_headshot:
                if cls == class_head or (s.filter_classes and cls != class_player):
                    continue
            else:
                if s.filter_classes and cls != class_player and cls != class_head:
                    continue
            bw = float(d["w"])
            bh = float(d["h"])
            if bw <= 0.0 or bh <= 0.0:
                continue
            bx = float(d["x"]) - bw * 0.5
            by = float(d["y"]) - bh * 0.5
            y_off = head_off if cls == class_head else body_off
            dets.append(_DetectionCandidate(
                x=bx, y=by, w=bw, h=bh,
                class_id=cls,
                confidence=float(d.get("conf", 0.0)),
                pivot_x=bx + bw * 0.5,
                pivot_y=by + bh * y_off,
            ))

        # 头身合并：保留身框稳定身份，pivot 切到头框
        if not disable_headshot and s.merge_head_body and dets:
            player_indices = [i for i, d in enumerate(dets) if d.class_id == class_player]
            if player_indices:
                drop_head = [False] * len(dets)
                has_head_pivot = [False] * len(dets)
                head_px = [0.0] * len(dets)
                head_py = [0.0] * len(dets)
                head_pdist = [float("inf")] * len(dets)

                for hi, h in enumerate(dets):
                    if h.class_id != class_head:
                        continue
                    hcx = h.x + h.w * 0.5
                    hcy = h.y + h.h * 0.5
                    best_pi = -1
                    best_d = float("inf")
                    for pi in player_indices:
                        p = dets[pi]
                        px1 = p.x - p.w * 0.15
                        px2 = p.x + p.w * 1.15
                        py1 = p.y - p.h * 0.20
                        py2 = p.y + p.h * 0.65
                        if not (px1 <= hcx <= px2 and py1 <= hcy <= py2):
                            continue
                        dist = math.hypot(hcx - (p.x + p.w * 0.5), hcy - (p.y + p.h * 0.5))
                        if dist < best_d:
                            best_d = dist
                            best_pi = pi
                    if best_pi >= 0:
                        drop_head[hi] = True
                        if not has_head_pivot[best_pi] or best_d < head_pdist[best_pi]:
                            has_head_pivot[best_pi] = True
                            head_pdist[best_pi] = best_d
                            head_px[best_pi] = h.x + h.w * 0.5
                            head_py[best_pi] = h.y + h.h * head_off

                merged: List[_DetectionCandidate] = []
                for i, d in enumerate(dets):
                    if drop_head[i]:
                        continue
                    if d.class_id == class_player and has_head_pivot[i]:
                        d.pivot_x = head_px[i]
                        d.pivot_y = head_py[i]
                    merged.append(d)
                dets = merged

        n_t = len(self.tracks)
        n_d = len(dets)
        det_assigned = [-1] * n_d
        track_assigned = [-1] * n_t
        k_unassigned_cost = 2.0
        k_invalid_cost = 1000000.0

        def compute_match_score(t: _TrackState, d: _DetectionCandidate, relaxed: bool) -> float:
            same_class = (d.class_id == t.class_id)
            class_swapped = False
            class_penalty = 0.0
            if not same_class:
                allow_swap = (
                    not disable_headshot and s.merge_head_body
                    and ((t.class_id == class_player and d.class_id == class_head)
                         or (t.class_id == class_head and d.class_id == class_player))
                )
                if not allow_swap:
                    return float("inf")
                class_swapped = True
                class_penalty = 0.18

            dt = max(1e-4, min(0.25, now - t.last_update))
            pred_cx = t.x + t.w * 0.5 + t.vx * dt
            pred_cy = t.y + t.h * 0.5 + t.vy * dt
            pred_x = pred_cx - t.w * 0.5
            pred_y = pred_cy - t.h * 0.5

            det_cx = d.x + d.w * 0.5
            det_cy = d.y + d.h * 0.5
            box_dist = math.hypot(det_cx - pred_cx, det_cy - pred_cy)
            pred_px = t.pivot_x + t.vx * dt
            pred_py = t.pivot_y + t.vy * dt
            pivot_dist = math.hypot(d.pivot_x - pred_px, d.pivot_y - pred_py)
            dist = pivot_dist if class_swapped else min(box_dist, pivot_dist)

            diag = math.hypot(t.w, t.h)
            speed = math.hypot(t.vx, t.vy)
            base_gate = max(24.0, diag * 1.15 + 10.0)
            speed_gate = speed * dt * (1.8 + t.missed * 0.35)
            miss_gate = t.missed * max(14.0, diag * 0.18)
            max_dist = (base_gate + speed_gate + miss_gate) * (1.6 if relaxed else 1.0)
            if dist > max_dist:
                return float("inf")

            ov = _rect_iou(pred_x, pred_y, t.w, t.h, d.x, d.y, d.w, d.h)
            miss_pen = t.missed * 0.025
            hit_bon = min(6, t.hits) * 0.01
            lock_bon = 0.10 if t.id == self.locked_track_id else 0.0
            return (dist / max_dist) + (1.0 - ov) * 0.30 + class_penalty + miss_pen - hit_bon - lock_bon

        if n_t > 0 and n_d > 0:
            mat_sz = max(n_t, n_d)
            costs = [[k_unassigned_cost] * mat_sz for _ in range(mat_sz)]
            for ti, t in enumerate(self.tracks):
                relaxed = (t.id == self.locked_track_id)
                for di, d in enumerate(dets):
                    sc = compute_match_score(t, d, relaxed)
                    costs[ti][di] = sc if math.isfinite(sc) else k_invalid_cost
            assign = hungarian_minimize(costs)
            for ti in range(n_t):
                di = assign[ti]
                if 0 <= di < n_d:
                    c = costs[ti][di]
                    if math.isfinite(c) and c < k_invalid_cost and c < k_unassigned_cost:
                        track_assigned[ti] = di
                        det_assigned[di] = ti

        max_reasonable_speed = max(screen_w, screen_h) * 3.5
        for ti, t in enumerate(self.tracks):
            di = track_assigned[ti]
            if di >= 0:
                d = dets[di]
                dt = max(1e-4, min(0.2, now - t.last_update))
                rvx = (d.pivot_x - t.pivot_x) / dt
                rvy = (d.pivot_y - t.pivot_y) / dt
                rspd = math.hypot(rvx, rvy)
                if rspd > max_reasonable_speed and rspd > 1e-4:
                    sc = max_reasonable_speed / rspd
                    rvx *= sc
                    rvy *= sc
                blend = 0.45 if t.id == self.locked_track_id else 0.35
                t.vx = t.vx * (1.0 - blend) + rvx * blend
                t.vy = t.vy * (1.0 - blend) + rvy * blend
                t.x, t.y, t.w, t.h = d.x, d.y, d.w, d.h
                t.pivot_x, t.pivot_y = d.pivot_x, d.pivot_y
                t.class_id = d.class_id
                t.confidence = d.confidence
                t.hits += 1
                t.missed = 0
                t.observed_this_frame = True
                t.last_update = now
            else:
                dt = max(0.0, min(0.2, now - t.last_update))
                t.x += t.vx * dt
                t.y += t.vy * dt
                t.pivot_x += t.vx * dt
                t.pivot_y += t.vy * dt
                decay = 0.90 if t.id == self.locked_track_id else 0.84
                t.vx *= decay
                t.vy *= decay
                t.missed += 1
                t.observed_this_frame = False
                t.last_update = now

        for di, d in enumerate(dets):
            if det_assigned[di] != -1:
                continue
            self.tracks.append(_TrackState(
                id=self.next_id,
                x=d.x, y=d.y, w=d.w, h=d.h,
                vx=0.0, vy=0.0,
                class_id=d.class_id,
                confidence=d.confidence,
                hits=1, missed=0,
                observed_this_frame=True,
                pivot_x=d.pivot_x, pivot_y=d.pivot_y,
                last_update=now,
            ))
            self.next_id += 1

        self._prune_dead()
        if self._find_idx(self.locked_track_id) < 0:
            self.locked_track_id = -1

        if not keep_current_lock or self.locked_track_id == -1:
            best_idx = self._choose_best(screen_w, screen_h)
            self.locked_track_id = self.tracks[best_idx].id if best_idx >= 0 else -1

        idx = self._find_idx(self.locked_track_id)
        if idx < 0:
            return None
        t = self.tracks[idx]
        if t.missed > self._allowed_missed(t):
            return None
        return LockedTargetInfo(
            track_id=t.id,
            observed_this_frame=t.observed_this_frame,
            missed_frames=t.missed,
            confidence=t.confidence,
            velocity_x=t.vx,
            velocity_y=t.vy,
            x=t.x, y=t.y, w=t.w, h=t.h,
            class_id=t.class_id,
            pivot_x=t.pivot_x,
            pivot_y=t.pivot_y,
        )


# ---------------------------------------------------------------------------
# 3. AimKalman2D (include/aim_kalman.h)
# ---------------------------------------------------------------------------
@dataclass
class AimKalmanSettings:
    enabled: bool = True
    process_noise_position: float = 40.0
    process_noise_velocity: float = 1800.0
    measurement_noise: float = 35.0
    velocity_damping: float = 0.5
    max_velocity: float = 20000.0
    warmup_frames: int = 2


class _AxisState:
    __slots__ = ("pos", "vel", "p00", "p01", "p10", "p11")

    def __init__(self) -> None:
        self.pos = 0.0
        self.vel = 0.0
        self.p00 = 150.0
        self.p01 = 0.0
        self.p10 = 0.0
        self.p11 = 700.0


class AimKalman2DSunone2:
    """完全对应 sunone_aimbot_2/include/aim_kalman.h。"""

    def __init__(self, settings: Optional[AimKalmanSettings] = None) -> None:
        self.settings = self._clamp_settings(settings or AimKalmanSettings())
        self.x_axis = _AxisState()
        self.y_axis = _AxisState()
        self.initialized = False
        self.warmup_remaining = self.settings.warmup_frames
        self.last_mx = 0.0
        self.last_my = 0.0

    @staticmethod
    def _clamp_settings(in_s: AimKalmanSettings) -> AimKalmanSettings:
        return AimKalmanSettings(
            enabled=bool(in_s.enabled),
            process_noise_position=max(1e-4, min(5000.0, float(in_s.process_noise_position))),
            process_noise_velocity=max(1e-4, min(50000.0, float(in_s.process_noise_velocity))),
            measurement_noise=max(1e-4, min(5000.0, float(in_s.measurement_noise))),
            velocity_damping=max(0.0, min(50.0, float(in_s.velocity_damping))),
            max_velocity=max(1.0, min(60000.0, float(in_s.max_velocity))),
            warmup_frames=max(0, min(100, int(in_s.warmup_frames))),
        )

    def reset(self) -> None:
        self.x_axis = _AxisState()
        self.y_axis = _AxisState()
        self.initialized = False
        self.warmup_remaining = self.settings.warmup_frames

    @staticmethod
    def _clamp_abs(v: float, lim: float) -> float:
        return max(-lim, min(lim, v))

    @staticmethod
    def _predict_axis(ax: _AxisState, damping: float, lookahead: float) -> float:
        if lookahead <= 0.0:
            return ax.pos
        if damping <= 1e-6:
            return ax.pos + ax.vel * lookahead
        decay = math.exp(-damping * lookahead)
        return ax.pos + ax.vel * (1.0 - decay) / damping

    def _update_axis(self, ax: _AxisState, meas: float, dt: float) -> float:
        s = self.settings
        damping_factor = math.exp(-s.velocity_damping * dt)
        ax.pos += ax.vel * dt
        ax.vel *= damping_factor

        op00, op01, op10, op11 = ax.p00, ax.p01, ax.p10, ax.p11
        ax.p00 = op00 + dt * (op01 + op10 + dt * op11) + s.process_noise_position * dt
        ax.p01 = op01 + dt * op11
        ax.p10 = op10 + dt * op11
        ax.p11 = op11 + s.process_noise_velocity * dt

        innov = meas - ax.pos
        denom = max(1e-9, ax.p00 + s.measurement_noise)
        k0 = ax.p00 / denom
        k1 = ax.p10 / denom

        ax.pos += k0 * innov
        ax.vel = self._clamp_abs(ax.vel + k1 * innov, s.max_velocity)

        p00, p01, p10, p11 = ax.p00, ax.p01, ax.p10, ax.p11
        ax.p00 = max(1e-9, (1.0 - k0) * p00)
        ax.p01 = (1.0 - k0) * p01
        ax.p10 = p10 - k1 * p00
        ax.p11 = max(1e-9, p11 - k1 * p01)
        return innov

    def predict(self, lookahead_s: float) -> Tuple[float, float]:
        if not self.initialized:
            return 0.0, 0.0
        la = max(0.0, min(1.5, float(lookahead_s)))
        if la <= 0.0 or self.warmup_remaining > 0:
            return self.x_axis.pos, self.y_axis.pos
        return (
            self._predict_axis(self.x_axis, self.settings.velocity_damping, la),
            self._predict_axis(self.y_axis, self.settings.velocity_damping, la),
        )

    def update(self, mx: float, my: float, dt: float, lookahead_s: float = 0.0) -> Tuple[float, float, bool]:
        """返回 (predicted_x, predicted_y, prediction_ready)。"""
        clamped_dt = max(1e-4, min(0.25, float(dt)))
        la = max(0.0, min(1.5, float(lookahead_s)))

        if not self.initialized:
            self.x_axis.pos, self.y_axis.pos = mx, my
            self.x_axis.vel = self.y_axis.vel = 0.0
            self.x_axis.p00 = self.y_axis.p00 = self.settings.measurement_noise
            self.x_axis.p11 = self.y_axis.p11 = self.settings.process_noise_velocity
            self.x_axis.p01 = self.x_axis.p10 = 0.0
            self.y_axis.p01 = self.y_axis.p10 = 0.0
            self.warmup_remaining = self.settings.warmup_frames
            self.initialized = True
            self.last_mx, self.last_my = mx, my
        elif not self.settings.enabled:
            self.x_axis.vel = self._clamp_abs((mx - self.last_mx) / clamped_dt, self.settings.max_velocity)
            self.y_axis.vel = self._clamp_abs((my - self.last_my) / clamped_dt, self.settings.max_velocity)
            self.x_axis.pos, self.y_axis.pos = mx, my
            self.last_mx, self.last_my = mx, my
        else:
            self._update_axis(self.x_axis, mx, clamped_dt)
            self._update_axis(self.y_axis, my, clamped_dt)
            self.last_mx, self.last_my = mx, my

        if self.warmup_remaining > 0:
            self.warmup_remaining -= 1
            return self.x_axis.pos, self.y_axis.pos, False

        px, py = self.predict(la)
        return px, py, True


# ---------------------------------------------------------------------------
# 4. Motion Compensation Ring (mouse/mouse.cpp:343-389)
# ---------------------------------------------------------------------------
class MotionCompensationRing:
    """记录发出鼠标位移（转换成像素）与时间戳，用于扣除观测期间的自运动视差。"""

    def __init__(self, max_samples: int = 512, lifetime_s: float = 2.0) -> None:
        self.samples: Deque[Tuple[float, float, float]] = deque(maxlen=max_samples)
        self.lifetime_s = float(lifetime_s)

    def reset(self) -> None:
        self.samples.clear()

    def _prune(self, now: float) -> None:
        while self.samples and (now - self.samples[0][2]) > self.lifetime_s:
            self.samples.popleft()

    def record(self, dx_counts: int, dy_counts: int, pixel_scale_x: float, pixel_scale_y: float, now: float) -> None:
        if dx_counts == 0 and dy_counts == 0:
            return
        dpx = float(dx_counts) * float(pixel_scale_x)
        dpy = float(dy_counts) * float(pixel_scale_y)
        if not (math.isfinite(dpx) and math.isfinite(dpy)):
            return
        if abs(dpx) < 1e-8 and abs(dpy) < 1e-8:
            return
        self._prune(now)
        self.samples.append((dpx, dpy, float(now)))

    def get_since(self, since_t: float) -> Tuple[float, float]:
        if since_t <= 0.0:
            return 0.0, 0.0
        sx = 0.0
        sy = 0.0
        for dpx, dpy, t in self.samples:
            if t >= since_t:
                sx += dpx
                sy += dpy
        return sx, sy


# ---------------------------------------------------------------------------
# 5. SpeedCurve + Calibration + WindMouse (mouse.cpp & node_graph.cpp)
# ---------------------------------------------------------------------------
def graph_speed_curve(
    point_x: float,
    point_y: float,
    center_x: float,
    center_y: float,
    max_distance: float,
    min_speed: float = 0.35,
    max_speed: float = 1.60,
    snap_radius: float = 4.0,
    near_radius: float = 45.0,
    exponent: float = 2.0,
    snap_boost: float = 1.40,
) -> float:
    dist = math.hypot(point_x - center_x, point_y - center_y)
    if dist < snap_radius:
        return min_speed * snap_boost
    if near_radius > 0.0 and dist < near_radius:
        curve = 1.0 - math.pow(1.0 - dist / near_radius, exponent)
        return min_speed + (max_speed - min_speed) * curve
    return min_speed + (max_speed - min_speed) * max(0.0, min(1.0, dist / max(1.0, max_distance)))


class WindMouseFilter:
    """对应 sunone_aimbot_2 mouse.cpp:137-277 buildWindSteps（可开关）。"""

    def __init__(self, g: float = 9.0, w: float = 3.0, m: float = 10.0, d: float = 12.0, seed: Optional[int] = None) -> None:
        self.g = g
        self.w = w
        self.m = m
        self.d = d
        self._rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.carry_x = 0.0
        self.carry_y = 0.0
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.noise_x = 0.0
        self.noise_y = 0.0
        self.frac_x = 0.0
        self.frac_y = 0.0
        self.pat_x = 0.0
        self.pat_y = 0.0
        self.phase_a = self._rng.uniform(0.0, 2.0 * math.pi)
        self.phase_b = self._rng.uniform(0.0, 2.0 * math.pi)
        self.rate_a = self._rng.uniform(0.04, 0.16)
        self.rate_b = self._rng.uniform(0.04, 0.16)

    def build_steps(self, dx: int, dy: int) -> List[Tuple[int, int]]:
        if dx == 0 and dy == 0:
            return []
        self.carry_x += float(dx)
        self.carry_y += float(dy)
        base_g = max(0.05, min(50.0, float(self.g)))
        base_w = max(0.0, min(80.0, float(self.w)))
        base_m = max(1.0, float(self.m))
        base_d = max(1.0, float(self.d))

        carry_mag = math.hypot(self.carry_x, self.carry_y)
        max_substeps = max(1, min(5, int(carry_mag * 0.24) + 1))
        steps: List[Tuple[int, int]] = []

        for _ in range(max_substeps):
            dist = math.hypot(self.carry_x, self.carry_y)
            vel_mag = math.hypot(self.vel_x, self.vel_y)
            if dist < 0.20 and vel_mag < 0.12:
                break

            norm_dist = max(0.0, min(1.0, dist / base_d))
            pull_gain = base_g * (0.25 + 0.75 * norm_dist)
            noise_amp = base_w * (0.15 + 0.85 * norm_dist)
            pull_x = (self.carry_x / dist * pull_gain) if dist > 1e-8 else 0.0
            pull_y = (self.carry_y / dist * pull_gain) if dist > 1e-8 else 0.0

            self.rate_a = max(0.025, min(0.280, self.rate_a + self._rng.uniform(-1.0, 1.0) * 0.004))
            self.rate_b = max(0.025, min(0.280, self.rate_b + self._rng.uniform(-1.0, 1.0) * 0.004))
            step_tempo = 0.20 + 0.95 * norm_dist
            self.phase_a = (self.phase_a + self.rate_a * step_tempo) % (2.0 * math.pi)
            self.phase_b = (self.phase_b + self.rate_b * step_tempo) % (2.0 * math.pi)

            osc_ax = math.sin(self.phase_a)
            osc_bx = math.sin(self.phase_b + 1.61803398875)
            osc_ay = math.cos(self.phase_a * 0.79 + 0.35)
            osc_by = math.cos(self.phase_b * 1.17 - 0.48)

            pat_amp = base_w * (0.05 + 0.55 * norm_dist)
            pat_tx = (osc_ax + 0.58 * osc_bx) * pat_amp
            pat_ty = (osc_ay + 0.58 * osc_by) * pat_amp
            pat_blend = 0.12 + 0.20 * norm_dist
            self.pat_x = self.pat_x * (1.0 - pat_blend) + pat_tx * pat_blend
            self.pat_y = self.pat_y * (1.0 - pat_blend) + pat_ty * pat_blend

            self.noise_x = self.noise_x * 0.72 + self._rng.uniform(-1.0, 1.0) * noise_amp * 0.28
            self.noise_y = self.noise_y * 0.72 + self._rng.uniform(-1.0, 1.0) * noise_amp * 0.28

            wf_x = self.noise_x + self.pat_x * 0.42
            wf_y = self.noise_y + self.pat_y * 0.42
            drag = 0.82 + (1.0 - norm_dist) * 0.10
            self.vel_x = self.vel_x * drag + pull_x + wf_x
            self.vel_y = self.vel_y * drag + pull_y + wf_y

            v_cap = max(0.65, base_m * (0.30 + 0.70 * norm_dist))
            vmag = math.hypot(self.vel_x, self.vel_y)
            if vmag > v_cap:
                clip = v_cap * self._rng.uniform(0.55, 1.0)
                self.vel_x = (self.vel_x / vmag) * clip
                self.vel_y = (self.vel_y / vmag) * clip

            self.frac_x += self.vel_x
            self.frac_y += self.vel_y
            sx = int(max(-32767, min(32767, round(self.frac_x))))
            sy = int(max(-32767, min(32767, round(self.frac_y))))
            if sx == 0 and sy == 0:
                continue
            self.frac_x -= sx
            self.frac_y -= sy
            self.carry_x -= sx
            self.carry_y -= sy
            steps.append((sx, sy))

        carry_cap = 120.0
        fmag = math.hypot(self.carry_x, self.carry_y)
        if fmag > carry_cap:
            s = carry_cap / fmag
            self.carry_x *= s
            self.carry_y *= s
        return steps


# ---------------------------------------------------------------------------
# 6. PipelineSunone2 — 完整封装（帧接入 + 自运动补偿 + 卡尔曼 + 曲线 + 发鼠记录）
# ---------------------------------------------------------------------------
class PipelineSunone2:
    """整合 SunOner/sunone_aimbot_2 主流程的完整独立可测复刻版。"""

    def __init__(
        self,
        screen_w: int = 640,
        screen_h: int = 640,
        tracker_settings: Optional[TargetSelectionSettings] = None,
        kalman_settings: Optional[AimKalmanSettings] = None,
        # 标定/像素换算参数（对应 MouseProfile + PixelsToCounts）
        fov_x: float = 90.0,
        fov_y: float = 90.0,
        base_fov: float = 90.0,
        fov_scaled: bool = False,
        sens: float = 1.0,
        yaw: float = 0.022,
        pitch: float = 0.022,
        # SpeedCurve 参数
        min_speed: float = 0.35,
        max_speed: float = 1.60,
        snap_radius: float = 4.0,
        near_radius: float = 45.0,
        exponent: float = 2.0,
        snap_boost: float = 1.40,
        deadzone_px: float = 1.0,
        # 延迟与开关
        camera_compensation: bool = True,
        compensate_detection_delay: bool = True,
        extra_prediction_ms: float = 0.0,
        kalman_reset_timeout_s: float = 0.5,
        wind_mouse_enabled: bool = False,
        # 可选简洁 pixel->count 覆写 (1/K)
        direct_pixels_per_count: Optional[float] = None,
    ) -> None:
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.center_x = self.screen_w * 0.5
        self.center_y = self.screen_h * 0.5

        self.tracker = MultiTargetTrackerSunone2(tracker_settings)
        self.kalman = AimKalman2DSunone2(kalman_settings)
        self.motion_comp = MotionCompensationRing()
        self.wind = WindMouseFilter()

        self.fov_x = float(fov_x)
        self.fov_y = float(fov_y)
        self.base_fov = float(base_fov)
        self.fov_scaled = bool(fov_scaled)
        self.sens = float(sens)
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.direct_pixels_per_count = direct_pixels_per_count

        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.snap_radius = float(snap_radius)
        self.near_radius = float(near_radius)
        self.exponent = float(exponent)
        self.snap_boost = float(snap_boost)
        self.deadzone_px = float(deadzone_px)

        self.camera_compensation = bool(camera_compensation)
        self.compensate_detection_delay = bool(compensate_detection_delay)
        self.extra_prediction_ms = float(extra_prediction_ms)
        self.kalman_reset_timeout_s = float(kalman_reset_timeout_s)
        self.wind_mouse_enabled = bool(wind_mouse_enabled)

        self._last_kalman_obs_t: Optional[float] = None
        self._last_track_id: int = -1
        self._frac_x: float = 0.0
        self._frac_y: float = 0.0

    def pixel_scale(self) -> Tuple[float, float]:
        if self.direct_pixels_per_count is not None and self.direct_pixels_per_count > 0:
            v = float(self.direct_pixels_per_count)
            return v, v
        scale = (self.fov_x / self.base_fov) if (self.fov_scaled and self.base_fov > 1.0) else 1.0
        px_per_cnt_x = self.sens * self.yaw * scale * self.screen_w / max(1.0, self.fov_x)
        px_per_cnt_y = self.sens * self.pitch * scale * self.screen_h / max(1.0, self.fov_y)
        return max(1e-6, px_per_cnt_x), max(1e-6, px_per_cnt_y)

    def reset(self) -> None:
        self.tracker.reset()
        self.kalman.reset()
        self.motion_comp.reset()
        self.wind.reset()
        self._last_kalman_obs_t = None
        self._last_track_id = -1
        self._frac_x = 0.0
        self._frac_y = 0.0

    def process_frame(
        self,
        dets: Sequence[Dict[str, Any]],
        observation_time: float,
        now: float,
        aiming: bool = True,
        keep_current_lock: bool = True,
        disable_headshot: bool = False,
    ) -> List[Tuple[int, int]]:
        if not aiming:
            self.kalman.reset()
            self.wind.reset()
            self._last_kalman_obs_t = None
            self._frac_x = self._frac_y = 0.0
            self.tracker.update(dets, self.screen_w, self.screen_h, observation_time, disable_headshot, False)
            return []

        locked = self.tracker.update(
            dets, self.screen_w, self.screen_h, observation_time, disable_headshot, keep_current_lock
        )
        if locked is None:
            self.kalman.reset()
            self.wind.reset()
            self._last_kalman_obs_t = None
            self._last_track_id = -1
            self._frac_x = self._frac_y = 0.0
            return []

        if locked.track_id != self._last_track_id:
            self.kalman.reset()
            self.wind.reset()
            self._last_kalman_obs_t = None
            self._last_track_id = locked.track_id
            self._frac_x = self._frac_y = 0.0

        px, py = locked.pivot_x, locked.pivot_y

        # 1. 自运动补偿：扣除抓帧以来已发出去的鼠标位移
        if self.camera_compensation:
            cx_comp, cy_comp = self.motion_comp.get_since(observation_time)
            px -= cx_comp
            py -= cy_comp

        # 2. 卡尔曼滤波与实测延迟前馈
        if self.kalman.settings.enabled:
            gap = 0.0 if self._last_kalman_obs_t is None else (observation_time - self._last_kalman_obs_t)
            if gap < 0.0 or gap > self.kalman_reset_timeout_s:
                self.kalman.reset()
            dt = max(1.0 / 500.0, min(0.25, gap)) if gap > 0.0 else (1.0 / 90.0)
            self._last_kalman_obs_t = observation_time

            delay = max(0.0, min(0.35, now - observation_time)) if self.compensate_detection_delay else 0.0
            lookahead = max(0.0, min(1.5, delay + self.extra_prediction_ms * 0.001))
            px, py, _ = self.kalman.update(px, py, dt=dt, lookahead_s=lookahead)

        # 3. 死区判断
        err_x = px - self.center_x
        err_y = py - self.center_y
        if math.hypot(err_x, err_y) <= max(0.0, self.deadzone_px):
            return []

        # 4. 三段速度曲线 + PixelsToCounts
        speed = graph_speed_curve(
            px, py, self.center_x, self.center_y,
            max_distance=math.hypot(self.center_x, self.center_y),
            min_speed=self.min_speed, max_speed=self.max_speed,
            snap_radius=self.snap_radius, near_radius=self.near_radius,
            exponent=self.exponent, snap_boost=self.snap_boost,
        )
        psx, psy = self.pixel_scale()
        cnt_x = (err_x / psx) * speed
        cnt_y = (err_y / psy) * speed

        if self.wind_mouse_enabled:
            ix = int(max(-32767, min(32767, round(cnt_x))))
            iy = int(max(-32767, min(32767, round(cnt_y))))
            steps = self.wind.build_steps(ix, iy)
        else:
            self._frac_x += cnt_x
            self._frac_y += cnt_y
            ix = int(round(self._frac_x))
            iy = int(round(self._frac_y))
            self._frac_x -= ix
            self._frac_y -= iy
            steps = [(ix, iy)] if (ix != 0 or iy != 0) else []

        for sx, sy in steps:
            self.motion_comp.record(sx, sy, psx, psy, now)
        return steps
