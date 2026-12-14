# -*- coding: utf-8 -*-
"""
algo_32cd99.py — 忠实复刻 32CD99/32CD99-yolo_mouse_DeltaForce 追踪与鼠标控制算法
==================================================================================
源码对照：
  - src/tracking.h & src/tracking.cpp:
      * aimOf: cy_aim = cy - h * aim_up_ratio
      * size_similar: 面积比 + 长宽比双重门控 (tol=1e-3)
      * 全 pair 按距离平方排序贪心匹配
      * 滑窗连续性确认 is_stable_need (deque maxlen=max_miss, realCount >= stable_ratio)
      * 残影期位置不变、residual=True 且输出坐标清零 (强制上层停发鼠标)
      * 锁定轨迹死亡时彻底清空轨迹池 (不让别的轨迹接盘)
  - src/mouse_controller.h & src/mouse_controller.cpp & src/backend_worker.cpp:
      * planNewTarget: m_planRem = alpha * m_planRem + (1 - alpha) * err  (默认 alpha=0.7)
      * planTick:
          - arrive = max(0.5, attachDeadzonePx)
          - Smoothstep(20, 50, max(|remX|, |remY|)) 动态计算 maxStepEff in [nearStep, farStep]
          - N = clamp(ceil(dist / maxStepEff), 1, 2)
          - sx = (rem / N) + frac; ix = round(sx); 0 时若超死区强制 +-1
          - 实际发出 ix 后扣减: rem -= ix; frac = sx - ix
          - 单步硬件上限 <= 127
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


@dataclass
class TargetTrack32:
    has: bool = False
    residual: bool = False
    uid: int = 0
    miss: int = 0
    s_rank: int = -1
    cx: float = 0.0
    cy: float = 0.0
    w: float = 0.0
    h: float = 0.0


@dataclass
class _EyeTrack:
    uid: int
    cx: float
    cy: float
    w: float
    h: float
    miss: int = 0
    matched: bool = False
    hist: Deque[int] = field(default_factory=deque)
    real_count: int = 0
    stable: bool = False


def _dist2(x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x1 - x2
    dy = y1 - y2
    return dx * dx + dy * dy


def size_similar(w: float, h: float, ref_w: float, ref_h: float, size_ratio: float) -> bool:
    """面积比 + 长宽比双重门控（对应 tracking.cpp:17-37）。"""
    eps = 1e-6
    if not (w > eps and h > eps and ref_w > eps and ref_h > eps):
        return True
    s = max(1.0, float(size_ratio))
    tol = 1e-3
    lo = (1.0 / s) - tol
    hi = s + tol

    area = w * h
    ref_a = ref_w * ref_h
    if not (area > eps and ref_a > eps):
        return True
    r_a = area / ref_a
    if r_a < lo or r_a > hi:
        return False
    r_ar = (w / h) / (ref_w / ref_h)
    if r_ar < lo or r_ar > hi:
        return False
    return True


def _push_hist(tr: _EyeTrack, win: int, real: int) -> None:
    if win <= 0:
        return
    if len(tr.hist) >= win:
        tr.real_count -= tr.hist.popleft()
    tr.hist.append(real)
    tr.real_count += real


def _is_stable_need(tr: _EyeTrack, win: int, need_frames: int) -> bool:
    if win <= 0:
        return False
    need = max(1, min(win, int(need_frames)))
    seen = len(tr.hist)
    return seen >= need and tr.real_count >= need


def _smoothstep(a: float, b: float, x: float) -> float:
    if b <= a:
        return 1.0 if x >= b else 0.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def _round_half_away_from_zero(v: float) -> int:
    """贴合 C++ std::lround 行为：半整数向远离 0 取整。"""
    if v >= 0.0:
        return int(math.floor(v + 0.5))
    return -int(math.floor(-v + 0.5))


class Tracker32CD99:
    """对应 32CD99 src/tracking.cpp UpdateTracking()。"""

    def __init__(
        self,
        max_miss: int = 10,
        max_reassoc_px: float = 60.0,
        aim_up_ratio: float = 0.15,
        residual_size_ratio: float = 1.6,
        stable_ratio: int = 5,
        allowed_classes: Optional[Sequence[int]] = None,
    ) -> None:
        self.max_miss = max(1, int(max_miss))
        self.max_reassoc_px = float(max_reassoc_px)
        self.aim_up_ratio = float(aim_up_ratio)
        self.residual_size_ratio = max(1.0, float(residual_size_ratio))
        self.stable_ratio = int(stable_ratio)
        self.allowed_classes = tuple(allowed_classes) if allowed_classes is not None else None

        self.tracks: List[_EyeTrack] = []
        self.next_uid: int = 1
        self.locked_uid: int = 0

    def reset(self) -> None:
        self.tracks.clear()
        self.next_uid = 1
        self.locked_uid = 0

    def _find_track_idx(self, uid: int) -> int:
        if uid == 0:
            return -1
        for i, tr in enumerate(self.tracks):
            if tr.uid == uid:
                return i
        return -1

    def update(
        self,
        dets: Sequence[Dict[str, Any]],
        screen_w: float,
        screen_h: float,
        enabled: bool = True,
    ) -> TargetTrack32:
        if not enabled:
            self.reset()
            return TargetTrack32()

        screen_cx = float(screen_w) * 0.5
        screen_cy = float(screen_h) * 0.5
        max_r2 = self.max_reassoc_px * self.max_reassoc_px
        max_miss = max(1, self.max_miss)
        size_ratio = max(1.0, self.residual_size_ratio)
        stable_need = max(1, min(max_miss, self.stable_ratio))

        df: List[Tuple[float, float, float, float]] = []
        for d in dets:
            if self.allowed_classes is not None:
                cls_id = int(d.get("cls", d.get("class_id", 0)))
                if cls_id not in self.allowed_classes:
                    continue
            bw = float(d["w"])
            bh = float(d["h"])
            if bw <= 0.0 or bh <= 0.0:
                continue
            ax = float(d["x"])
            ay = float(d["y"]) - bh * self.aim_up_ratio
            if not (math.isfinite(ax) and math.isfinite(ay)):
                continue
            df.append((ax, ay, bw, bh))

        n_d = len(df)
        n_t = len(self.tracks)
        track_to_det = [-1] * n_t
        det_to_track = [-1] * n_d

        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            for di, (ax, ay, bw, bh) in enumerate(df):
                d2 = _dist2(ax, ay, tr.cx, tr.cy)
                if d2 > max_r2:
                    continue
                if not size_similar(bw, bh, tr.w, tr.h, size_ratio):
                    continue
                pairs.append((d2, ti, di))

        pairs.sort(key=lambda item: item[0])
        for _, ti, di in pairs:
            if track_to_det[ti] != -1 or det_to_track[di] != -1:
                continue
            track_to_det[ti] = di
            det_to_track[di] = ti

        for ti, tr in enumerate(self.tracks):
            di = track_to_det[ti]
            if di >= 0:
                ax, ay, bw, bh = df[di]
                tr.cx, tr.cy, tr.w, tr.h = ax, ay, bw, bh
                tr.miss = 0
                tr.matched = True
                _push_hist(tr, max_miss, 1)
            else:
                tr.miss += 1
                tr.matched = False
                _push_hist(tr, max_miss, 0)
            tr.stable = _is_stable_need(tr, max_miss, stable_need)

        for di, (ax, ay, bw, bh) in enumerate(df):
            if det_to_track[di] != -1:
                continue
            nt = _EyeTrack(uid=self.next_uid, cx=ax, cy=ay, w=bw, h=bh, miss=0, matched=True)
            self.next_uid += 1
            _push_hist(nt, max_miss, 1)
            nt.stable = _is_stable_need(nt, max_miss, stable_need)
            self.tracks.append(nt)

        lock_lost = False
        if self.locked_uid != 0:
            li = self._find_track_idx(self.locked_uid)
            if li < 0 or self.tracks[li].miss >= max_miss:
                lock_lost = True

        self.tracks = [tr for tr in self.tracks if tr.miss < max_miss]

        if lock_lost:
            # 干干净净：不让别的轨迹“接盘”，直接全清
            self.reset()
            return TargetTrack32()

        cands: List[Tuple[int, float]] = []
        for idx, tr in enumerate(self.tracks):
            if not tr.stable:
                continue
            cands.append((idx, _dist2(tr.cx, tr.cy, screen_cx, screen_cy)))
        cands.sort(key=lambda item: item[1])

        if self.locked_uid == 0:
            for idx, _ in cands:
                if self.tracks[idx].matched:
                    self.locked_uid = self.tracks[idx].uid
                    break

        lock_out = TargetTrack32()
        if self.locked_uid != 0:
            li = self._find_track_idx(self.locked_uid)
            if li >= 0:
                lk = self.tracks[li]
                lock_out.has = True
                lock_out.uid = lk.uid
                lock_out.miss = lk.miss
                for r, (cidx, _) in enumerate(cands):
                    if cidx == li:
                        lock_out.s_rank = r
                        break
                lock_out.residual = not lk.matched
                if lk.matched:
                    lock_out.cx = lk.cx
                    lock_out.cy = lk.cy
                    lock_out.w = lk.w
                    lock_out.h = lk.h
                else:
                    lock_out.cx = 0.0
                    lock_out.cy = 0.0
                    lock_out.w = 0.0
                    lock_out.h = 0.0
            else:
                self.locked_uid = 0

        return lock_out


class MouseController32CD99:
    """对应 32CD99 src/mouse_controller.cpp (planNewTarget + planTick)。"""

    def __init__(
        self,
        attach_deadzone_px: int = 1,
        attach_max_step_px: int = 30,
        alpha: float = 0.70,
        far_step_override: int = 127,
        max_substeps_n: int = 2,
    ) -> None:
        self.attach_deadzone_px = max(0, int(attach_deadzone_px))
        # 原版限幅 <= 127，防止 int8 拆包瞬跳
        self.attach_max_step_px = max(1, min(127, int(attach_max_step_px)))
        self.alpha = max(0.0, min(1.0, float(alpha)))
        # 注：原版 mouse_controller.cpp:198 为 std::clamp(attachMaxStepPx, 127, 127) 即远距离放开到 127
        self.far_step_override = max(1, min(127, int(far_step_override)))
        self.max_substeps_n = max(1, int(max_substeps_n))

        self.plan_rem_dx: float = 0.0
        self.plan_rem_dy: float = 0.0
        self.plan_frac_dx: float = 0.0
        self.plan_frac_dy: float = 0.0
        self.last_dx: int = 0
        self.last_dy: int = 0

    def plan_reset(self) -> None:
        self.plan_rem_dx = 0.0
        self.plan_rem_dy = 0.0
        self.plan_frac_dx = 0.0
        self.plan_frac_dy = 0.0

    def plan_new_target(self, target_x: float, target_y: float, center_x: float, center_y: float,
                        alpha: Optional[float] = None) -> None:
        ex = float(target_x) - float(center_x)
        ey = float(target_y) - float(center_y)
        a = self.alpha if alpha is None else max(0.0, min(1.0, float(alpha)))
        self.plan_rem_dx = a * self.plan_rem_dx + (1.0 - a) * ex
        self.plan_rem_dy = a * self.plan_rem_dy + (1.0 - a) * ey

    def plan_tick(self) -> Tuple[int, int]:
        arrive = max(0.5, float(self.attach_deadzone_px))
        if abs(self.plan_rem_dx) <= arrive and abs(self.plan_rem_dy) <= arrive:
            self.plan_reset()
            return 0, 0

        near_step = max(20, _round_half_away_from_zero(0.5 * float(self.attach_max_step_px)))
        far_step = self.far_step_override

        dist = max(abs(self.plan_rem_dx), abs(self.plan_rem_dy))
        t = _smoothstep(20.0, 50.0, dist)
        max_step_eff = _round_half_away_from_zero(near_step + t * (far_step - near_step))
        max_step_eff = max(1, min(127, max_step_eff))

        n = int(math.ceil(dist / float(max_step_eff)))
        n = max(1, min(self.max_substeps_n, n))

        sx = (self.plan_rem_dx / float(n)) + self.plan_frac_dx
        sy = (self.plan_rem_dy / float(n)) + self.plan_frac_dy

        ix = _round_half_away_from_zero(sx)
        iy = _round_half_away_from_zero(sy)

        if ix == 0 and abs(self.plan_rem_dx) > arrive:
            ix = 1 if self.plan_rem_dx > 0.0 else -1
        if iy == 0 and abs(self.plan_rem_dy) > arrive:
            iy = 1 if self.plan_rem_dy > 0.0 else -1

        ix = max(-max_step_eff, min(max_step_eff, ix))
        iy = max(-max_step_eff, min(max_step_eff, iy))

        self.last_dx = ix
        self.last_dy = iy

        # 用“实际发送步长”更新剩余（32CD99 稳定不绕圈核心）
        self.plan_rem_dx -= float(ix)
        self.plan_rem_dy -= float(iy)
        self.plan_frac_dx = sx - float(ix)
        self.plan_frac_dy = sy - float(iy)
        return ix, iy


class Pipeline32CD99:
    """整合 Tracker32CD99 + MouseController32CD99，提供统一的帧输入 / 控制 tick 步进接口。"""

    def __init__(
        self,
        screen_w: int = 640,
        screen_h: int = 640,
        tracker_kwargs: Optional[Dict[str, Any]] = None,
        mouse_kwargs: Optional[Dict[str, Any]] = None,
        move_tick_s: float = 0.005,  # 原版 MOVE_TICK_MS = 5.0ms (200Hz)
    ) -> None:
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.tracker = Tracker32CD99(**(tracker_kwargs or {}))
        self.mouse = MouseController32CD99(**(mouse_kwargs or {}))
        self.move_tick_s = float(move_tick_s)
        self.last_lock = TargetTrack32()
        self._last_tick_t: Optional[float] = None

    def reset(self) -> None:
        self.tracker.reset()
        self.mouse.plan_reset()
        self.last_lock = TargetTrack32()
        self._last_tick_t = None

    def on_detections(self, dets: Sequence[Dict[str, Any]], aiming: bool = True) -> TargetTrack32:
        if not aiming:
            self.reset()
            return TargetTrack32()
        self.last_lock = self.tracker.update(dets, self.screen_w, self.screen_h, enabled=True)
        if self.last_lock.has and not self.last_lock.residual:
            self.mouse.plan_new_target(
                self.last_lock.cx, self.last_lock.cy,
                self.screen_w * 0.5, self.screen_h * 0.5,
            )
        else:
            # 残影期或丢锁：绝对不定位、不移动
            self.mouse.plan_reset()
        return self.last_lock

    def on_control_tick(self, now: float, aiming: bool = True) -> Tuple[int, int]:
        if not aiming or not self.last_lock.has or self.last_lock.residual:
            self.mouse.plan_reset()
            self._last_tick_t = now
            return 0, 0
        if self._last_tick_t is not None and (now - self._last_tick_t) < self.move_tick_s - 1e-6:
            return 0, 0
        self._last_tick_t = now
        return self.mouse.plan_tick()
