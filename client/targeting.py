from __future__ import annotations
import os, sys, time, struct, math, socket, threading, gc, json, configparser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from abc import ABC, abstractmethod
from common import log, LOG_DEBUG, LOG_INFO, LOG_WARN, get_platform
from common import REF_DT, DT_MIN, DT_MAX, DT_SCALE_MIN, DT_SCALE_MAX, KP_NEAR, KP_FAR, KP_RAMP_LO, KP_RAMP_SPAN, KP_PURE, KP_PURE_CAP, PREDICT_LEAD_S, PREDICT_LEAD_MAX, FF_BLEND
# 9. 瞄准计算（纯逻辑：AimState）
# ==============================================================================
def angle_gain(distance: float) -> float:
    """连续基础增益：15px 以下 0.26，25px 以上 0.35，中间线性插值。

    旧版 `0.35 if distance > 20 else 0.26` 在 20px 圈上有 0.09 的阶跃，
    1px 的误差抖动会让输出在 6 和 9 之间跳，正好是"20px 半径圈上振荡"的根因。
    """
    t = (float(distance) - KP_RAMP_LO) / KP_RAMP_SPAN
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return KP_NEAR + (KP_FAR - KP_NEAR) * t


def fov_gain(dx: float, dy: float, cfg: Any) -> float:
    """按 mouse_fov_width/height 计算"视场因子"，取值 0.0 ~ 1.0。

    背景：v6.19 及以前 fov_w/fov_h 只被读进内存、全代码零引用，等于视场角限制
    根本不存在 —— 640x640 画面里任何位置的目标都会被全力吸附，再被 max_move
    截成"硬拽 40px/帧"，这就是"拉枪甩飞"的真凶。

    最佳实践不是硬砍（砍到 35px 会完全锁不到人），而是连续衰减：
      - 视场椭圆内（归一化半径 r<=1）：因子恒为 1，保持原始手感
      - 视场外：按 1/r 衰减，再乘一个线性窗，在 r = outer_mult 处平滑归零
      - 超过 outer_mult 倍视场：彻底不管（不吸、不拽）
    全程单调、无阶跃，所以不会出现"目标跨过某条线突然被猛拽"的跳变。
    """
    fw = max(1.0, float(getattr(cfg, 'fov_w', 40.0) or 40.0))
    fh = max(1.0, float(getattr(cfg, 'fov_h', 40.0) or 40.0))
    outer = float(getattr(cfg, 'fov_outer_mult', 4.0) or 4.0)
    if outer <= 1.0:
        outer = 1.0 + 1e-6

    u = (float(dx) / fw) ** 2 + (float(dy) / fh) ** 2
    if u <= 1.0:
        return 1.0
    r = math.sqrt(u)
    if r >= outer:
        return 0.0
    decay = 1.0 / r
    window = (outer - r) / max(0.5, outer - 1.0)
    if window > 1.0:
        window = 1.0
    return decay * window



class AimState:
    """有状态瞄准控制器。所有历史量都在实例里，切目标/暂停时显式 reset()。

    输出口径（与旧版 config 完全兼容）：
        kp = angle_gain(d) / sensitivity * (ads_speed_multiplier if ads) * (finetune_multiplier if fine)
        kv = KV_BASE / sensitivity * 同上
    dt 归一化：以 1/165s 为基准，P 项乘 dt_scale，速度项天然按 px/s 计权，
    因此 60Hz 与 165Hz 的手感一致（旧版是每帧常数，差 2.75 倍）。
    """

    __slots__ = ('_prev_dx', '_prev_dy', '_has_prev', '_last_ts', '_ix', '_iy')

    def __init__(self) -> None:
        self._prev_dx = 0.0
        self._prev_dy = 0.0
        self._has_prev = False
        self._last_ts: Optional[float] = None
        self._ix = 0.0
        self._iy = 0.0

    def reset(self) -> None:
        self._prev_dx = 0.0
        self._prev_dy = 0.0
        self._has_prev = False
        self._last_ts = None
        self._ix = 0.0
        self._iy = 0.0

    # -- 只读属性，方便单测断言 --
    @property
    def prev(self) -> Tuple[float, float]:
        return (self._prev_dx, self._prev_dy)

    def compute(self, tx: float, ty: float, th: float, cx: float, cy: float,
                cfg: Any, ads_active: bool = False, finetune_active: bool = False,
                target_vel: Optional[Tuple[float, float]] = None,
                now: Optional[float] = None) -> Tuple[int, int]:
        fx, fy = self.compute_float(tx, ty, th, cx, cy, cfg, ads_active,
                                    finetune_active, target_vel, now)
        lim = abs(int(getattr(cfg, 'max_move', 40)))
        mx = max(-lim, min(lim, int(round(fx))))
        my = max(-lim, min(lim, int(round(fy))))
        return mx, my

    def compute_float(self, tx: float, ty: float, th: float, cx: float, cy: float,
                      cfg: Any, ads_active: bool = False, finetune_active: bool = False,
                      target_vel: Optional[Tuple[float, float]] = None,
                      now: Optional[float] = None) -> Tuple[float, float]:
        """纯 P 控制器（v6.21 推倒重写版）。

        为什么把上一版的 PD + dt 归一化整套删掉：
        上一版 out = kp*dt_scale*dx + kv*(diff/dt)*dt。
          - 检测框中心每帧会抖 ±1~3px，diff/dt 就把这点抖动放大成每秒上百像素的"假速度"，
            于是每帧多出一记无关的推动 —— 主观感受就是"粘住又被拽一下"。
          - dt_scale 在 120fps 下把 kp 放大 1.375 倍，Kp 实际接近 0.45，
            加上速度项后单帧位移超过误差量 → 数学上就必然过冲。
        现在只保留一件事：每帧走剩余误差的固定比例 KP_PURE(<1)，永不超调，
        误差越小步子越小，天然收敛到死区里停住。
        旧速度外推与漏电积分已彻底剔除，
        不再参与增益，所以不会重新引入振荡。
        """
        now_ts = time.perf_counter() if now is None else float(now)
        dx = float(tx) - float(cx)
        dy = float(ty) - float(cy) - float(getattr(cfg, 'body_y_offset', 0.0)) * float(th or 0.0)
        distance = math.hypot(dx, dy)

        # 状态只用于诊断（单测里断言 prev 归位），不再参与输出计算
        self._prev_dx, self._prev_dy = dx, dy
        self._has_prev = True
        self._last_ts = now_ts

        deadzone = max(1.0, float(getattr(cfg, 'deadzone', 3.0)))
        if distance <= deadzone:
            return 0.0, 0.0

        # 软死区过渡 (Soft-start ramp)：可配置，默认收窄到 2.0px，保留防抖的同时消除近心拖尾
        ramp = max(0.0, float(getattr(cfg, 'soft_ramp_px', 2.0)))
        if ramp > 0.0 and distance < deadzone + ramp:
            dz_factor = (distance - deadzone) / ramp
        else:
            dz_factor = 1.0

        gate = fov_gain(dx, dy, cfg) * dz_factor
        if gate <= 0.0:
            return 0.0, 0.0

        sens = max(0.1, float(getattr(cfg, 'sensitivity', 1.0)))
        mult = 1.0
        if ads_active:
            mult *= float(getattr(cfg, 'ads_speed_multiplier', 1.0))
        if finetune_active:
            mult *= float(getattr(cfg, 'finetune_multiplier', 1.0))

        # 原始基线：纯 P 跟踪控制（彻底剔除导致自激画圆的旧速度预测与漏电积分）
        kp = KP_PURE / sens * mult * gate
        if kp > KP_PURE_CAP:
            kp = KP_PURE_CAP
        elif kp < 0.02:
            kp = 0.02

        out_x = dx * kp
        out_y = dy * kp

        # 单帧硬上限：远距离目标最多走 max_move，不做"一帧甩飞"
        cap = float(abs(int(getattr(cfg, 'max_move', 40))))
        if cap > 0.0:
            if out_x > cap:
                out_x = cap
            elif out_x < -cap:
                out_x = -cap
            if out_y > cap:
                out_y = cap
            elif out_y < -cap:
                out_y = -cap
        return out_x, out_y


def calc_move(tx: float, ty: float, th: float, cx: float, cy: float, cfg: Any,
              ads_active: bool = False, finetune_active: bool = False,
              target_vel: Optional[Tuple[float, float]] = None,
              now: Optional[float] = None) -> Tuple[int, int]:
    """无状态便捷入口（每次调用都是新状态，仅用于调试/自检，主循环请用 AimState）。"""
    return AimState().compute(tx, ty, th, cx, cy, cfg, ads_active, finetune_active,
                              target_vel, now)


# ==============================================================================

# 10. 目标锁定状态机（纯逻辑）
# ==============================================================================
LOCK_IDLE = 'IDLE'
LOCK_TRACKING = 'TRACKING'
LOCK_COASTING = 'COASTING'


def _sq_dist(ax: float, ay: float, bx: float, by: float) -> float:
    dx = ax - bx
    dy = ay - by
    return dx * dx + dy * dy


def _nearest(dets: Sequence[Dict[str, Any]], cx: float, cy: float) -> Optional[Dict[str, Any]]:
    """最近目标：用平方距离比较，省掉每个目标一次开方。"""
    best = None
    best_d2 = float('inf')
    for d in dets:
        d2 = _sq_dist(d['x'], d['y'], cx, cy)
        if d2 < best_d2:
            best_d2 = d2
            best = d
    return best


class TargetLock:
    """显式锁定状态机。

    旧版的问题：_lock_lost_frames 只在 dets 为空时累加；目标消失但场上还有别的目标
    且 180px 关联失败时，代码直接走到"改锁最近目标"，于是所谓"死锁"根本不存在，
    一有目标路过就会甩枪。

    现在：关联失败同样计入丢失；连续丢失 <= max_lost 期间保持原锁定（按速度外推），
    超过阈值才允许换人，并通过 switched 通知上层 reset AimState。
    """

    def __init__(self, max_lost: int = 15, assoc_radius: float = 180.0,
                 velocity_alpha: float = 0.6):
        self.max_lost = max(1, int(max_lost))
        self.assoc_radius = float(assoc_radius)
        self.velocity_alpha = float(velocity_alpha)
        self.locked: Optional[Dict[str, Any]] = None
        self.lost_frames = 0
        self.vx = 0.0
        self.vy = 0.0
        self.has_velocity = False
        self.state = LOCK_IDLE
        self.switched = False
        self.assoc_fails = 0

    def set_params(self, max_lost: Optional[int] = None,
                   assoc_radius: Optional[float] = None) -> None:
        if max_lost is not None:
            self.max_lost = max(1, int(max_lost))
        if assoc_radius is not None:
            self.assoc_radius = max(1.0, float(assoc_radius))

    def reset(self) -> None:
        self.locked = None
        self.lost_frames = 0
        self.vx = 0.0
        self.vy = 0.0
        self.has_velocity = False
        self.state = LOCK_IDLE
        self.switched = False
        self.assoc_fails = 0

    # ---- 内部 ----
    def _acquire(self, det: Dict[str, Any]) -> Dict[str, Any]:
        self.locked = dict(det)
        self.lost_frames = 0
        self.vx = 0.0
        self.vy = 0.0
        self.has_velocity = False
        self.state = LOCK_TRACKING
        return self.locked

    def _predicted_center(self) -> Tuple[float, float]:
        lk = self.locked
        if lk is None:
            return 0.0, 0.0
        ahead = min(self.lost_frames, 5)      # 外推不超过 5 帧，避免飘飞
        return float(lk['x']) + self.vx * ahead, float(lk['y']) + self.vy * ahead

    def _predicted_box(self) -> Optional[Dict[str, Any]]:
        if self.locked is None:
            return None
        box = dict(self.locked)
        box['x'], box['y'] = self._predicted_center()
        return box

    def _update_velocity(self, det: Dict[str, Any]) -> None:
        if self.locked is None:
            return
        vx = float(det['x']) - float(self.locked['x'])
        vy = float(det['y']) - float(self.locked['y'])
        a = self.velocity_alpha
        self.vx = a * vx + (1.0 - a) * self.vx
        self.vy = a * vy + (1.0 - a) * self.vy
        self.has_velocity = abs(self.vx) > 1e-6 or abs(self.vy) > 1e-6

    def _on_loss(self, dets: Sequence[Dict[str, Any]], cx: float, cy: float,
                 lock_enabled: bool) -> Optional[Dict[str, Any]]:
        self.lost_frames += 1
        self.assoc_fails += 1
        if self.lost_frames > self.max_lost:
            # 超过阈值 → 允许换人（或彻底放弃）
            self.lost_frames = 0
            self.vx = 0.0
            self.vy = 0.0
            self.has_velocity = False
            if not dets:
                self.locked = None
                self.state = LOCK_IDLE
                self.switched = True
                return None
            new = _nearest(dets, cx, cy)
            self.locked = dict(new)
            self.state = LOCK_TRACKING
            self.switched = True
            return self.locked
        # 阈值内：保持原锁定（按速度外推），绝不临时改锁
        self.state = LOCK_COASTING
        if not lock_enabled:
            return _nearest(dets, cx, cy) if dets else None
        return self._predicted_box()

    # ---- 对外 ----
    def update(self, dets: Sequence[Dict[str, Any]], cx: float, cy: float,
               is_aiming: bool, lock_enabled: bool = True) -> Optional[Dict[str, Any]]:
        self.switched = False

        if not is_aiming:
            # 未按住瞄准键：不锁定，只提供"离准星最近"的参考
            if self.state != LOCK_IDLE or self.locked is not None:
                self.reset()
            return _nearest(dets, cx, cy) if dets else None

        if not lock_enabled:
            self.reset()
            return _nearest(dets, cx, cy) if dets else None

        if not dets:
            if self.locked is None:
                self.state = LOCK_IDLE
                return None
            return self._on_loss(dets, cx, cy, lock_enabled)

        if self.locked is None:
            return self._acquire(_nearest(dets, cx, cy))

        px, py = self._predicted_center()
        r2 = self.assoc_radius * self.assoc_radius
        cand = None
        cand_d2 = float('inf')
        for d in dets:
            d2 = _sq_dist(d['x'], d['y'], px, py)
            if d2 < cand_d2:
                cand_d2 = d2
                cand = d
        if cand is None or cand_d2 > r2:
            return self._on_loss(dets, cx, cy, lock_enabled)

        self._update_velocity(cand)
        self.locked = dict(cand)
        self.lost_frames = 0
        self.assoc_fails = 0
        self.state = LOCK_TRACKING
        return self.locked


# ==============================================================================

# 11. 采集区域计算（纯逻辑，非法几何必须报真实数值并拒绝启动）
# ==============================================================================
class ConfigError(RuntimeError):
    pass


def compute_capture_region(screen_w: int, screen_h: int,
                           det_w: int, det_h: int) -> Tuple[int, int, int, int]:
    """以屏幕几何居中截取检测区域，并做严格合法性校验。"""
    sw, sh, dw, dh = int(screen_w), int(screen_h), int(det_w), int(det_h)
    if dw <= 0 or dh <= 0:
        raise ConfigError('detect_width/height 必须为正数，实际 %dx%d' % (dw, dh))
    if sw <= 0 or sh <= 0:
        raise ConfigError('采集输出分辨率非法: %dx%d（无法取得屏幕几何）' % (sw, sh))
    if dw > sw or dh > sh:
        raise ConfigError(
            '检测区域 %dx%d 大于采集输出 %dx%d，region 会出现负坐标。'
            '请把 detect_width/height 降到 <= 屏幕分辨率，或检查 capture_backend 的 output_idx。'
            % (dw, dh, sw, sh))
    left = (sw - dw) // 2
    top = (sh - dh) // 2
    return (left, top, left + dw, top + dh)


def resolve_output_geometry(capture_mod: Any, output_idx: int = 0) -> Optional[Tuple[int, int]]:
    """尽量拿到"实际被采集 output 的几何"，拿不到返回 None（由调用方降级）。"""
    # 1) bettercam / dxcam 自带 output_info(): [(device_idx, output_idx, (l,t,r,b)), ...]
    for fn_name in ('output_info', 'device_info'):
        fn = getattr(capture_mod, fn_name, None)
        if fn is None:
            continue
        try:
            info = fn()
        except Exception as e:      # noqa: BLE001 - 第三方只读探测，失败即降级
            log('[Capture] %s() 不可用（%s），改用系统屏幕尺寸' % (fn_name, e), LOG_DEBUG)
            continue
        if not info:
            continue
        try:
            entries = list(info)
            if output_idx < len(entries):
                item = entries[output_idx]
                box = item[-1]
                if isinstance(box, (tuple, list)) and len(box) == 4:
                    l, t, r, b = [int(v) for v in box]
                    if r > l and b > t:
                        return (r - l, b - t)
        except (TypeError, ValueError, IndexError) as e:
            log('[Capture] 解析 %s() 返回值失败: %s' % (fn_name, e), LOG_DEBUG)
    return None


def get_screen_size_by_monitor(output_idx: int = 0) -> Tuple[Tuple[int, int], str]:
    """优先 screeninfo 拿多显示器几何；没装就用 GetSystemMetrics 拿主屏。"""
    try:
        import screeninfo
    except ImportError:
        size = get_platform().get_screen_size()
        log('[Capture] 未安装 screeninfo，降级为 GetSystemMetrics 主屏 %dx%d' % size, LOG_WARN)
        return size, 'GetSystemMetrics'
    try:
        monitors = sorted(list(screeninfo.get_monitors()), key=lambda m: (m.x, m.y))
    except Exception as e:      # noqa: BLE001 - 第三方探测
        size = get_platform().get_screen_size()
        log('[Capture] screeninfo.get_monitors() 失败（%s），降级为主屏 %dx%d' % (e, size[0], size[1]), LOG_WARN)
        return size, 'GetSystemMetrics'
    if not monitors:
        size = get_platform().get_screen_size()
        return size, 'GetSystemMetrics'
    idx = min(max(0, int(output_idx)), len(monitors) - 1)
    m = monitors[idx]
    return (int(m.width), int(m.height)), 'screeninfo[%d]' % idx


# ==============================================================================
