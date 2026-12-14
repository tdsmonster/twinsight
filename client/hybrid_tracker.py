# -*- coding: utf-8 -*-
"""
hybrid_tracker.py — 目标游戏7类别 IFF + 混血跟枪引擎
================================================================================
融合三套经过实测验证的开源机理，针对 90Hz 异步采集 + 15ms 双机 RTT + 500Hz 控制专门裁剪：

1. 游戏 7 类别 IFF 过滤与智能防误吸（源自 study_apex/apex_features.py + 32CD99）：
   - `sjz-v26s-nms-640-fp16.engine` 类别映射：
       0: diren(敌人身体), 1: direntoubu(敌人头部), 2: duiyou(队友),
       3: xiaobing(小兵/AI), 4: daodi(倒地), 5: bachan(靶身), 6: bachangtou(靶头)
   - 白名单精确只放行敌对目标（默认 0,1,3；靶场模式下可选放行 5,6）；
   - 彻底剔除 `2:duiyou` 队友和 `4:daodi` 倒地（且支持“队友叠加空间遮罩”，避免队友框与敌人框重叠时误锁队友身位；倒地仅在未锁定或显式允许时才考虑）。

2. 头身轨道统一 + 稳定度确认 + 残影期停动防甩（源自 sunone2 mergeHeadBody + 32CD99）：
   - 头身合并：将落入敌人/靶标身体框上半区域的头框（`1->0`、`6->5`）并入身体框：
       * 身份追踪与位置关联走面积更大的身体框（极稳、不易闪烁断锁）；
       * 瞄点（pivot）在头框存在时自动对准头部偏置，头框闪烁瞬间平滑退回身体偏置，**绝对不发生头/胸框互抢来回跳**；
       * 保留姿态自适应（卧倒/趴下 `w/h >= 1.25` 时自动压低 Y 偏置回躯干中心）。
   - `size_similar` 面积比 + 长宽比门控：防止敌人走过掩体/箱子旁时误跳到邻近误检框。
   - `stable_ratio` 连续确认（默认 2~3 帧）与残影期（`max_lost` 内未检出）**停发鼠标位移**：宁可短暂等待下一帧也不瞎预测甩飞。

3. 无过冲闭环控制 + 自运动时间对齐 + 500Hz 两拍切片（源自 sunone2 MotionComp + Pure-P + Apex Slicer）：
   - `MotionCompensationRing`：记录从抓帧时刻到当前已发送的像素位移（这不是卡尔曼预测，而是精确扣除“屏幕因自身拉枪已经移动的距离”），彻底杜绝 15ms 延迟下重复消费旧误差导致画圆圈；
   - 默认关闭卡尔曼速度外推（避免急停/ADAD 变向过冲 15~21px）；
   - `MicroStepSlicer`：将 90Hz（每 11.1ms）下发的单帧目标位移切成 500Hz 下的 `60% / 40%` 两拍发出，丝滑细腻；
   - 过零瞬间阻尼 + 亚像素残差清空，确保 0 过冲收敛。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. 游戏 7 类别 IFF 过滤 & 头身合轨
# ---------------------------------------------------------------------------
CLS_ENEMY_BODY = 0      # diren
CLS_ENEMY_HEAD = 1      # direntoubu
CLS_ALLY = 2            # duiyou
CLS_BOT = 3             # xiaobing
CLS_DOWNED = 4          # daodi
CLS_RANGE_BODY = 5      # bachan
CLS_RANGE_HEAD = 6      # bachangtou


def _cls_id(d: Dict[str, Any]) -> int:
    if "cls" in d:
        return int(d["cls"])
    if "class_id" in d:
        return int(d["class_id"])
    return 0


def _center_dist2(ax: float, ay: float, bx: float, by: float) -> float:
    dx = ax - bx
    dy = ay - by
    return dx * dx + dy * dy


def _box_iou_dict(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ax1 = float(a["x"]) - float(a["w"]) * 0.5
    ay1 = float(a["y"]) - float(a["h"]) * 0.5
    ax2 = ax1 + float(a["w"])
    ay2 = ay1 + float(a["h"])

    bx1 = float(b["x"]) - float(b["w"]) * 0.5
    by1 = float(b["y"]) - float(b["h"]) * 0.5
    bx2 = bx1 + float(b["w"])
    by2 = by1 + float(b["h"])

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(1e-6, float(a["w"]) * float(a["h"]) + float(b["w"]) * float(b["h"]) - inter)
    return inter / ua


def _size_similar(w: float, h: float, ref_w: float, ref_h: float, size_ratio: float = 1.6) -> bool:
    """源自 32CD99：面积比 + 长宽比双重门控，防锁定突然跳到旁边的箱子/误检框。"""
    eps = 1e-6
    if not (w > eps and h > eps and ref_w > eps and ref_h > eps):
        return True
    s = max(1.0, float(size_ratio))
    tol = 1e-3
    lo = (1.0 / s) - tol
    hi = s + tol
    r_a = (w * h) / (ref_w * ref_h)
    if r_a < lo or r_a > hi:
        return False
    r_ar = (w / h) / (ref_w / ref_h)
    if r_ar < lo or r_ar > hi:
        return False
    return True


@dataclass
class HybridTarget:
    """经过 IFF + 头身合轨后的统一目标实体（位置用身体框保持稳定，pivot 为最终瞄点）。"""
    x: float           # 身份框中心 x
    y: float           # 身份框中心 y
    w: float           # 身份框宽
    h: float           # 身份框高
    conf: float
    cls: int
    pivot_x: float     # 实际要瞄准的像素 x（有头时瞄头，无头或趴卧时瞄身）
    pivot_y: float     # 实际要瞄准的像素 y
    has_head: bool = False


def filter_and_merge_delta_targets(
    dets: Sequence[Dict[str, Any]],
    *,
    allow_classes: Iterable[int] = (CLS_ENEMY_BODY, CLS_ENEMY_HEAD, CLS_BOT, CLS_RANGE_BODY, CLS_RANGE_HEAD),
    ignore_classes: Iterable[int] = (CLS_ALLY, CLS_DOWNED),
    suppress_near_ally: bool = True,
    ally_iou_thresh: float = 0.55,
    downed_iou_thresh: float = 0.65,
    merge_head_body: bool = True,
    prefer_head: bool = True,
    body_y_offset: float = 0.15,
    head_y_offset: float = 0.0,
    posture_aware: bool = True,
    base_conf: float = 0.45,
    locked_hint: Optional[Tuple[float, float]] = None,
    sticky_rescue_conf: float = 0.30,
    sticky_rescue_radius: float = 160.0,
) -> List[HybridTarget]:
    """
    游戏 7 类别 IFF 过滤 + 头身合轨（纯逻辑，零额外图片解码开销）。

    说明：
    - `body_y_offset`: 相对身体中心向上的比例（正值=往上抬枪，兼容原 `config.ini` 语义: `y - h * body_y_offset`）。
    - `head_y_offset`: 相对头框中心向上的比例（0.0 = 瞄头框正中心）。
    """
    if not dets:
        return []

    allowed = set(int(c) for c in allow_classes)
    ignored = set(int(c) for c in ignore_classes)

    allies: List[Dict[str, Any]] = []
    downeds: List[Dict[str, Any]] = []
    cands: List[Dict[str, Any]] = []

    rescue_r2 = float(sticky_rescue_radius) * float(sticky_rescue_radius)
    for d in dets:
        c = _cls_id(d)
        bw = float(d.get("w", 0.0))
        bh = float(d.get("h", 0.0))
        if bw <= 1.0 or bh <= 1.0:
            continue
        conf = float(d.get("conf", 1.0))

        if c == CLS_ALLY:
            if conf >= max(0.35, base_conf * 0.75):
                allies.append(d)
            continue
        if c == CLS_DOWNED:
            if conf >= max(0.35, base_conf * 0.75):
                downeds.append(d)
            continue
        if c in ignored or c not in allowed:
            continue

        # 置信度门控：小头框允许适度放宽避免移动中频闪；已锁定目标附近支持 sticky rescue
        is_head_cls = c in (CLS_ENEMY_HEAD, CLS_RANGE_HEAD)
        eff_conf = max(0.32, base_conf * 0.65) if is_head_cls else base_conf
        if conf < eff_conf:
            if locked_hint is None or conf < sticky_rescue_conf:
                continue
            if _center_dist2(float(d["x"]), float(d["y"]), locked_hint[0], locked_hint[1]) > rescue_r2:
                continue
        cands.append(d)

    if not cands:
        return []

    # 队友/倒地空间遮罩剔除：如果一个“敌人身体框”和队友/倒地框高度重合(IoU大)，
    # 且没有独立敌人头框在里面，说明多半是队友或倒地尸体被模型双重检出，直接过滤！
    if suppress_near_ally and (allies or downeds):
        filtered: List[Dict[str, Any]] = []
        for d in cands:
            c = _cls_id(d)
            is_head = c in (CLS_ENEMY_HEAD, CLS_RANGE_HEAD)
            drop = False
            if not is_head:
                for a in allies:
                    if _box_iou_dict(d, a) >= ally_iou_thresh:
                        drop = True
                        break
                if not drop:
                    for dw in downeds:
                        if _box_iou_dict(d, dw) >= downed_iou_thresh:
                            drop = True
                            break
            if not drop:
                filtered.append(d)
        cands = filtered
        if not cands:
            return []

    def _body_pivot_y(bx: float, by: float, bw: float, bh: float) -> float:
        off = float(body_y_offset)
        if posture_aware and bh > 1.0:
            ar = bw / bh
            if ar >= 1.25:
                off = 0.0
            elif ar >= 1.05:
                off *= (1.25 - ar) / 0.20
        return by - bh * off

    # 头身合并：把头框 (1->0, 6->5) 并入落入上半身范围的身体框
    bodies_idx = [i for i, d in enumerate(cands) if _cls_id(d) in (CLS_ENEMY_BODY, CLS_BOT, CLS_RANGE_BODY)]
    heads_idx = [i for i, d in enumerate(cands) if _cls_id(d) in (CLS_ENEMY_HEAD, CLS_RANGE_HEAD)]

    merged_results: List[HybridTarget] = []
    if merge_head_body and bodies_idx and heads_idx:
        drop_head = set()
        body_to_head: Dict[int, Dict[str, Any]] = {}
        body_to_hdist: Dict[int, float] = {}

        for hi in heads_idx:
            hd = cands[hi]
            hcls = _cls_id(hd)
            hx, hy = float(hd["x"]), float(hd["y"])
            best_bi = -1
            best_dist = float("inf")
            for bi in bodies_idx:
                bd = cands[bi]
                bcls = _cls_id(bd)
                # 靶场头只合靶场身，实战头只合敌人/小兵身
                if hcls == CLS_RANGE_HEAD and bcls != CLS_RANGE_BODY:
                    continue
                if hcls == CLS_ENEMY_HEAD and bcls == CLS_RANGE_BODY:
                    continue
                bx, by, bw, bh = float(bd["x"]), float(bd["y"]), float(bd["w"]), float(bd["h"])
                left = bx - bw * 0.65
                right = bx + bw * 0.65
                top = by - bh * 0.70
                bot = by + bh * 0.15
                if not (left <= hx <= right and top <= hy <= bot):
                    continue
                dist = math.hypot(hx - bx, hy - by)
                if dist < best_dist:
                    best_dist = dist
                    best_bi = bi

            if best_bi >= 0:
                drop_head.add(hi)
                if best_bi not in body_to_hdist or best_dist < body_to_hdist[best_bi]:
                    body_to_hdist[best_bi] = best_dist
                    body_to_head[best_bi] = hd

        for i, d in enumerate(cands):
            if i in drop_head:
                continue
            bx, by, bw, bh = float(d["x"]), float(d["y"]), float(d["w"]), float(d["h"])
            c = _cls_id(d)
            conf = float(d.get("conf", 1.0))
            if i in body_to_head and prefer_head:
                hd = body_to_head[i]
                px = float(hd["x"])
                py = float(hd["y"]) - float(hd["h"]) * float(head_y_offset)
                merged_results.append(HybridTarget(bx, by, bw, bh, conf, c, px, py, has_head=True))
            elif c in (CLS_ENEMY_HEAD, CLS_RANGE_HEAD):
                px = bx
                py = by - bh * float(head_y_offset)
                merged_results.append(HybridTarget(bx, by, bw, bh, conf, c, px, py, has_head=True))
            else:
                px = bx
                py = _body_pivot_y(bx, by, bw, bh)
                merged_results.append(HybridTarget(bx, by, bw, bh, conf, c, px, py, has_head=False))
        return merged_results

    for d in cands:
        bx, by, bw, bh = float(d["x"]), float(d["y"]), float(d["w"]), float(d["h"])
        c = _cls_id(d)
        conf = float(d.get("conf", 1.0))
        is_head = c in (CLS_ENEMY_HEAD, CLS_RANGE_HEAD)
        px = bx
        py = (by - bh * float(head_y_offset)) if is_head else _body_pivot_y(bx, by, bw, bh)
        merged_results.append(HybridTarget(bx, by, bw, bh, conf, c, px, py, has_head=is_head))
    return merged_results


# ---------------------------------------------------------------------------
# 2. 混血锁定状态机（32CD99 尺寸门控+滑窗确认+残影停动 + sunone2 锁人宽容）
# ---------------------------------------------------------------------------
@dataclass
class _HybridTrack:
    uid: int
    target: HybridTarget
    miss: int = 0
    matched: bool = True
    hist: Deque[int] = field(default_factory=deque)
    real_count: int = 0
    stable: bool = False
    head_rel_x: float = 0.0
    head_rel_y: float = 0.0
    head_hold_miss: int = 99


class HybridTargetTracker:
    """
    混血锁定跟踪器：
    - 滑窗稳定性门控（默认 2 帧，即 ~22ms @ 90Hz）：单帧假阳性噪点绝不甩枪；
    - 尺寸门控（32CD99 `size_similar`）：敌人经过箱子/电线杆时，不会跳锁到旁边大小差异巨大的误检框；
    - 残影期（`miss <= max_lost`）：保留锁定身份但不输出有效位移（`residual=True`），强制停发鼠标，不瞎预测、不让旁边目标接盘；
    - 超过 `max_lost` 彻底丢锁重置。
    """

    def __init__(
        self,
        max_lost: int = 8,
        assoc_radius: float = 140.0,
        stable_frames: int = 2,
        stable_window: int = 4,
        size_ratio: float = 1.8,
        hysteresis_px: float = 80.0,
    ) -> None:
        self.max_lost = max(1, int(max_lost))
        self.assoc_radius = max(10.0, float(assoc_radius))
        self.stable_frames = max(1, int(stable_frames))
        self.stable_window = max(self.stable_frames, int(stable_window))
        self.size_ratio = max(1.0, float(size_ratio))
        self.hysteresis_px = max(0.0, float(hysteresis_px))

        self._tracks: List[_HybridTrack] = []
        self._next_uid: int = 1
        self.locked_uid: int = 0
        self.switched: bool = False
        self.residual: bool = False
        self.last_locked_pos: Optional[Tuple[float, float]] = None

    def set_params(
        self,
        *,
        max_lost: Optional[int] = None,
        assoc_radius: Optional[float] = None,
        stable_frames: Optional[int] = None,
        size_ratio: Optional[float] = None,
        hysteresis_px: Optional[float] = None,
    ) -> None:
        if max_lost is not None:
            self.max_lost = max(1, int(max_lost))
        if assoc_radius is not None:
            self.assoc_radius = max(10.0, float(assoc_radius))
        if stable_frames is not None:
            self.stable_frames = max(1, int(stable_frames))
            self.stable_window = max(self.stable_frames, self.stable_window)
        if size_ratio is not None:
            self.size_ratio = max(1.0, float(size_ratio))
        if hysteresis_px is not None:
            self.hysteresis_px = max(0.0, float(hysteresis_px))

    def reset(self) -> None:
        self._tracks.clear()
        self.locked_uid = 0
        self.switched = False
        self.residual = False
        self.last_locked_pos = None

    def _push_hist(self, tr: _HybridTrack, real: int) -> None:
        if len(tr.hist) >= self.stable_window:
            tr.real_count -= tr.hist.popleft()
        tr.hist.append(real)
        tr.real_count += real
        need = min(self.stable_frames, self.stable_window)
        tr.stable = (len(tr.hist) >= need and tr.real_count >= need)

    def _find_idx(self, uid: int) -> int:
        if uid == 0:
            return -1
        for i, tr in enumerate(self._tracks):
            if tr.uid == uid:
                return i
        return -1

    def update(
        self,
        targets: Sequence[HybridTarget],
        cx: float,
        cy: float,
        is_aiming: bool,
        lock_enabled: bool = True,
    ) -> Optional[HybridTarget]:
        self.switched = False
        self.residual = False

        if not is_aiming:
            if self.locked_uid != 0 or self._tracks:
                self.reset()
            return None

        if not lock_enabled:
            self.locked_uid = 0
            self._tracks.clear()
            if not targets:
                return None
            return min(targets, key=lambda t: _center_dist2(t.pivot_x, t.pivot_y, cx, cy))

        r2 = self.assoc_radius * self.assoc_radius
        n_t = len(self._tracks)
        n_d = len(targets)
        t2d = [-1] * n_t
        d2t = [-1] * n_d

        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            gate_r2 = r2 * (1.44 if tr.uid == self.locked_uid else 1.0)
            for di, tgt in enumerate(targets):
                d2 = _center_dist2(tgt.x, tgt.y, tr.target.x, tr.target.y)
                if d2 > gate_r2:
                    continue
                if not _size_similar(tgt.w, tgt.h, tr.target.w, tr.target.h, self.size_ratio):
                    continue
                pairs.append((d2, ti, di))

        pairs.sort(key=lambda item: item[0])
        for _, ti, di in pairs:
            if t2d[ti] != -1 or d2t[di] != -1:
                continue
            t2d[ti] = di
            d2t[di] = ti

        for ti, tr in enumerate(self._tracks):
            di = t2d[ti]
            if di >= 0:
                tr.target = targets[di]
                tr.miss = 0
                tr.matched = True
                self._push_hist(tr, 1)
            else:
                tr.miss += 1
                tr.matched = False
                self._push_hist(tr, 0)

        for di, tgt in enumerate(targets):
            if d2t[di] != -1:
                continue
            nt = _HybridTrack(uid=self._next_uid, target=tgt, miss=0, matched=True)
            self._next_uid += 1
            self._push_hist(nt, 1)
            self._tracks.append(nt)

        prev_uid = self.locked_uid
        lock_lost = False
        if self.locked_uid != 0:
            li = self._find_idx(self.locked_uid)
            if li < 0 or self._tracks[li].miss > self.max_lost:
                lock_lost = True

        self._tracks = [tr for tr in self._tracks if tr.miss <= self.max_lost]

        if lock_lost:
            self.locked_uid = 0
            self.last_locked_pos = None
            self.switched = True
            # 丢锁当帧重新从当前已确认稳定轨迹中选最近目标（或等待确认）
            # 注：由于未清理非锁定稳定轨迹，如场上已有稳定第2目标可平滑接管，否则需等 stable_frames 确认

        if self.locked_uid == 0:
            stable_cands = [tr for tr in self._tracks if tr.stable and tr.matched]
            if stable_cands:
                best_tr = min(
                    stable_cands,
                    key=lambda tr: _center_dist2(tr.target.pivot_x, tr.target.pivot_y, cx, cy),
                )
                self.locked_uid = best_tr.uid
                if prev_uid != self.locked_uid:
                    self.switched = True

        li = self._find_idx(self.locked_uid)
        if li < 0:
            self.last_locked_pos = None
            return None

        lk = self._tracks[li]
        self.last_locked_pos = (lk.target.x, lk.target.y)
        if not lk.matched:
            # 32CD99 核心：残影期间保留锁定，但返回 residual=True，停发新目标位移
            self.residual = True
            return None

        t = lk.target
        if t.has_head and t.w > 1.0 and t.h > 1.0:
            lk.head_rel_x = (t.pivot_x - t.x) / t.w
            lk.head_rel_y = (t.pivot_y - t.y) / t.h
            lk.head_hold_miss = 0
        elif lk.head_hold_miss < 3 and t.w > 1.0 and t.h > 1.0:
            # 头框短暂闪丢 <=3 帧：沿用相对身体的头偏比例，防止瞄点在头与胸之间跳变抽搐
            lk.head_hold_miss += 1
            return HybridTarget(
                t.x, t.y, t.w, t.h, t.conf, t.cls,
                t.x + lk.head_rel_x * t.w,
                t.y + lk.head_rel_y * t.h,
                has_head=True,
            )
        else:
            lk.head_hold_miss = 99
        return t


# ---------------------------------------------------------------------------
# 3. 闭环自运动时间对齐队列（sunone2 MotionCompensationRing，无预测！）
# ---------------------------------------------------------------------------
class SelfMotionTracker:
    """
    记录已经发给鼠标的位移与时间戳。
    作用：当第 N 帧在 t_cap 抓屏，t_recv 回包时（中间经过 ~15ms RTT），
    如果在 [t_cap, t_recv] 这段时间里准星已经被第 N-1 帧发鼠挪动了 dx_sent, dy_sent，
    那么第 N 帧测到的画面误差 ex_cap 里其实有一部分已经被抵消了！
    扣掉这部分已发送的自运动位移，能彻底根除 90Hz+500Hz 跨帧重复拉动导致的画圈！
    """

    def __init__(self, max_samples: int = 256, lifetime_s: float = 0.5) -> None:
        self._samples: Deque[Tuple[float, float, float]] = deque(maxlen=max_samples)
        self.lifetime_s = float(lifetime_s)

    def reset(self) -> None:
        self._samples.clear()

    def record(self, dx_px: float, dy_px: float, now: float) -> None:
        if abs(dx_px) < 1e-8 and abs(dy_px) < 1e-8:
            return
        t = float(now)
        while self._samples and (t - self._samples[0][2]) > self.lifetime_s:
            self._samples.popleft()
        self._samples.append((float(dx_px), float(dy_px), t))

    def moved_since(self, since_t: float) -> Tuple[float, float]:
        if since_t <= 0.0 or not self._samples:
            return 0.0, 0.0
        sx = 0.0
        sy = 0.0
        for dx, dy, t in self._samples:
            if t >= since_t:
                sx += dx
                sy += dy
        return sx, sy
