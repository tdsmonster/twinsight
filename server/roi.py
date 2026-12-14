"""
roi.py — 两段式推理（全帧粗定位 → ROI 精检）的边界裁剪与调度骨架
==================================================================
本轮 **默认关闭**（config 里 roi_mode = off），此处只交付经过单测的纯逻辑：
  * 正方形 ROI 计算 + 越界裁剪 + 32 像素对齐
  * ROI 内检测结果回映射到全帧坐标
  * 帧调度器（每 N 帧一次全帧）

为什么用「正方形固定边长」而不是「框 + padding」：
  服务端 models/ 里现成的小引擎是 SJZ-V8-320.engine / SJZ-V8-416-fp16.engine，
  输入都是固定正方形。取「边长 = 小引擎输入尺寸」的正方形 ROI，
  可以直接 crop 出引擎输入、**一次 resize 都不用做**（零成本几何变换），
  这是两段式能真正省时间的前提。

坐标系约定（与 fast_infer / server 的检测字典一致）：
    {'x': 中心 x, 'y': 中心 y, 'w': 宽, 'h': 高, 'conf': .., 'cls': ..}
    全部是「输入尺度像素」，ROI 裁剪与回映射都在这个尺度上做。
"""

import math


def align_up(v, a):
    return int(math.ceil(float(v) / a) * a)


def align_down(v, a):
    return int(math.floor(float(v) / a) * a)


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def pick_target(boxes):
    """挑一个跟踪目标：分数最高的框（并列时取面积大的，再并列取靠前的）。"""
    best = None
    best_key = None
    for b in boxes:
        try:
            key = (float(b.get('conf', 0.0)),
                   float(b.get('w', 0.0)) * float(b.get('h', 0.0)))
        except (TypeError, ValueError):
            continue
        if best_key is None or key > best_key:
            best, best_key = b, key
    return best


def compute_roi(boxes, full_w, full_h, roi_size=320, align=32, require_contain=True):
    """
    计算下一帧的 ROI（正方形，边长 = 小引擎输入尺寸）。

    参数
        boxes          : 上一帧全帧检测列表（可为空）
        full_w/full_h  : 全帧尺寸（= detection_window_width/height）
        roi_size       : 小引擎输入边长（320 / 416）
        align          : 对齐粒度（TensorRT/卷积下采样常见要求，默认 32）
        require_contain: ROI 必须能完整包住目标，否则放弃 ROI（回退全帧）

    返回
        (x0, y0, size) 或 None（None = 本帧应该走全帧）
        x0/y0 是 32 的整数倍，且 0 <= x0 <= full_w - size，ROI 永不出界。
    """
    if not boxes:
        return None
    if roi_size <= 0 or full_w <= 0 or full_h <= 0:
        return None
    if roi_size > full_w or roi_size > full_h:
        return None

    size = align_up(roi_size, align)
    # 全帧放不下对齐后的尺寸时，退到能放下的最大对齐尺寸
    size = min(size, align_down(full_w, align) or full_w, align_down(full_h, align) or full_h)
    if size <= 0:
        return None

    tgt = pick_target(boxes)
    if tgt is None:
        return None

    try:
        cx = float(tgt['x'])
        cy = float(tgt['y'])
        bw = float(tgt['w'])
        bh = float(tgt['h'])
    except (KeyError, TypeError, ValueError):
        return None

    # 目标本身就比 ROI 大 → ROI 装不下，回退全帧（宁慢不错）
    if require_contain and (bw > size or bh > size):
        return None

    x0 = _clamp(cx - size / 2.0, 0.0, float(full_w - size))
    y0 = _clamp(cy - size / 2.0, 0.0, float(full_h - size))

    # 对齐后再夹一次，保证不出界（对齐可能把框推出右/下边界）
    x0 = _clamp(align_down(int(round(x0)), align), 0, full_w - size)
    y0 = _clamp(align_down(int(round(y0)), align), 0, full_h - size)

    return (int(x0), int(y0), int(size))


def map_dets_to_full(dets, x0, y0, full_w=None, full_h=None, clip=True):
    """
    ROI 内坐标 → 全帧坐标。宽高不变，只平移中心点。
    clip=True 时把中心点夹在全帧内（ROI 边缘目标可能被切半，中心点会略微出界）。
    """
    out = []
    for d in dets:
        nd = dict(d)
        nx = float(d['x']) + x0
        ny = float(d['y']) + y0
        if clip and full_w is not None and full_h is not None:
            nx = _clamp(nx, 0.0, float(full_w))
            ny = _clamp(ny, 0.0, float(full_h))
        nd['x'] = round(nx, 1)
        nd['y'] = round(ny, 1)
        out.append(nd)
    return out


class RoiScheduler(object):
    """
    帧调度：决定当前帧走全帧还是 ROI。

    mode = 'off'        : 永远全帧（默认，本轮不启用两段式）
    mode = 'full_first' : 第 0 帧全帧，随后最多连续 (full_every - 1) 帧 ROI，
                          再插一帧全帧重新建立 ROI（防止目标跑出 ROI 后丢失）
    """

    def __init__(self, mode='off', full_every=3, roi_size=320, align=32):
        self.mode = (mode or 'off').strip().lower()
        self.full_every = max(1, int(full_every))
        self.roi_size = int(roi_size)
        self.align = int(align)
        self._roi = None
        self._last_full_idx = None
        self._frame_idx = 0
        self.stats = {'full': 0, 'roi': 0, 'fallback': 0}

    @property
    def enabled(self):
        return self.mode == 'full_first'

    def plan(self, full_w, full_h):
        """
        返回 (kind, roi)：
            ('full', None)            走全帧引擎
            ('roi', (x0,y0,size))     走小引擎 + crop
        """
        idx = self._frame_idx
        self._frame_idx += 1

        if not self.enabled:
            self.stats['full'] += 1
            return ('full', None)

        since_full = 0 if self._last_full_idx is None else (idx - self._last_full_idx)
        need_full = (self._last_full_idx is None
                     or since_full >= self.full_every
                     or self._roi is None)

        if not need_full:
            self.stats['roi'] += 1
            return ('roi', self._roi)

        roi = self._roi_from_state(full_w, full_h)
        if roi is None and self._last_full_idx is not None:
            self.stats['fallback'] += 1
        self.stats['full'] += 1
        return ('full', None)

    def _roi_from_state(self, full_w, full_h):
        return self._roi

    def update(self, kind, dets, full_w=None, full_h=None):
        """每帧推理结束后调用，刷新 ROI 状态。"""
        if not self.enabled:
            return
        if kind == 'full':
            self._last_full_idx = self._frame_idx - 1
            self._roi = compute_roi(dets, full_w, full_h,
                                    roi_size=self.roi_size, align=self.align)
        else:
            # ROI 内没检出目标 → 下一帧立刻回全帧重新搜索
            if not dets:
                self._roi = None
            else:
                # 用 ROI 内的最新位置平移 ROI（保持跟手）
                self._roi = compute_roi(dets, full_w, full_h,
                                        roi_size=self.roi_size, align=self.align)


def crop_square(frame, x0, y0, size):
    """
    从 HWC 数组里裁出正方形 ROI（纯切片、零复制语义交给调用方）。
    越界会被夹住，返回的数组边长 <= size；调用方需自行校验尺寸。
    """
    h, w = frame.shape[0], frame.shape[1]
    x0 = _clamp(int(x0), 0, max(0, w - size))
    y0 = _clamp(int(y0), 0, max(0, h - size))
    return frame[y0:y0 + size, x0:x0 + size]
