"""
postprocess.py — YOLO 输出解码 + 按类 NMS（**与后端无关的公共实现**）。
=====================================================================
设计动机：
--------
旧版 fast_infer._decode 把「解码 + NMS」直接写在 torch 代码里，导致
  * 无法在 macOS（无 torch/CUDA）上做语义回归测试；
  * 想测试只能 mock —— 把验证的逻辑 mock 掉等于没测。

本模块把同一份解码算法抽到「数组后端 + 适配层(Ops)」之上：
  * TorchOps  — 跑在 GPU 上（生产路径，性能与旧版一致）
  * NumpyOps  — 跑在 CPU 上（单测用，也是 torch 不可用时的参考实现）
解码/NMS 是**同一份源码**在两种后端上执行，所以单测覆盖到的就是生产代码，
没有任何 mock。

数值定义（逐条对齐 ultralytics non_max_suppression(agnostic=False,
multi_label=False) 以及旧版 fast_infer._decode）：
  1. 输出布局 (1, 4+nc, 8400)：前 4 = cx,cy,w,h（640 输入尺度像素），
     后 nc = 未 sigmoid 的分数。
  2. multi_label=False：每个 anchor 只取最高分类别。
  3. conf 过滤：conf > conf_thres（严格大于）。
  4. xywh → xyxy。
  5. 按分数降序排序，超过 MAX_NMS 时截断。
  6. 按类 NMS：boxes + cls * MAX_WH(7680)，IoU > iou_thres 抑制。
  7. 最多保留 max_det 个。
  8. 输出中心点 + 宽高，四舍五入 1 位小数，conf 四舍五入 2 位小数。
"""

import numpy as np

MAX_WH = 7680        # ultralytics 默认的类别偏移量（NMS 按类隔离的关键）
MAX_NMS = 30000      # ultralytics 默认的最大候选数

_TWO32 = np.float32(2.0)


# ======================================================================
# 后端适配层
# ======================================================================
class NumpyOps(object):
    """CPU 参考后端（单测 / torch 不可用时）。"""

    name = 'numpy'

    def to_pred(self, raw_out, num_classes):
        """(4+nc, A) → (1, 4+nc, A) → (A, 4+nc) float32。"""
        arr = np.asarray(raw_out, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        return arr.T

    def max_class(self, scores):
        """每列取最大分数与类别（等价 torch.max(dim=1)）。"""
        return np.max(scores, axis=1), np.argmax(scores, axis=1)

    def stack_cols(self, cols):
        return np.stack(cols, axis=1)

    def argsort_desc(self, s):
        # stable：分数相同时保持原 anchor 顺序，与旧版 torch 行为在无并列时完全一致
        return np.argsort(-s, kind='stable')

    def count(self, mask):
        return int(np.count_nonzero(mask))

    def nms(self, boxes, scores, classes, iou_thres):
        """按类 NMS（贪心，分数降序），返回保留索引。"""
        if boxes.shape[0] == 0:
            return np.zeros((0,), dtype=np.int64)

        off = classes.astype(boxes.dtype).reshape(-1, 1) * MAX_WH
        b = boxes + off

        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
        keep = []
        suppressed = np.zeros(b.shape[0], dtype=bool)
        n = b.shape[0]
        for i in range(n):
            if suppressed[i]:
                continue
            keep.append(i)
            if i + 1 >= n:
                continue
            xx1 = np.maximum(x1[i], x1[i + 1:])
            yy1 = np.maximum(y1[i], y1[i + 1:])
            xx2 = np.minimum(x2[i], x2[i + 1:])
            yy2 = np.minimum(y2[i], y2[i + 1:])
            iw = np.maximum(xx2 - xx1, 0)
            ih = np.maximum(yy2 - yy1, 0)
            inter = iw * ih
            union = areas[i] + areas[i + 1:] - inter
            ovr = inter / np.maximum(union, 1e-9)
            suppressed[i + 1:] |= (ovr > iou_thres)
        return np.asarray(keep, dtype=np.int64)

    def to_host(self, xyxy, s, c):
        """一次「D2H」：把框/分数/类别打包成 (M,6) float32 numpy（空情况也返回 (0,6)）。"""
        m = xyxy.shape[0]
        return np.concatenate(
            [xyxy.astype(np.float32),
             s.astype(np.float32).reshape(m, 1),
             c.astype(np.float32).reshape(m, 1)], axis=1)


class TorchOps(object):
    """
    GPU 后端。构造时传入 torch 模块，本类不 import torch，
    因此 postprocess.py 在无 torch 的机器上依然可以 import。
    """

    name = 'torch'

    def __init__(self, torch, tv_nms=None):
        self.torch = torch
        self._tv_nms = tv_nms      # torchvision.ops.nms（优先使用，与官方 val 一致）

    def to_pred(self, raw_out, num_classes):
        # raw_out: GPU 上的 (4+nc, A)，先转 fp32 再转置成 (A, 4+nc)
        x = raw_out.float()
        if x.dim() == 3:
            x = x[0]
        return x.transpose(0, 1)

    def max_class(self, scores):
        return scores.max(dim=1)

    def stack_cols(self, cols):
        return self.torch.stack(cols, dim=1)

    def argsort_desc(self, s):
        return s.argsort(descending=True)

    def count(self, mask):
        return int(mask.sum().item())      # 注意：会触发同步，生产路径不调用

    def nms(self, boxes, scores, classes, iou_thres):
        torch = self.torch
        if boxes.numel() == 0:
            return torch.zeros(0, dtype=torch.long, device=boxes.device)

        off = classes.to(boxes.dtype).unsqueeze(1) * MAX_WH
        b = boxes + off

        if self._tv_nms is not None:
            try:
                return self._tv_nms(b, scores, iou_thres)
            except Exception:
                pass

        # torchvision 不可用时的纯 torch 兜底（与旧版逐行一致）
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        keep_idx = []
        suppressed = torch.zeros(b.shape[0], dtype=torch.bool, device=b.device)
        for i in range(b.shape[0]):
            if suppressed[i]:
                continue
            keep_idx.append(i)
            xx1 = torch.maximum(x1[i], x1[i + 1:])
            yy1 = torch.maximum(y1[i], y1[i + 1:])
            xx2 = torch.minimum(x2[i], x2[i + 1:])
            yy2 = torch.minimum(y2[i], y2[i + 1:])
            iw = (xx2 - xx1).clamp(min=0)
            ih = (yy2 - yy1).clamp(min=0)
            inter = iw * ih
            union = areas[i] + areas[i + 1:] - inter
            ovr = inter / union.clamp(min=1e-9)
            suppressed[i + 1:] |= (ovr > iou_thres)
        return torch.tensor(keep_idx, dtype=torch.long, device=boxes.device)

    def to_host(self, xyxy, s, c):
        """
        【P1-1】唯一一次 D2H：把 boxes/score/cls 拼成一个 (M,6) 做一次搬运到 CPU。
        旧版这里有 3 次独立 .cpu()（3 次同步）+ 1 次 bool(mask.any())（1 次同步）。

        注意：**空检测也照常打包并同步**。看似可以在空情况直接 return []，
        但那样这一帧就完全没有 host 侧同步点，CPU 会一直往下跑、GPU 队列无限堆积，
        延迟不可控 —— 对瞄准流水线是致命的，所以这里保留同步，用一次 0 字节拷贝换延迟确定性。
        """
        torch = self.torch
        packed = torch.cat(
            [xyxy, s.unsqueeze(1).to(xyxy.dtype), c.unsqueeze(1).to(xyxy.dtype)],
            dim=1)
        return packed.cpu().numpy()       # 这里直接同步一次


# ======================================================================
# 共享解码算法
# ======================================================================
def xywh2xyxy(ops, b):
    """(M,4) cx,cy,w,h → (M,4) x1,y1,x2,y2"""
    cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    half_w = w / 2
    half_h = h / 2
    return ops.stack_cols([cx - half_w, cy - half_h, cx + half_w, cy + half_h])


def decode(ops, raw_out, num_classes, conf_thres, iou_thres, max_det):
    """
    解码一帧输出 → [{x,y,w,h,conf,cls}, ...]

    raw_out: (4+nc, A)，torch 张量（GPU）或 numpy 数组。
    """
    # Fast Torch GPU path: skip (8400, 4+nc) full transpose copy & GPU argsort/tv_nms kernel launches.
    # Extract only candidates with conf > conf_thres directly to CPU, then run microsecond NumPy NMS.
    if getattr(ops, 'name', None) == 'torch':
        torch = ops.torch
        x = raw_out.float()
        if x.dim() == 3:
            x = x[0]
        cls_scores = x[4:4 + num_classes]
        conf, cls = cls_scores.max(dim=0)
        keep_idx = torch.nonzero(conf > conf_thres, as_tuple=False).squeeze(1)
        n_cand = keep_idx.numel()
        if n_cand == 0:
            return []
        sel = x[:4, keep_idx]
        cx_g, cy_g, w_g, h_g = sel[0], sel[1], sel[2], sel[3]
        hw, hh = w_g / 2, h_g / 2
        packed = torch.stack([
            cx_g - hw, cy_g - hh, cx_g + hw, cy_g + hh,
            conf[keep_idx],
            cls[keep_idx].to(sel.dtype),
        ], dim=1)
        arr = packed.cpu().numpy()
        if n_cand == 1:
            return build_detections(arr)
        scores = arr[:, 4]
        order = np.argsort(-scores, kind='stable')
        if arr.shape[0] > MAX_NMS:
            order = order[:MAX_NMS]
        arr = arr[order]
        xyxy = arr[:, :4]
        s = arr[:, 4]
        c = arr[:, 5]
        keep_cpu = NumpyOps().nms(xyxy, s, c, iou_thres)
        arr = arr[keep_cpu[:max_det]]
        return build_detections(arr)

    pred = ops.to_pred(raw_out, num_classes)

    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:4 + num_classes]

    conf, cls = ops.max_class(cls_scores)      # multi_label=False
    keep_mask = conf > conf_thres

    b = boxes_xywh[keep_mask]
    s = conf[keep_mask]
    c = cls[keep_mask]
    n_cand = s.shape[0]
    if n_cand == 0:
        return []
    xyxy = xywh2xyxy(ops, b)
    if n_cand == 1:
        arr = ops.to_host(xyxy, s, c)
        return build_detections(arr)

    order = ops.argsort_desc(s)
    if s.shape[0] > MAX_NMS:
        order = order[:MAX_NMS]
    xyxy, s, c = xyxy[order], s[order], c[order]

    keep_idx = ops.nms(xyxy, s, c, iou_thres)
    xyxy = xyxy[keep_idx][:max_det]
    s = s[keep_idx][:max_det]
    c = c[keep_idx][:max_det]

    arr = ops.to_host(xyxy, s, c)              # 唯一一次 D2H
    return build_detections(arr)


def build_detections(arr):
    """
    (M,6) float32 numpy → [{x,y,w,h,conf,cls}]

    四舍五入规则与旧版逐条一致：中心点/宽高 round(...,1)，conf round(...,2)。
    注意这里刻意用 float32 标量做中间运算，与旧版
    （np.float32 行向量上的 (x1+x2)/2）产生完全相同的位模式。
    """
    res = []
    for i in range(arr.shape[0]):
        r = arr[i]
        x1, y1, x2, y2 = r[0], r[1], r[2], r[3]
        res.append({
            'x': round(float((x1 + x2) / _TWO32), 1),
            'y': round(float((y1 + y2) / _TWO32), 1),
            'w': round(float(x2 - x1), 1),
            'h': round(float(y2 - y1), 1),
            'conf': round(float(r[4]), 2),
            'cls': int(r[5]),
        })
    return res


# ----------------------------------------------------------------------
# 便捷入口：CPU 上也跑得动的完整解码（单测 / 无 GPU 兜底）。
# ----------------------------------------------------------------------
def decode_numpy(raw_out, num_classes, conf_thres=0.45, iou_thres=0.50, max_det=10):
    return decode(NumpyOps(), raw_out, num_classes, conf_thres, iou_thres, max_det)
