"""
fast_infer.py — 纯 TensorRT + CUDA Graph 推理后端（v2.0，nvJPEG 全 GPU 预处理）
================================================================================
相比 v1.x 的改动（详见 CHANGES.md）：

[P0-1] nvJPEG 全 GPU 预处理
    _prep_jpeg() 用 torchvision.io.decode_jpeg(..., device='cuda') 直接在 GPU 上
    得到 (3,H,W) uint8 **RGB**，再 .to(fp16).mul_(1/255) 后整块拷进 din。
    全程零 CPU 往返，且 decode 出来的就是 RGB —— 连 cv2.cvtColor 都省掉了。
    实测（RTX 3050 服务端，probe_nvjpeg.py）：4.66ms → 1.37ms，省 3.29ms/帧。

[P0-1] 自动降级（有日志，不静默）
    nvJPEG 不可用 / 解码异常 / 尺寸不符时，逐帧退回原 _prep(frame_bgr) CPU 路径；
    失败会 WARNING，累计失败多次后永久降级并明确告知。

[P1-1] 消除多余 GPU 同步
    _decode 从「4 次强制同步」降到「1 次」（唯一一次打包 D2H）。

[P1-2] 预分配 + pinned 内存
    中间张量全部复用；CPU 路径用 pinned staging buffer，H2D 可 non_blocking。

[P1-4] ROI 两段式推理接口（默认关闭）
    infer() 接受 roi=(x0,y0,size) 时用 ROI 引擎，见 roi.py / server.py。

保持不变（硬约束）：
  * 检测语义：conf 严格大于、iou 0.50、max_det 10、MAX_WH=7680 的按类 NMS，
    与 ultralytics non_max_suppression(agnostic=False, multi_label=False) 对齐；
  * 旧的 numpy BGR 入口 infer(frame_bgr, conf, iou, max_det) 完全兼容；
  * ultralytics 回退路径在 server.py 里保持不变。

模块导入是惰性的：本文件 import 时不碰 torch / tensorrt / torchvision / cv2，
因此在没有 CUDA 的 macOS 上 `import fast_infer` 不会崩。
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:                      # numpy 是服务端硬依赖，但导入失败也不该炸掉 import
    import numpy as np
except Exception:         # pragma: no cover
    np = None

from postprocess import NumpyOps, TorchOps, decode, MAX_WH, MAX_NMS  # noqa: E402

__all__ = ['FastEngine', 'MAX_WH', 'MAX_NMS']


# nvJPEG 连续失败多少次后永久降级（避免每帧都抛异常拖慢主循环）
NVJPEG_MAX_FAILS = 20


class FastEngine(object):
    """TensorRT engine 快速推理封装（CUDA Graph + nvJPEG）。"""

    def __init__(self, engine_path, imgsz, log=print,
                 use_nvjpeg='auto', pin_memory=True):
        self.log = log
        self.engine_path = engine_path
        self.imgsz = int(imgsz)
        self.ok = False
        self._graph = None
        self._f32buf = None
        self._pin = None
        self._pin_np = None
        self._u8 = None
        self._stg = None
        self.use_pin = bool(pin_memory)
        self.device = 'cuda'

        # nvJPEG 状态机：unknown(未探测) / on / off(不可用) / disabled(连续失败)
        self.nvjpeg_state = 'unknown'
        self.nvjpeg_fails = 0
        self.stats = {'frames': 0, 'jpeg': 0, 'cpu_fallback': 0}
        # 上一帧实际走的预处理路径：'nvjpeg' / 'cpu' / '-'
        # （server 用它做日志与 perf_stats 自检，避免"以为走了 GPU 其实降级了"）
        self.last_prep_path = '-'

        try:
            import torch
            self.torch = torch
        except Exception as e:
            log('[FastEngine] torch 不可用，降级: %s' % e)
            return
        try:
            import tensorrt as trt
            self.trt = trt
        except Exception as e:
            log('[FastEngine] tensorrt 不可用，降级: %s' % e)
            return

        torch = self.torch
        trt = self.trt

        if not torch.cuda.is_available():
            log('[FastEngine] CUDA 不可用，降级')
            return

        try:
            lg = trt.Logger(trt.Logger.ERROR)
            with open(engine_path, 'rb') as f, trt.Runtime(lg) as rt:
                eng = rt.deserialize_cuda_engine(f.read())
            if eng is None:
                log('[FastEngine] engine 反序列化失败，降级')
                return
            self.engine = eng
            self.ctx = eng.create_execution_context()

            self.in_name = eng.get_tensor_name(0)
            self.out_name = eng.get_tensor_name(1)
            shape = tuple(eng.get_tensor_shape(self.in_name))
            if shape[2] <= 0 or shape[3] <= 0:
                log('[FastEngine] engine 是动态 shape，不支持，降级')
                return
            self.in_shape = shape
            self.imgsz_h, self.imgsz_w = int(shape[2]), int(shape[3])
            self.ctx.set_input_shape(self.in_name, shape)

            self.dtype = (torch.float16
                          if eng.get_tensor_dtype(self.in_name) == trt.DataType.HALF
                          else torch.float32)
            self.din = torch.zeros(shape, dtype=self.dtype, device='cuda')
            oshape = tuple(self.ctx.get_tensor_shape(self.out_name))
            self.dout = torch.zeros(oshape, dtype=self.dtype, device='cuda')
            self._oshape = oshape
            self.ctx.set_tensor_address(self.in_name, self.din.data_ptr())
            self.ctx.set_tensor_address(self.out_name, self.dout.data_ptr())

            self.num_classes = int(oshape[1]) - 4
            self.num_anchors = int(oshape[2])
            self.stream = torch.cuda.current_stream().cuda_stream

            # [P1-2] 复用缓冲区：解码用的 fp32 视图、CPU 路径的 staging
            self._f32buf = torch.empty(oshape[1:], dtype=torch.float32, device='cuda')

            # NMS 后端：优先 torchvision.ops.nms（与 ultralytics val 路径同一实现）
            tv_nms = None
            try:
                import torchvision
                tv_nms = torchvision.ops.nms
            except Exception:
                pass
            self._ops = TorchOps(torch, tv_nms)
            self._tv_nms_ok = tv_nms is not None
        except Exception as e:
            log('[FastEngine] 初始化失败，降级: %s' % e)
            self.ok = False
            return

        self.ok = True
        self._setup_nvjpeg(use_nvjpeg)

        log('[FastEngine] 就绪 input=%s out=%s nc=%d dtype=%s nvjpeg=%s'
            % (self.in_shape, oshape, self.num_classes, self.dtype,
               self.nvjpeg_state))

    # ==================================================================
    # nvJPEG 可用性探测
    # ==================================================================
    def _setup_nvjpeg(self, use_nvjpeg):
        flag = str(use_nvjpeg).strip().lower()
        if flag in ('off', '0', 'false', 'no', 'disable', 'disabled', 'cpu'):
            self.nvjpeg_state = 'off'
            self.log('[FastEngine] nvJPEG 被配置显式关闭，JPEG 帧走 cv2 CPU 解码')
            return

        try:
            from torchvision.io import decode_jpeg
        except Exception as e:
            self.nvjpeg_state = 'off'
            self.log('[FastEngine][WARN] torchvision.io.decode_jpeg 不可用，'
                     'JPEG 帧退回 cv2 CPU 解码: %s' % e)
            return

        self._decode_jpeg = decode_jpeg
        ok = self._probe_nvjpeg()
        if ok is True:
            self.nvjpeg_state = 'on'
            self.log('[FastEngine] nvJPEG 自检通过（GPU 解码 + 全 GPU 预处理已启用）')
        elif ok is False:
            self.nvjpeg_state = 'off'
        else:                       # None = 无法探测，留到第一帧再试
            self.nvjpeg_state = 'unknown'
            self.log('[FastEngine] nvJPEG 无法预探测，将在首帧尝试')

    def _probe_nvjpeg(self):
        """
        用一张 8x8 的真 JPEG 做端到端自检（decode_jpeg 存在 ≠ nvjpeg 库真能跑）。
        返回 True/False；缺 cv2 造不出样图时返回 None（推迟到首帧）。
        """
        torch = self.torch
        try:
            import cv2
        except Exception:
            return None
        try:
            probe = np.zeros((8, 8, 3), np.uint8)
            ok, enc = cv2.imencode('.jpg', probe)
            if not ok:
                return None
            raw = bytearray(enc.tobytes())
            t = self._decode_jpeg(torch.frombuffer(raw, dtype=torch.uint8),
                                  device=self.device)
            if tuple(t.shape) != (3, 8, 8):
                self.log('[FastEngine][WARN] nvJPEG 自检形状异常: %s' % (tuple(t.shape),))
                return False
            return True
        except Exception as e:
            self.log('[FastEngine][WARN] nvJPEG 自检失败，退回 CPU 解码: %s' % e)
            return False

    def _nvjpeg_fail(self, err):
        """nvJPEG 失败：明确日志 + 计数 + 超阈值永久降级。"""
        self.nvjpeg_fails += 1
        self.stats['cpu_fallback'] += 1
        n = self.nvjpeg_fails
        if n <= 3 or (n % 100) == 0:
            self.log('[FastEngine][WARN] nvJPEG 解码失败(第%d次)，本帧降级 CPU 路径: %s'
                     % (n, err))
        if n >= NVJPEG_MAX_FAILS and self.nvjpeg_state in ('on', 'unknown'):
            self.nvjpeg_state = 'disabled'
            self.log('[FastEngine][WARN] nvJPEG 连续失败 %d 次，永久降级 CPU 解码路径'
                     % n)

    # ==================================================================
    # [P0-1] nvJPEG 预处理：JPEG bytes → din（全 GPU，零 CPU 往返）
    # ==================================================================
    def _prep_jpeg(self, jpeg):
        """
        把 JPEG 字节直接解码+归一化到 self.din。

        成功返回 True；返回 False 表示调用方必须降级（原因已打日志）。
        """
        if self.nvjpeg_state in ('off', 'disabled'):
            return False
        torch = self.torch
        try:
            # torch.frombuffer 需要一个可写缓冲；bytearray 免二次拷贝
            if isinstance(jpeg, memoryview):
                jpeg = jpeg.tobytes() if jpeg.readonly else bytearray(jpeg)
            elif isinstance(jpeg, bytes):
                jpeg = bytearray(jpeg)
            elif not isinstance(jpeg, bytearray):
                jpeg = bytearray(jpeg)

            buf = torch.frombuffer(jpeg, dtype=torch.uint8)
            # (3,H,W) uint8 RGB，已经在 GPU 上
            x = self._decode_jpeg(buf, device=self.device)
        except Exception as e:
            self._nvjpeg_fail(e)
            return False

        if x.dim() != 3 or int(x.shape[0]) != 3:
            self._nvjpeg_fail('解码结果形状异常 %s' % (tuple(x.shape),))
            return False

        if int(x.shape[1]) != self.imgsz_h or int(x.shape[2]) != self.imgsz_w:
            # 尺寸不符时若做 GPU 双线性缩放，插值语义会与旧版 cv2.resize 不同，
            # 违反「检测语义不变」的硬约束 → 退回 CPU 路径（cv2.resize）
            self._nvjpeg_fail('尺寸 %dx%d 与引擎 %dx%d 不符'
                              % (x.shape[2], x.shape[1], self.imgsz_w, self.imgsz_h))
            return False

        # uint8 RGB → fp16/32 [0,1]，直接原地拷进预分配的 din[0] 再归一化，省去每帧 2.4MB 中间张量分配
        self.din[0].copy_(x, non_blocking=True)
        self.din[0].mul_(1.0 / 255.0)

        self.stats['jpeg'] += 1
        self.last_prep_path = 'nvjpeg'
        if self.nvjpeg_state == 'unknown':
            self.nvjpeg_state = 'on'
            self.log('[FastEngine] nvJPEG 首帧解码成功，GPU 预处理路径生效')
        return True

    # ==================================================================
    # 旧 CPU 路径（降级用；语义与 v1.x 完全一致）
    # ==================================================================
    def _prep(self, frame_bgr):
        """
        CPU 解码/resize/转色 + H2D。返回 None（结果已写入 self.din）。
        [P1-2] 中间张量复用 + pinned staging，避免每帧新建 3 个张量。
        """
        import cv2
        torch = self.torch
        h, w = self.imgsz_h, self.imgsz_w

        if frame_bgr is None:
            raise ValueError('frame_bgr is None')
        if frame_bgr.shape[0] != h or frame_bgr.shape[1] != w:
            x = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            x = frame_bgr
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        x = np.ascontiguousarray(x.transpose(2, 0, 1))       # (3,h,w) uint8

        if self.use_pin:
            try:
                if self._pin is None:
                    self._pin = torch.empty((3, h, w), dtype=torch.uint8,
                                            pin_memory=True)
                    self._pin_np = self._pin.numpy()
                    self._u8 = torch.empty((3, h, w), dtype=torch.uint8, device='cuda')
                    self._stg = torch.empty((3, h, w), dtype=self.dtype, device='cuda')
                np.copyto(self._pin_np, x)                     # 直接写进 pinned
                self._u8.copy_(self._pin, non_blocking=True)   # 真异步 H2D
                self._stg.copy_(self._u8, non_blocking=True)   # uint8 → fp16( GPU 上)
                self._stg.div_(255.0)                          # 归一化在 GPU 上
                self.din[0].copy_(self._stg, non_blocking=True)
                return
            except Exception as e:
                self.use_pin = False
                self.log('[FastEngine][WARN] pinned staging 失败，改用普通 H2D: %s' % e)

        d = torch.from_numpy(x).cuda(non_blocking=True)
        self.din[0].copy_(d.to(self.dtype).mul_(1.0 / 255.0), non_blocking=True)

    # ==================================================================
    # CUDA Graph
    # ==================================================================
    def capture_graph(self):
        torch = self.torch
        for _ in range(10):
            self.ctx.execute_async_v3(self.stream)
        torch.cuda.synchronize()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                self.ctx.execute_async_v3(s.cuda_stream)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                self.ctx.execute_async_v3(s.cuda_stream)
            torch.cuda.synchronize()
            self._graph = g
            self.log('[FastEngine] CUDA Graph 捕获成功')
            return True
        except Exception as e:
            self.log('[FastEngine] CUDA Graph 捕获失败，退回普通执行: %s' % e)
            self._graph = None
            return False

    # ==================================================================
    # 执行 + 解码
    # ==================================================================
    def _run(self, use_graph=True):
        if use_graph and self._graph is not None:
            self._graph.replay()
        else:
            self.ctx.execute_async_v3(self.stream)

    def _decode(self, conf, iou, max_det):
        """
        [P1-1] 输出解码：唯一一次 D2H（打包成 (M,6)），不再 bool(mask.any())。
        """
        torch = self.torch
        # dout 是 fp16/32 → 拷进预分配 fp32 缓冲（.float() 在已是 fp32 时零拷贝）
        self._f32buf.copy_(self.dout[0], non_blocking=True)
        dets = decode(self._ops, self._f32buf, self.num_classes,
                      conf, iou, max_det)
        self.stats['frames'] += 1
        return dets

    # ---------- 公开入口 ----------
    def infer(self, frame_bgr=None, conf=0.45, iou=0.50, max_det=10,
              use_graph=True, payload=None):
        """
        兼容旧签名 infer(frame_bgr, conf, iou, max_det)；
        payload=<JPEG bytes> 时走 nvJPEG 路径（P0-1）。

        返回 [{x,y,w,h,conf,cls}, ...]，坐标是引擎输入尺度像素。
        """
        if not self.ok:
            return []
        if payload is not None:
            return self.infer_jpeg(payload, conf, iou, max_det, use_graph)

        self._prep(frame_bgr)
        self._run(use_graph)
        return self._decode(conf, iou, max_det)

    def infer_jpeg(self, jpeg, conf=0.45, iou=0.50, max_det=10, use_graph=True):
        """JPEG 字节直入：nvJPEG 全 GPU 预处理，失败自动降级 cv2 CPU 解码。"""
        if not self.ok:
            return []

        if not self._prep_jpeg(jpeg):
            # ---- 降级：cv2 CPU 解码 + 旧 _prep 路径（有日志，不静默）
            import cv2
            try:
                arr = np.frombuffer(jpeg, np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except Exception as e:
                self.log('[FastEngine][WARN] JPEG 降级解码失败: %s' % e)
                return []
            if frame is None:
                self.log('[FastEngine][WARN] JPEG 降级解码返回 None，丢弃该帧')
                return []
            self.stats['cpu_fallback'] += 1
            self._prep(frame)
            self.last_prep_path = 'cpu'
        else:
            self.last_prep_path = 'nvjpeg'

        self._run(use_graph)
        return self._decode(conf, iou, max_det)

    def warmup(self):
        """预热：消除首次推理的 autotune 开销（实测可省 ~14ms 首帧）。"""
        if not self.ok:
            return 0.0
        import time
        dummy = np.zeros((self.imgsz_h, self.imgsz_w, 3), np.uint8)
        t0 = time.perf_counter()
        self.infer(dummy, 0.45, 0.50, 10)
        return (time.perf_counter() - t0) * 1000.0


# 无 torch 环境下的占位（server 用它做能力判断，避免 import 崩）
def torch_available():
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())
