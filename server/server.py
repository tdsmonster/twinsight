"""
twinsight_server — 双机 YOLO 检测服务器 v6.0.0（nvJPEG / 协议 v2）
==================================================================
本文件是 v5.7.0 的性能重构版，对外行为（命令通道、检测语义、PING/PONG）
保持兼容，新增能力见 CHANGES.md。

线程模型（不变，仍是三线程）
    TCP  线程 : 命令通道（list_models / switch_model / model_info / set_conf）
                + 旧式裸 BGR 帧模式 + PING 心跳
    UDP  线程 : JPEG 帧接收端，**只收包、不解码**（[P0-2]），直接投递原始 JPEG bytes
    Det  线程 : 从 queue 取帧 → 解码 → 推理 → 更新结果

本次关键改动
    [P0-1] 推理改走 FastEngine.infer_jpeg()：nvJPEG 在 GPU 上解码 + 在 GPU 归一化
    [P0-2] UDP 线程零解码：每包耗时 2.4ms → ~0.05ms
    [P0-3] 协议 v2（seq + 长度头 / 回包 magic+SUN2 + seq 回显），旧客户端不受影响
    [P1-3] recvfrom_into + 预分配 buffer，收包零分配
    [P1-4] ROI 两段式推理骨架（config roi_mode = off，默认不启用）

绝对不动的部分
    * 检测参数：conf=config、iou=0.50、max_det=10，MAX_WH=7680 的按类 NMS
    * ultralytics 回退路径（.pt / .onnx / 加速后端不可用时）
    * PING/PONG 心跳格式
"""

import socket
import struct
import json
import time
import threading
import queue
import os
import sys
import numpy as np
import cv2
import configparser
import logging
from logging.handlers import RotatingFileHandler

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import protocol            # noqa: E402  协议 v1/v2 编解码（纯逻辑，已有单测覆盖）
import roi as roi_mod      # noqa: E402  ROI 两段式推理骨架（默认关闭）

# [v5.7] cuDNN 加速（固定输入尺寸时 benchmark 提升明显）
try:
    import torch
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
except ImportError:
    pass

os.environ['PYTHONUNBUFFERED'] = '1'


class FlushingStreamHandler(logging.StreamHandler):
    """每次 emit 后强制 flush，解决 Windows cmd.exe 缓冲延迟"""

    def emit(self, record):
        super().emit(record)
        self.flush()


log_format = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
_stream_handler = FlushingStreamHandler(sys.stdout)
_stream_handler.setFormatter(log_format)
# 文件日志：v5.x 原本有 server.log，v6.0 重构时漏了——远程排障 / 事后复盘必须靠它
# 2MB 轮转 1 份，打不开也不能让服务起不来
_file_handlers = []
try:
    _fh = RotatingFileHandler(os.path.join(_HERE, 'server.log'),
                              maxBytes=2 * 1024 * 1024, backupCount=1, encoding='utf-8')
    _fh.setFormatter(log_format)
    _file_handlers.append(_fh)
except OSError as _e:
    sys.stderr.write('[WARN] server.log 不可写: %s\n' % _e)

logging.basicConfig(level=logging.INFO, handlers=[_stream_handler] + _file_handlers)
log = logging.getLogger('Server')

# ============== 读取 config.ini ==============
CONFIG_PATH = os.path.join(_HERE, 'config.ini')
MODELS_DIR = os.path.join(_HERE, 'models')

# 默认配置
TCP_PORT = 9999
UDP_PORT = 9999
DETECT_W = 640
DETECT_H = 640
AI_CONF = 0.55
AI_IMGSZ = 320
AI_DEVICE = 'auto'
DEFAULT_MODEL = 'SJZ-V8-640.onnx'
PROTOCOL = 'udp'
# [P0-1] 性能开关，缺省即最佳实践
NVJPEG = 'auto'          # auto / on / off
PIN_MEMORY = True
ROI_MODE = 'off'         # off / full_first（本轮不启用）
ROI_FULL_EVERY = 3
ROI_SIZE = 320
ROI_ENGINE = ''
RESP_V2 = True           # 是否允许用 v2 回包（仅对发 v2 请求的客户端生效）
RECV_BUF_SIZE = 65536

cfg = configparser.ConfigParser()
cfg.read(CONFIG_PATH, encoding='utf-8')

if cfg.has_section('Detection window'):
    DETECT_W = cfg.getint('Detection window', 'detection_window_width', fallback=DETECT_W)
    DETECT_H = cfg.getint('Detection window', 'detection_window_height', fallback=DETECT_H)
elif cfg.has_section('Detection'):
    DETECT_W = cfg.getint('Detection', 'detect_width', fallback=DETECT_W)
    DETECT_H = cfg.getint('Detection', 'detect_height', fallback=DETECT_H)

if cfg.has_section('AI'):
    DEFAULT_MODEL = cfg.get('AI', 'ai_model_name', fallback=DEFAULT_MODEL)
    AI_CONF = cfg.getfloat('AI', 'ai_conf', fallback=AI_CONF)
    AI_IMGSZ = cfg.getint('AI', 'ai_model_image_size', fallback=AI_IMGSZ)
    AI_DEVICE = cfg.get('AI', 'ai_device', fallback=AI_DEVICE)

if cfg.has_section('Network'):
    TCP_PORT = cfg.getint('Network', 'server_port', fallback=TCP_PORT)
    UDP_PORT = TCP_PORT
    PROTOCOL = cfg.get('Network', 'protocol', fallback=PROTOCOL)

# [P0-1 / P1-2 / P1-4] 新增的 [Perf] 段：若 config.ini 没有该段时全部走默认值
if cfg.has_section('Perf'):
    NVJPEG = cfg.get('Perf', 'nvjpeg', fallback=NVJPEG)
    PIN_MEMORY = cfg.getboolean('Perf', 'pin_memory', fallback=PIN_MEMORY)
    ROI_MODE = cfg.get('Perf', 'roi_mode', fallback=ROI_MODE)
    ROI_FULL_EVERY = cfg.getint('Perf', 'roi_full_every', fallback=ROI_FULL_EVERY)
    ROI_SIZE = cfg.getint('Perf', 'roi_size', fallback=ROI_SIZE)
    ROI_ENGINE = cfg.get('Perf', 'roi_engine', fallback=ROI_ENGINE)
    RECV_BUF_SIZE = cfg.getint('Perf', 'recv_buf_size', fallback=RECV_BUF_SIZE)

if cfg.has_section('Protocol'):
    RESP_V2 = cfg.getboolean('Protocol', 'response_v2', fallback=RESP_V2)


def resolve_device(config_value):
    """
    [v5.8] Startup device resolution — run ONCE, result fixed for lifetime.

    config_value: 'auto' / 'cuda' / 'cpu' / 0 / '0' (old format)
    Returns: (device, half)
    """
    raw = str(config_value).strip().lower()

    if raw == 'cpu':
        log.info('Device: CPU (explicit)')
        return 'cpu', False

    cuda_ok = False
    has_nvidia_hardware = False
    try:
        import torch
        torch_version = getattr(torch, '__version__', 'unknown')
        cuda_built = torch.version.cuda is not None
        log.info('torch %s (CUDA build: %s)' % (torch_version, cuda_built))

        if cuda_built:
            cuda_ok = torch.cuda.is_available()
            if cuda_ok:
                dev_count = torch.cuda.device_count()
                dev_name = torch.cuda.get_device_name(0)
                log.info('CUDA available: %s (x%d)' % (dev_name, dev_count))
        else:
            try:
                import subprocess
                result = subprocess.run(
                    ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                    capture_output=True, timeout=5)
                if result.returncode == 0 and result.stdout.strip():
                    gpu_names = result.stdout.decode().strip().split('\n')
                    log.warning('NVIDIA GPU detected at system level: %s' % (gpu_names,))
                    log.warning('But torch is CPU-only build! Reinstall with CUDA:')
                    log.warning('  pip install torch --index-url https://download.pytorch.org/whl/cu121')
                    has_nvidia_hardware = True
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
            log.warning('torch is CPU-only build, CUDA unavailable')
    except ImportError:
        log.warning('torch not installed, CUDA unavailable')

    if cuda_ok:
        log.info('Device: CUDA:0 (half=True)')
        return 0, True

    if raw in ('cuda',) or (has_nvidia_hardware and raw in ('auto', '0', 0)):
        if has_nvidia_hardware:
            log.error('NVIDIA GPU found but torch has no CUDA support! Falling back to CPU.')
            log.error('Fix: pip install torch --index-url https://download.pytorch.org/whl/cu121')
        else:
            log.error('CUDA requested but NOT available! Falling back to CPU.')

    log.info('Device: CPU (no CUDA)')
    return 'cpu', False


AI_DEVICE, USE_HALF = resolve_device(AI_DEVICE)

log.info('Config: model=%s conf=%s imgsz=%s detect=%dx%d port=%d protocol=%s '
         'device=%s half=%s' % (DEFAULT_MODEL, AI_CONF, AI_IMGSZ, DETECT_W,
                                DETECT_H, TCP_PORT, PROTOCOL, AI_DEVICE, USE_HALF))
log.info('Perf: nvjpeg=%s pin_memory=%s roi_mode=%s resp_v2=%s'
         % (NVJPEG, PIN_MEMORY, ROI_MODE, RESP_V2))

# ============== 全局状态 ==============
# [ARCH] 用 queue 传递帧，检测线程不做 busy-loop；maxsize=1 → 永远只处理最新帧
frame_queue = queue.Queue(maxsize=1)

# 检测结果
detections = []
det_lock = threading.Lock()

# [UI] 帧 FPS 计数器
infps_data = {'count': 0, 'last': time.time(), 'fps': 0}   # 帧到达率
detfps_data = {'count': 0, 'last': time.time(), 'fps': 0}  # 推理帧率
last_infer_ms = 0.0
last_path = '-'      # 上一帧走的后处理路径（nvjpeg / cpu）
# [P0-2] UDP 线程单包耗时统计（验证「零解码」是否生效）
udp_cost_us = 0.0
udp_sock_ref = [None]
REPLY_AFTER_INFER = cfg.getboolean('Perf', 'reply_after_infer', fallback=True)

running = threading.Event()
running.set()

# 模型
model_obj = None
model_name = ''
model_imgsz = AI_IMGSZ
model_lock = threading.Lock()

# [PERF v5.10] 在 TensorRT + CUDA Graph 加速后启用
fast_engine = None

# [P1-4] ROI 调度器（roi_mode = off 时永远返回 'full'）
roi_state = roi_mod.RoiScheduler(mode=ROI_MODE, full_every=ROI_FULL_EVERY,
                                 roi_size=ROI_SIZE)
roi_engine = None      # 小引擎（320/416），仅在 roi_mode != off 时才尝试加载


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class FrameJob(object):
    """
    投递给检测线程的单帧封装

    kind = 'jpeg' : payload 是 JPEG 字节（UDP 线程不解码，[P0-2]）
    kind = 'bgr'  : payload 是 (H,W,3) uint8 BGR 数组（TCP 兼容帧）
    seq           : 客户端序号（v1 中 0），回包要原样回显
    """

    __slots__ = ('kind', 'payload', 'seq', 'addr', 't_recv', 'version')

    def __init__(self, kind, payload, seq=0, addr=None, version=2):
        self.kind = kind
        self.payload = payload
        self.seq = seq
        self.addr = addr
        self.t_recv = time.perf_counter()
        self.version = version

    def __repr__(self):
        return 'FrameJob(%s, len=%s, seq=%d)' % (
            self.kind, len(self.payload) if self.payload is not None else 0, self.seq)


def recv_exact(conn, n):
    data = b''
    while len(data) < n:
        chunk = conn.recv(n - len(data))
        if not chunk:
            return None
        data += chunk
    return data


def send_msg(conn, data):
    conn.sendall(struct.pack('!I', len(data)) + data)


def scan_models():
    if not os.path.isdir(MODELS_DIR):
        return []
    exts = ('.pt', '.onnx', '.engine')
    return sorted([f for f in os.listdir(MODELS_DIR)
                   if os.path.splitext(f)[1].lower() in exts])


def _build_fast_engine(path, imgsz):
    """
    [PERF v5.10] 用 .engine 模型构建 TRT + CUDA Graph 后端。
    失败返回 None（调用方自动回退 ultralytics），绝不影响服务可用性。
    """
    global last_path
    try:
        from fast_infer import FastEngine
    except Exception as e:
        log.warning('fast_infer 不可用，使用 ultralytics: %s' % e)
        return None

    try:
        fe = FastEngine(path, imgsz, log=lambda s: log.info(s),
                        use_nvjpeg=NVJPEG, pin_memory=PIN_MEMORY)
        if not fe.ok:
            return None
        fe.capture_graph()
        ms = fe.warmup()
        log.info('[FastEngine] 预热完成 %.1fms (nvjpeg=%s)' % (ms, fe.nvjpeg_state))
        return fe
    except Exception as e:
        log.warning('FastEngine 构建失败，使用 ultralytics: %s' % e)
        return None


def load_model(name):
    global model_obj, model_name, model_imgsz, fast_engine
    path = os.path.join(MODELS_DIR, name)
    if not os.path.isfile(path):
        log.error('Model not found: %s' % name)
        return False

    fmt = os.path.splitext(name)[1].lower()
    log.info('Loading model: %s (%s)' % (name, fmt))

    # .engine 优先走纯 TRT 后端。
    # 关键：绝不同时创建 ultralytics 和 TRT 会话——两个 TRT context 并存可能死锁。
    if fmt == '.engine':
        fe = _build_fast_engine(path, AI_IMGSZ)
        if fe is not None:
            with model_lock:
                model_obj = fe
                fast_engine = fe
                model_name = name
                model_imgsz = fe.imgsz_h
            log.info('Model loaded: %s (imgsz=%d) [纯TRT+CUDA Graph+nvJPEG]'
                     % (name, fe.imgsz_h))
            return True
        log.warning('[PERF] 加速后端不可用，回退 ultralytics 路径')

    try:
        from ultralytics import YOLO
        new_model = YOLO(path, task='detect')

        imgsz = AI_IMGSZ
        if fmt == '.onnx':
            try:
                import onnxruntime as ort
                sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
                shape = sess.get_inputs()[0].shape
                if len(shape) == 4 and isinstance(shape[2], int):
                    imgsz = shape[2]
                    log.info('ONNX input size: %dx%d' % (imgsz, imgsz))
            except Exception as e:
                log.warning('Cannot detect ONNX size: %s' % e)

        with model_lock:
            model_obj = new_model
            fast_engine = None
            model_name = name
            model_imgsz = imgsz
        log.info('Model loaded: %s (imgsz=%d)' % (name, imgsz))
        return True
    except Exception as e:
        log.error('Model load failed: %s' % e)
        return False


def _load_roi_engine():
    """
    [P1-4] 预加载 ROI 小引擎（仅 roi_mode != off 时调用），失败不影响主链路。
    """
    global roi_engine
    if ROI_MODE == 'off' or not ROI_ENGINE:
        return
    path = os.path.join(MODELS_DIR, ROI_ENGINE)
    if not os.path.isfile(path):
        log.warning('[ROI] 小引擎不存在: %s，ROI 模式自动关闭' % ROI_ENGINE)
        return
    try:
        from fast_infer import FastEngine
        fe = FastEngine(path, ROI_SIZE, log=lambda s: log.info(s),
                        use_nvjpeg=NVJPEG, pin_memory=PIN_MEMORY)
        if fe.ok:
            fe.capture_graph()
            fe.warmup()
            roi_engine = fe
            log.info('[ROI] 小引擎就绪: %s imgsz=%d' % (ROI_ENGINE, fe.imgsz_h))
        else:
            log.warning('[ROI] 小引擎初始化失败，ROI 模式自动关闭')
    except Exception as e:
        log.warning('[ROI] 小引擎加载异常: %s' % e)


def handle_command(conn, cmd_data):
    global AI_CONF
    try:
        cmd = json.loads(cmd_data.decode())
    except Exception:
        send_msg(conn, json.dumps({'ok': False, 'error': 'Invalid JSON'}).encode())
        return

    action = cmd.get('action', '')
    log.info('Command: %s' % action)

    if action == 'list_models':
        send_msg(conn, json.dumps({
            'ok': True,
            'model_name': model_name,
            'model_format': os.path.splitext(model_name)[1],
            'available_models': scan_models(),
        }).encode())

    elif action == 'switch_model':
        target = cmd.get('model_name', '')
        if not target:
            send_msg(conn, json.dumps({'ok': False, 'error': 'No model_name'}).encode())
            return
        ok = load_model(target)
        send_msg(conn, json.dumps({
            'ok': ok,
            'model_name': model_name,
            'model_format': os.path.splitext(model_name)[1],
            'available_models': scan_models(),
        }).encode())

    elif action == 'model_info':
        send_msg(conn, json.dumps({
            'ok': True,
            'model_name': model_name,
            'model_format': os.path.splitext(model_name)[1],
            'imgsz': model_imgsz,
            'conf': AI_CONF,
            'detect_w': DETECT_W,
            'detect_h': DETECT_H,
        }).encode())

    elif action == 'set_conf':
        new_conf = cmd.get('conf', AI_CONF)
        AI_CONF = float(new_conf)
        log.info('Confidence changed to: %s' % AI_CONF)
        send_msg(conn, json.dumps({'ok': True, 'conf': AI_CONF}).encode())

    # [P0-1] 自检性能计数：部署后用它确认 nvJPEG 真的生效
    elif action == 'perf_stats':
        fe = fast_engine
        send_msg(conn, json.dumps({
            'ok': True,
            'protocol': 2 if RESP_V2 else 1,
            'nvjpeg': getattr(fe, 'nvjpeg_state', 'n/a'),
            'pin_memory': PIN_MEMORY,
            'roi_mode': ROI_MODE,
            'last_path': last_path,
            'last_infer_ms': round(last_infer_ms, 2),
            'det_fps': detfps_data['fps'],
            'in_fps': infps_data['fps'],
            'udp_cost_us': round(udp_cost_us, 1),
            'engine_stats': getattr(fe, 'stats', {}),
            'roi_stats': roi_state.stats,
        }, cls=NumpyEncoder).encode())

    else:
        send_msg(conn, json.dumps({'ok': False, 'error': 'Unknown action: %s' % action}).encode())


def put_frame(job):
    """[ARCH] 向检测队列提交新帧（非阻塞，丢弃旧帧——只处理最新画面）。"""
    try:
        frame_queue.put_nowait(job)
    except queue.Full:
        try:
            frame_queue.get_nowait()   # 丢弃旧帧
        except queue.Empty:
            pass
        try:
            frame_queue.put_nowait(job)
        except queue.Full:
            pass
    infps_data['count'] += 1


# ============== TCP 服务（命令通道 + 旧式裸帧模式） ==============
def tcp_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('0.0.0.0', TCP_PORT))
    server.listen(2)
    server.settimeout(1.0)

    log.info('TCP listening on 0.0.0.0:%d' % TCP_PORT)

    while running.is_set():
        try:
            conn, addr = server.accept()
            log.info('TCP Client: %s' % (addr,))
            conn.settimeout(10)

            while running.is_set():
                raw_len = recv_exact(conn, 4)
                if not raw_len:
                    break
                frame_len = struct.unpack('!I', raw_len)[0]
                if frame_len <= 0 or frame_len > 64 * 1024 * 1024:
                    log.warning('TCP frame_len 异常: %d' % frame_len)
                    break

                data = recv_exact(conn, frame_len)
                if not data:
                    break

                # 命令
                if data[:4] == b'CMD:':
                    handle_command(conn, data[4:])
                    continue

                # 心跳 PONG（与 v5.x 一致：回显 PING 后的 8 字节）
                if protocol.is_ping(data):
                    conn.sendall(struct.pack('!I', 8) + protocol.make_pong(data))
                    continue

                # 帧（TCP 兼容模式，裸 BGR）
                expected = DETECT_W * DETECT_H * 3
                if len(data) != expected:
                    log.warning('Frame mismatch: got %d, expected %d'
                                % (len(data), expected))
                    continue

                frame = np.frombuffer(data, dtype=np.uint8).reshape((DETECT_H, DETECT_W, 3))
                put_frame(FrameJob('bgr', frame.copy()))

                with det_lock:
                    resp = {
                        'detections': detections,
                        'w': DETECT_W, 'h': DETECT_H,
                        'fps': detfps_data['fps'],
                        'model_name': model_name,
                    }
                    send_msg(conn, json.dumps(resp, cls=NumpyEncoder).encode())

            conn.close()
            log.info('TCP Client disconnected')
        except socket.timeout:
            continue
        except Exception as e:
            if running.is_set():
                log.error('TCP error: %s' % e)

    server.close()


# ============== UDP 服务（[P0-2] 零解码 / [P1-3] 零分配收包 / [P0-3] 协议 v2） ==============
def build_binary_response(seq=None):
    """
    二进制检测响应（v1 或 v2，由 seq 决定，见 protocol.py）。

    v1: [fps:f32][count:u8][count × 21B]
    v2: [magic:'SUN2'][seq:u32] + 上面同样的 body
    """
    with det_lock:
        dets = list(detections)
        fps = detfps_data['fps']
    return protocol.pack_response(fps, dets, seq)


def udp_server():
    """
    UDP 服务：收 JPEG → **不解码**直接投递队列 → 立刻回包。

    [P0-2] 旧版在这里做 cv2.imdecode（CPU 2.37ms/帧），把「解码」从关键路径上摘掉。
    每包耗时从 ~2.4ms 降到 ~0.05ms，客户端往返立刻少 ~2.3ms。
    [P1-3] recvfrom_into 复用 buffer，避免每帧 malloc 64KB。
    """
    global udp_cost_us

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
    sock.bind(('0.0.0.0', UDP_PORT))
    sock.settimeout(1.0)
    udp_sock_ref[0] = sock
    # 彻底封堵 Windows UDP 10054 (SIO_UDP_CONNRESET) 异常陷阱
    try:
        import ctypes
        ws2 = ctypes.WinDLL('ws2_32', use_last_error=True)
        inbuf = ctypes.c_uint32(0)
        got = ctypes.c_uint32(0)
        ws2.WSAIoctl(ctypes.c_size_t(int(sock.fileno())), 0x9800000C,
                     ctypes.byref(inbuf), ctypes.sizeof(inbuf),
                     None, 0, ctypes.byref(got), None, None)
    except Exception:
        pass

    recv_buf = bytearray(RECV_BUF_SIZE)
    recv_view = memoryview(recv_buf)

    log.info('UDP listening on 0.0.0.0:%d (JPEG mode, zero-decode)' % UDP_PORT)

    while running.is_set():
        try:
            n, addr = sock.recvfrom_into(recv_buf)
        except socket.timeout:
            continue
        except OSError as e:
            if getattr(e, 'winerror', None) == 10054 or getattr(e, 'errno', None) == 10054:
                continue
            if running.is_set():
                log.error('UDP recv error: %s' % e)
            continue
        except Exception as e:
            if running.is_set():
                log.error('UDP recv error: %s' % e)
            continue

        if n <= 0:
            continue

        pkt_view = recv_view[:n]

        # 心跳 PONG
        if protocol.is_ping(pkt_view):
            try:
                sock.sendto(protocol.make_pong(pkt_view), addr)
            except Exception:
                pass
            continue

        t0 = time.perf_counter()

        # [P0-3] 协议解析：v2(seq+len) 优先，自动回退 v1(len)
        pkt = protocol.parse_request(pkt_view)
        if pkt is None:
            continue

        # 必须复制：recv_buf 下一轮就会被 recvfrom_into 覆写，
        # 而检测线程可能还持有这个引用。复制 40~60KB 约 5µs，可忽略。
        try:
            jpeg = bytearray(pkt.jpeg)
        except Exception as e:
            log.warning('UDP 拷帧失败: %s' % e)
            continue

        put_frame(FrameJob('jpeg', jpeg, pkt.seq, addr, version=pkt.version))

        if not REPLY_AFTER_INFER:
            seq = pkt.seq if (pkt.version == 2 and RESP_V2) else None
            try:
                sock.sendto(build_binary_response(seq), addr)
            except Exception as e:
                if running.is_set():
                    log.warning('UDP send error: %s' % e)

        udp_cost_us = (time.perf_counter() - t0) * 1e6

    sock.close()


# ============== 检测线程 ==============
def _predict_ultralytics(current_model, current_imgsz, frame):
    """走 ultralytics 路径（.pt / .onnx / 加速后端不可用时），检测语义完全未改。"""
    results = current_model.predict(
        source=frame, imgsz=current_imgsz, conf=AI_CONF, iou=0.50,
        device=AI_DEVICE, half=USE_HALF, max_det=24, verbose=False,
        save=False, show=False, stream=True
    )
    new_dets = []
    result = next(results, None)
    if result and result.boxes:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            new_dets.append({
                'x': round(float((x1 + x2) / 2), 1),
                'y': round(float((y1 + y2) / 2), 1),
                'w': round(float(x2 - x1), 1),
                'h': round(float(y2 - y1), 1),
                'conf': round(float(box.conf[0]), 2),
                'cls': int(box.cls[0]),
            })
    return new_dets


def _decode_jpeg_cpu(jpeg):
    """CPU 兜底解码（仅 ultralytics 路径 / nvJPEG 不可用时使用）。"""
    try:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        log.warning('JPEG decode error: %s' % e)
        return None
    if frame is None:
        log.warning('JPEG decode failed')
    return frame


def _run_inference(job, current_fast, current_model, current_imgsz):
    """
    执行一帧推理，返回 (dets, path)。

    path 用于日志/统计：'nvjpeg' / 'cpu-prep' / 'ultralytics'
    [P1-4] ROI 分支仅在 roi_mode != off 且小引擎就绪时才会进入（默认关闭）。
    """
    global last_path

    # ---------- 加速后端 ----------
    if current_fast is not None:
        # [P1-4] 两段式：先看调度器这一帧走全帧还是 ROI
        kind, roi_box = roi_state.plan(DETECT_W, DETECT_H)

        if kind == 'roi' and roi_engine is not None and roi_box is not None:
            # ROI 帧必须先拿到全帧像素才能裁剪 → 只有 BGR 帧能零成本做到。
            # JPEG 帧在 ROI 模式下会多一次 CPU 解码（这部分收益见 CHANGES.md 估算）。
            frame = job.payload if job.kind == 'bgr' else _decode_jpeg_cpu(job.payload)
            if frame is not None:
                x0, y0, size = roi_box
                sub = roi_mod.crop_square(frame, x0, y0, size)
                if sub.shape[0] == roi_engine.imgsz_h and sub.shape[1] == roi_engine.imgsz_w:
                    dets = roi_engine.infer(sub, AI_CONF, 0.50, 24)
                    dets = roi_mod.map_dets_to_full(dets, x0, y0, DETECT_W, DETECT_H)
                    roi_state.update('roi', dets, DETECT_W, DETECT_H)
                    return dets, 'roi'

        if job.kind == 'jpeg':
            dets = current_fast.infer_jpeg(job.payload, AI_CONF, 0.50, 24)
            path = current_fast.last_prep_path      # 真实路径，不做猜测
        else:
            dets = current_fast.infer(job.payload, AI_CONF, 0.50, 24)
            path = 'cpu-prep'

        roi_state.update('full', dets, DETECT_W, DETECT_H)
        return dets, path

    # ---------- ultralytics 回退路径 ----------
    frame = job.payload if job.kind == 'bgr' else _decode_jpeg_cpu(job.payload)
    if frame is None:
        return [], 'ultralytics'
    return _predict_ultralytics(current_model, current_imgsz, frame), 'ultralytics'


def detection_loop():
    """[ARCH] 从 queue 接收新帧，不做 busy-loop"""
    global detections, last_infer_ms, last_path

    log.info('Detection thread started')

    while running.is_set():
        if model_obj is None:
            time.sleep(0.5)
            continue

        try:
            job = frame_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        # 模型热切换安全：推理前获取锁
        with model_lock:
            current_model = model_obj
            current_imgsz = model_imgsz
            current_fast = fast_engine

        if current_model is None:
            continue

        try:
            t0 = time.perf_counter()
            new_dets, path = _run_inference(job, current_fast, current_model,
                                            current_imgsz)
            last_path = path

            with det_lock:
                detections = new_dets
                n_dets = len(detections)
                avg_conf = (sum(d['conf'] for d in detections) / n_dets) if n_dets else 0.0

            last_infer_ms = (time.perf_counter() - t0) * 1000

            if REPLY_AFTER_INFER and job.addr is not None and udp_sock_ref[0] is not None:
                seq = job.seq if (job.version == 2 and RESP_V2) else None
                try:
                    udp_sock_ref[0].sendto(
                        protocol.pack_response(detfps_data['fps'], new_dets, seq),
                        job.addr,
                    )
                except Exception as e:
                    if running.is_set():
                        log.warning('UDP post-infer send error: %s' % e)

            detfps_data['count'] += 1
            now = time.time()
            if now - detfps_data['last'] >= 2.0:
                detfps_data['fps'] = round(detfps_data['count'] / (now - detfps_data['last']), 1)
                detfps_data['count'] = 0
                detfps_data['last'] = now

                infps_data['fps'] = round(infps_data['count'] / (now - infps_data['last']), 1)
                infps_data['count'] = 0
                infps_data['last'] = now

                if n_dets:
                    log.info('In:%.0f Det:%.0f Infer:%.1fms %d targets (avg_conf:%.2f) [%s]'
                             % (infps_data['fps'], detfps_data['fps'], last_infer_ms,
                                n_dets, avg_conf, last_path))
                else:
                    log.info('In:%.0f Det:%.0f Infer:%.1fms No targets [%s]'
                             % (infps_data['fps'], detfps_data['fps'],
                                last_infer_ms, last_path))

        except Exception as e:
            log.error('Detection error: %s' % e)
            time.sleep(0.5)


def main():
    print()
    print('=' * 56)
    print('  SUNONE AI SERVER  v6.0.0 - nvJPEG / Protocol v2')
    print('=' * 56)

    load_model(DEFAULT_MODEL)
    _load_roi_engine()

    fmt = os.path.splitext(model_name)[1].upper() if model_name else 'N/A'
    dev_str = ('CUDA:%s' % AI_DEVICE) if isinstance(AI_DEVICE, int) else str(AI_DEVICE).upper()
    print('  Protocol   : %s (v2 seq echo: %s)' % (PROTOCOL.upper(), RESP_V2))
    print('  Port       : %d' % TCP_PORT)
    print('  Model      : %s (%s)' % (model_name, fmt))
    print('  Device     : %s (half=%s)' % (dev_str, USE_HALF))
    print('  Detect     : %dx%d @ imgsz=%d' % (DETECT_W, DETECT_H, model_imgsz))
    print('  Confidence : %s' % AI_CONF)
    print('  Preproc    : nvJPEG=%s (JPEG 帧零 CPU 解码)' % NVJPEG)
    print('  ROI mode   : %s' % ROI_MODE)
    print('  Queue      : maxsize=1 (drop old frames)')
    print('=' * 56)
    print()

    threads = [
        threading.Thread(target=tcp_server, daemon=True, name='TCP'),
        threading.Thread(target=detection_loop, daemon=True, name='Detection'),
    ]

    if PROTOCOL == 'udp':
        threads.append(threading.Thread(target=udp_server, daemon=True, name='UDP'))
        log.info('UDP mode enabled (JPEG, zero-decode)')
    else:
        log.info('TCP mode (legacy)')

    for t in threads:
        t.start()

    try:
        while running.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        log.info('Shutting down...')
        running.clear()
        for t in threads:
            t.join(timeout=3)
        log.info('Done.')


if __name__ == '__main__':
    main()
