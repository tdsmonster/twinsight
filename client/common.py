from __future__ import annotations
import os, sys, time, struct, math, socket, threading, gc, json, configparser, traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from abc import ABC, abstractmethod

APP_NAME = 'TwinSight Client'
APP_VERSION = 'v6.30-RustUltra'

IS_WINDOWS = (os.name == 'nt')

if getattr(sys, 'frozen', False):
    APP_DIR = os.path.dirname(sys.executable)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_PATH = os.path.join(APP_DIR, 'config.ini')
LOG_PATH = os.path.join(APP_DIR, 'client.log')

# ------------------------------------------------------------------------------
# 协议 / 算法常量
# ------------------------------------------------------------------------------
PROTO_MAGIC_VERSION = 2          # 协议版本（v2 = 带 seq 回显）
HEADER_FMT = '!II'               # (seq, payload_length)
RESP_MAGIC_V2 = b'SUN2'      # v6.0 服务端 v2 回包魔数（与 protocol.py 的 MAGIC_V2 一致）
HEADER_SIZE = struct.calcsize(HEADER_FMT)   # 8

# 采集色彩格式：必须用 BGRA 抓、再自己转 640² 的 BGR。
# 实测（客户端笔记本 2560x1440@144Hz，region=640x640）：
#   output_color='BGR'  → cpu 9.64~30.47 ms/帧（整帧 BGRA→BGR 转换，1.13~3.6 个核白烧）
#   output_color='BGRA' → cpu 2.86 ms/帧（只转裁剪后的 640²，省 7~27ms/帧）
# 这是"鼠标键盘一起粘滞"的根因：客户端在跟游戏抢 P 核。
CAPTURE_COLOR = 'BGRA'
JPEG_QUALITY = 65                # 主编码质量
JPEG_QUALITY_FALLBACK = 45       # 超包长时的降级质量
MAX_PAYLOAD = 60000              # 单 UDP 包上限（留出 IP 分片余量）
UDP_RECV_TIMEOUT = 0.03          # 30ms；旧版 0.5s 一次丢包就卡半秒
MAX_DIRTY_SKIP = 4               # 连续几个脏包之后放弃本帧
MAX_DETECTIONS = 64              # 单帧检测框上限（防御性解析）

# 瞄准增益基准：一切以 165Hz 的每帧步长作为 1.0 基准
REF_DT = 1.0 / 165.0
DT_MIN = 1.0 / 240.0             # 时钟抖动下限
DT_MAX = 1.0 / 30.0             # 跳帧上限（防爆冲）
DT_SCALE_MIN = 0.5               # dt 归一化系数下限（高刷时别把 P 项压没）
DT_SCALE_MAX = 2.5               # dt 归一化系数上限（低刷时保证离散稳定性）

KP_NEAR = 0.26                   # 近距比例增益
KP_FAR = 0.35                    # 远距比例增益
KP_RAMP_LO = 15.0                # 插值起点（px）
KP_RAMP_SPAN = 10.0              # 插值跨度（px）→ 15..25 连续过渡
# ---- v6.21 纯 P 控制器（推倒重来版）----
KP_PURE = 0.12                   # 每帧只走剩余误差的 28%，<1 所以数学上不可能过冲
KP_PURE_CAP = 0.60               # 允许的最大单帧比例（小 sensitivity 时兜底）
PREDICT_LEAD_S = 0.025           # 预测量只用 25ms 提前量（想关就把 predict_enabled=False）
PREDICT_LEAD_MAX = 20.0          # 提前量最多 20px，防抖
KV_BASE = 0.14                   # 【已废弃】旧 PD 速度项增益，仅保留常量兼容
FF_BLEND = 0.35                  # 目标速度与相对速度的融合权重（0=纯差分，1=纯目标速度）

VK_MAP = {
    'RightMouseButton': 0x02, 'LeftMouseButton': 0x01,
    'X2MouseButton': 0x05, 'MiddleMouseButton': 0x04,
    'F1': 0x70, 'F2': 0x71, 'F3': 0x72, 'F4': 0x73,
    'F5': 0x74, 'F6': 0x75, 'F7': 0x76, 'F8': 0x77,
    'Shift': 0x10, 'Ctrl': 0x11, 'Alt': 0x12,
    'Space': 0x20, 'Tab': 0x09, 'CapsLock': 0x14,
}
VK_RIGHT_MOUSE = 0x02
VK_LEFT_MOUSE = 0x01

AIM_KEY_CYCLE = ['RightMouseButton', 'LeftMouseButton']


# ==============================================================================
# 1. 日志（替代全部 print：--noconsole 下 sys.stdout 为 None 也不会炸）
# ==============================================================================
LOG_DEBUG, LOG_INFO, LOG_WARN, LOG_ERROR = 'DEBUG', 'INFO', 'WARN', 'ERROR'


class RateLimit:
    """限流器：避免每帧刷同一行日志。"""

    __slots__ = ('_interval', '_last')

    def __init__(self, interval: float = 2.0):
        self._interval = float(interval)
        self._last = 0.0

    def ready(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        if t - self._last >= self._interval:
            self._last = t
            return True
        return False


# 网络层抖动日志限流（服务端离线时 recvfrom 每帧都会报 10054，直接打会刷爆日志）
_net_err_rl = RateLimit(1.0)
_net_rebuild_rl = RateLimit(3.0)
_oversize_rl = RateLimit(2.0)   # 帧过大/编码失败的诊断日志限流
# 上次成功的编码质量：高熵场景下每帧都从 65 重试再降到 45 = 每帧编两次，白烧 CPU。
# 记住上一帧能用的档位，下一帧直接从它开始；余量充足时慢慢上探恢复画质。
_last_good_q = [0]


def disable_udp_conn_reset(s: socket.socket) -> str:
    """关闭 Windows 的 SIO_UDP_CONNRESET 上报。成功返回 ''，失败返回原因。

    为什么不用 s.ioctl()：CPython 的 socket.ioctl 只放行 SIO_RCVALL /
    SIO_KEEPALIVE_VALS / SIO_LOOPBACK_FAST_PATH 三个码，其它码一律
    OSError("invalid ioctl command ...")。必须直接调 ws2_32.WSAIoctl。
    """
    if not IS_WINDOWS:
        return 'not-windows'
    import ctypes                       # 延迟导入：非 Windows 上 import 本模块不依赖 ctypes.windll
    try:
        ws2 = ctypes.WinDLL('ws2_32', use_last_error=True)
        fn = ws2.WSAIoctl
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_size_t, ctypes.c_uint32,
                       ctypes.c_void_p, ctypes.c_uint32,
                       ctypes.c_void_p, ctypes.c_uint32,
                       ctypes.POINTER(ctypes.c_uint32),
                       ctypes.c_void_p, ctypes.c_void_p]
        inbuf = ctypes.c_uint32(0)          # FALSE = 不再上报
        got = ctypes.c_uint32(0)
        SIO_UDP_CONNRESET = 0x9800000C     # _WSAIOW(IOC_VENDOR, 12)
        rc = fn(ctypes.c_size_t(int(s.fileno())), SIO_UDP_CONNRESET,
                ctypes.byref(inbuf), ctypes.sizeof(inbuf),
                None, 0, ctypes.byref(got), None, None)
        if rc != 0:
            return 'WSAIoctl rc=%d wsa_err=%s' % (rc, ws2.WSAGetLastError())
        return ''
    except Exception as e:
        return '%s: %s' % (type(e).__name__, e)


class Logger:
    """线程安全的日志器：控制台(可写时) + 文件兜底(带大小轮转)。"""

    def __init__(self, path: Optional[str] = None, max_bytes: int = 2 * 1024 * 1024,
                 echo: bool = True):
        self._path = path
        self._max_bytes = int(max_bytes)
        self._echo = echo
        self._lock = threading.Lock()
        self._fh = None
        self._file_disabled = False
        self._stream_warned = False
        self._write_count = 0

    # ---- 配置 ----
    def set_path(self, path: Optional[str], max_bytes: Optional[int] = None) -> None:
        with self._lock:
            self._close_locked()
            self._path = path
            if max_bytes:
                self._max_bytes = int(max_bytes)
            self._file_disabled = False

    # ---- 内部 ----
    @staticmethod
    def _stream_ok(stream) -> bool:
        try:
            return stream is not None and not stream.closed and stream.writable()
        except Exception:
            return False

    def _close_locked(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None

    def _open_locked(self):
        if self._file_disabled or not self._path:
            return None
        if self._fh is not None:
            return self._fh
        try:
            d = os.path.dirname(self._path)
            if d and not os.path.isdir(d):
                os.makedirs(d, exist_ok=True)
            self._fh = open(self._path, 'a', encoding='utf-8', buffering=1)
        except OSError as e:
            self._file_disabled = True
            self._fh = None
            # 文件打不开也不能让主循环死掉，只在控制台说一次
            if self._echo and self._stream_ok(sys.stderr):
                try:
                    sys.stderr.write('[Logger] 无法打开日志文件 %s: %s\n' % (self._path, e))
                except Exception:
                    pass
        return self._fh

    def _rotate_locked(self) -> None:
        if not self._path:
            return
        try:
            if os.path.getsize(self._path) <= self._max_bytes:
                return
        except OSError:
            return
        self._close_locked()
        bak = self._path + '.1'
        try:
            if os.path.exists(bak):
                os.remove(bak)
            os.replace(self._path, bak)
        except OSError:
            # 轮转失败（被占用）→ 直接截断，保证不会无限增长
            try:
                os.remove(self._path)
            except OSError:
                self._file_disabled = True

    # ---- 输出 ----
    def write(self, msg: str, level: str = LOG_INFO) -> None:
        line = '[%s][%s] %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), level, msg)
        with self._lock:
            if self._echo:
                stream = sys.stdout if level not in (LOG_WARN, LOG_ERROR) else (
                    sys.stderr if self._stream_ok(sys.stderr) else sys.stdout)
                if self._stream_ok(stream):
                    try:
                        stream.write(line)
                        stream.flush()
                    except Exception:
                        # --noconsole / pythonw：静默退化为仅文件日志
                        self._stream_warned = True
            # 每 64 行才 stat 一次文件大小，避免高频日志把 stat 打成热点
            self._write_count += 1
            if self._write_count >= 64:
                self._write_count = 0
                self._rotate_locked()
            fh = self._open_locked()
            if fh is not None:
                try:
                    fh.write(line)
                except OSError:
                    self._file_disabled = True
                    self._close_locked()

    def close(self) -> None:
        with self._lock:
            self._close_locked()


LOGGER = Logger(None)


def log(msg: str, level: str = LOG_INFO) -> None:
    """全局日志入口（任何位置都可以安全调用，绝不抛异常）。"""
    try:
        LOGGER.write(msg, level)
    except Exception:
        pass


# ==============================================================================
# 2. 平台适配层（唯一允许出现 Windows 绑定的地方）
# ==============================================================================
def _build_win32_structs(ctypes_mod: Any = None) -> Dict[str, Any]:
    """构造 INPUT / MOUSEINPUT 的规范 union 布局。

    与 DLL 解耦是刻意的：这段布局可以在任何平台上被单测验证 sizeof / 字段偏移，
    不需要真的加载 user32.dll（Windows 专属逻辑不再只能靠"上线才知道对不对"）。
    """
    if ctypes_mod is None:
        import ctypes as ctypes_mod
    ctypes = ctypes_mod
    ULONG_PTR = ctypes.c_size_t   # 64 位下等于 8 字节，与 ULONG_PTR 对齐

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [('dx', ctypes.c_int32), ('dy', ctypes.c_int32),
                    ('mouseData', ctypes.c_uint32), ('dwFlags', ctypes.c_uint32),
                    ('time', ctypes.c_uint32), ('dwExtraInfo', ULONG_PTR)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [('wVk', ctypes.c_uint16), ('wScan', ctypes.c_uint16),
                    ('dwFlags', ctypes.c_uint32), ('time', ctypes.c_uint32),
                    ('dwExtraInfo', ULONG_PTR)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [('uMsg', ctypes.c_uint32), ('wParamL', ctypes.c_uint16),
                    ('wParamH', ctypes.c_uint16)]

    class INPUTUNION(ctypes.Union):
        """规范 union 写法：INPUT 的载荷必须按 union 布局，不能直接塞 MOUSEINPUT。"""
        _fields_ = [('mi', MOUSEINPUT), ('ki', KEYBDINPUT), ('hi', HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [('type', ctypes.c_uint32), ('u', INPUTUNION)]

    # 结构体自检：x64 上 sizeof(INPUT) 必须是 40，否则 SendInput 会解析错位
    input_size = ctypes.sizeof(INPUT)
    if input_size not in (40, 28):   # 40 = x64, 28 = x86
        raise RuntimeError('INPUT 结构体布局异常: sizeof=%d（期望 40/28）' % input_size)
    if ctypes.sizeof(INPUTUNION) != ctypes.sizeof(MOUSEINPUT):
        raise RuntimeError('INPUTUNION 布局异常')

    return dict(ctypes=ctypes, INPUT=INPUT, MOUSEINPUT=MOUSEINPUT,
                KEYBDINPUT=KEYBDINPUT, HARDWAREINPUT=HARDWAREINPUT,
                INPUTUNION=INPUTUNION, input_size=input_size)


def _build_win32_bindings() -> Any:
    """只在 Windows 上调用；返回结构体 + 全部 Win32 函数指针。"""
    import ctypes

    structs = _build_win32_structs(ctypes)
    INPUT = structs['INPUT']

    user32 = ctypes.WinDLL('user32', use_last_error=True)
    shell32 = ctypes.WinDLL('shell32', use_last_error=True)
    winmm = ctypes.WinDLL('winmm', use_last_error=True)
    try:
        shcore = ctypes.WinDLL('shcore', use_last_error=True)
    except OSError:
        shcore = None

    user32.SendInput.restype = ctypes.c_uint
    user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetKeyState.restype = ctypes.c_short
    user32.GetKeyState.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    shell32.IsUserAnAdmin.restype = ctypes.c_int
    shell32.IsUserAnAdmin.argtypes = []
    ssh = shell32.ShellExecuteW
    ssh.restype = ctypes.c_size_t
    ssh.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p,
                    ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_int]
    winmm.timeBeginPeriod.restype = ctypes.c_uint
    winmm.timeBeginPeriod.argtypes = [ctypes.c_uint]
    winmm.timeEndPeriod.restype = ctypes.c_uint
    winmm.timeEndPeriod.argtypes = [ctypes.c_uint]
    if shcore is not None:
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]

    kernel32 = None
    try:
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.CreateWaitableTimerExW.restype = ctypes.c_void_p
        k32.CreateWaitableTimerExW.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
        k32.SetWaitableTimer.restype = ctypes.c_int
        k32.SetWaitableTimer.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64),
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        k32.WaitForSingleObject.restype = ctypes.c_uint32
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.CloseHandle.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32 = k32
    except (OSError, AttributeError):
        kernel32 = None

    out = dict(structs)
    out.update(user32=user32, shell32=shell32, winmm=winmm, shcore=shcore, kernel32=kernel32)
    return out


class BasePlatform:
    """非 Windows / 测试替身共用的空实现。所有方法都不得抛异常。"""

    name = 'generic'
    is_windows = False
    can_inject = False

    def init(self) -> None: pass
    def ensure_admin(self) -> bool: return False
    def begin_timer(self, ms: int = 1) -> bool: return False
    def end_timer(self) -> None: pass
    def sleep_precise(self, seconds: float) -> None:
        if seconds > 0.0:
            time.sleep(seconds)
    def shutdown(self) -> None: pass
    def get_async_key_state(self, vk: int) -> bool: return False
    def get_key_toggle_state(self, vk: int) -> bool: return False
    def send_input_mouse(self, dx: int, dy: int) -> bool: return False
    def get_screen_size(self) -> Tuple[int, int]: return (1920, 1080)
    def get_cursor_pos(self) -> Tuple[int, int]: return (0, 0)


class GenericPlatform(BasePlatform):
    name = 'generic(非 Windows)'


class MockPlatform(BasePlatform):
    """测试用打桩平台。"""
    name = 'mock'
    def __init__(self):
        self.mouse_moves = []
        self.keys_down = set()
        self.keys_toggled = set()
        self.screen_size = (2560, 1440)
    def send_input_mouse(self, dx: int, dy: int) -> bool:
        self.mouse_moves.append((dx, dy))
        return True
    def get_async_key_state(self, vk: int) -> bool:
        return vk in self.keys_down
    def press_key(self, vk: int) -> None:
        self.keys_down.add(vk)
    def release_key(self, vk: int) -> None:
        self.keys_down.discard(vk)


class WindowsPlatform(BasePlatform):
    name = 'windows'
    is_windows = True
    can_inject = True

    MOUSEEVENTF_MOVE = 0x0001

    def __init__(self) -> None:
        self._b = None
        self._timer_on = False
        self._dpi_done = False
        self._drop_count = 0
        self._drop_rl = RateLimit(2.0)
        self._wait_timer = None
        self._wait_timer_failed = False

    # ---- 初始化 ----
    def init(self) -> None:
        if self._b is not None:
            return
        self._b = _build_win32_bindings()
        self._apply_dpi_awareness()

    def _apply_dpi_awareness(self) -> None:
        b = self._b
        if b is None or self._dpi_done:
            return
        ctypes = b['ctypes']
        try:
            if b['shcore'] is not None:
                hr = b['shcore'].SetProcessDpiAwareness(2)   # PER_MONITOR_AWARE_V2
                if hr == 0:
                    self._dpi_done = True
                    log('[Platform] DPI 感知 = Per-Monitor V2')
                    return
                log('[Platform] SetProcessDpiAwareness(2) 返回 HRESULT=0x%08X，降级 System DPI Aware' % (hr & 0xFFFFFFFF), LOG_WARN)
        except OSError as e:
            log('[Platform] SetProcessDpiAwareness 调用失败: %s' % e, LOG_WARN)
        try:
            ok = b['user32'].SetProcessDPIAware()
            self._dpi_done = True
            log('[Platform] DPI 感知 = System DPI Aware (%s)' % ('ok' if ok else 'fail'), LOG_INFO)
        except OSError as e:
            log('[Platform] SetProcessDPIAware 调用失败: %s' % e, LOG_WARN)

    def ensure_admin(self) -> bool:
        """非管理员时以 runas 重启自己。返回 True 表示已是管理员（无需重启）。"""
        if self._b is None:
            self.init()
        b = self._b
        try:
            if b['shell32'].IsUserAnAdmin():
                return True
        except OSError as e:
            log('[Platform] IsUserAnAdmin 调用失败，跳过提权检查: %s' % e, LOG_WARN)
            return True
        argv = ' '.join('"%s"' % a if ' ' in a else a for a in sys.argv)
        try:
            rc = b['shell32'].ShellExecuteW(None, 'runas', sys.executable, argv, None, 1)
        except OSError as e:
            log('[Platform] 提权请求失败（继续以普通权限运行）: %s' % e, LOG_WARN)
            return True
        if rc <= 32:
            log('[Platform] 提权被拒绝或失败 (rc=%d)，继续以普通权限运行；'
                '拦截式鼠标驱动可能无效。' % rc, LOG_WARN)
            return True
        log('[Platform] 已请求管理员权限，父进程退出。')
        return False

    # ---- 时钟精度 ----
    def begin_timer(self, ms: int = 1) -> bool:
        if self._b is None:
            self.init()
        if self._timer_on:
            return True
        try:
            rc = self._b['winmm'].timeBeginPeriod(int(ms))
        except OSError as e:
            log('[Platform] timeBeginPeriod 失败: %s（实际帧率会被锁在 ~64Hz）' % e, LOG_WARN)
            return False
        self._timer_on = (rc == 0)
        if self._timer_on:
            log('[Platform] timeBeginPeriod(1) OK → 系统时钟精度 1ms')
        else:
            log('[Platform] timeBeginPeriod 返回 %d，帧率可能受限' % rc, LOG_WARN)
        return self._timer_on

    def end_timer(self) -> None:
        if not self._timer_on or self._b is None:
            return
        try:
            self._b['winmm'].timeEndPeriod(1)
        except OSError as e:
            log('[Platform] timeEndPeriod 失败: %s' % e, LOG_WARN)
        self._timer_on = False

    def sleep_precise(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        if self._b is None:
            self.init()
        b = self._b
        if b is None:
            if seconds > 0.0015:
                time.sleep(seconds - 0.001)
            return
        k32 = b.get('kernel32')
        if k32 is not None and not self._wait_timer_failed:
            ctypes = b['ctypes']
            try:
                if self._wait_timer is None:
                    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION (0x2), TIMER_ALL_ACCESS (0x1F0003)
                    h = k32.CreateWaitableTimerExW(None, None, 0x00000002, 0x001F0003)
                    if not h:
                        self._wait_timer_failed = True
                    else:
                        self._wait_timer = h
                if self._wait_timer:
                    # 负值表示相对时间，单位 100ns
                    due = ctypes.c_int64(-max(1, int(seconds * 10_000_000)))
                    if k32.SetWaitableTimer(self._wait_timer, ctypes.byref(due), 0, None, None, 0):
                        k32.WaitForSingleObject(self._wait_timer, 0xFFFFFFFF)
                        return
            except OSError:
                self._wait_timer_failed = True
        if seconds > 0.0015:
            time.sleep(seconds - 0.001)

    def shutdown(self) -> None:
        if self._wait_timer is not None and self._b is not None:
            k32 = self._b.get('kernel32')
            if k32 is not None:
                try:
                    k32.CloseHandle(self._wait_timer)
                except OSError:
                    pass
            self._wait_timer = None
        self.end_timer()

    # ---- 按键 ----
    def get_async_key_state(self, vk: int) -> bool:
        if self._b is None:
            return False
        try:
            return bool(self._b['user32'].GetAsyncKeyState(int(vk)) & 0x8000)
        except OSError:
            return False

    def get_key_toggle_state(self, vk: int) -> bool:
        if self._b is None:
            return False
        try:
            return bool(self._b['user32'].GetKeyState(int(vk)) & 0x0001)
        except OSError:
            return False

    # ---- 鼠标注入 ----
    def send_input_mouse(self, dx: int, dy: int) -> bool:
        if self._b is None:
            self.init()
        b = self._b
        ctypes = b['ctypes']
        inp = b['INPUT']()
        inp.type = 0                                  # INPUT_MOUSE
        inp.u.mi = b['MOUSEINPUT'](int(dx), int(dy), 0, self.MOUSEEVENTF_MOVE, 0, 0)
        n = b['user32'].SendInput(1, ctypes.byref(inp), b['input_size'])
        if n != 1:
            self._drop_count += 1
            if self._drop_rl.ready():
                log('[SendInput] 注入被系统丢弃（累计 %d 次, GetLastError=%d）。'
                    '高完整性窗口抢焦点时会静默丢弃输入，属预期行为。'
                    % (self._drop_count, ctypes.get_last_error()), LOG_WARN)
            return False
        return True

    # ---- 屏幕 ----
    def get_screen_size(self) -> Tuple[int, int]:
        if self._b is None:
            self.init()
        try:
            w = int(self._b['user32'].GetSystemMetrics(0))
            h = int(self._b['user32'].GetSystemMetrics(1))
            if w > 0 and h > 0:
                return (w, h)
        except OSError as e:
            log('[Platform] GetSystemMetrics 失败: %s' % e, LOG_WARN)
        return (1920, 1080)


_PLATFORM: Optional[BasePlatform] = None


def get_platform() -> BasePlatform:
    global _PLATFORM
    if _PLATFORM is None:
        _PLATFORM = WindowsPlatform() if IS_WINDOWS else GenericPlatform()
    return _PLATFORM


def set_platform(p: BasePlatform) -> None:
    """测试注入用。"""
    global _PLATFORM
    _PLATFORM = p


# ==============================================================================
