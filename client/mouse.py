from __future__ import annotations
import os, sys, time, struct, math, socket, threading, gc, json, configparser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from abc import ABC, abstractmethod
from common import get_platform, log, LOG_INFO, LOG_WARN, LOG_ERROR, APP_DIR, RateLimit, BasePlatform
# 3. 鼠标移动抽象层
# ==============================================================================
class MouseMover(ABC):
    name = 'mover'
    _rem_x: float = 0.0
    _rem_y: float = 0.0
    _last_step: Tuple[int, int] = (0, 0)

    def _quantize(self, dx: float, dy: float) -> Tuple[int, int]:
        """亚像素小数残差累积：避免 <1px 的近距离微调被 int() 直接截断成 0。"""
        lock = getattr(self, '_rem_lock', None)
        if lock is None:
            lock = threading.Lock()
            self._rem_lock = lock
        with lock:
            rem_x = float(getattr(self, '_rem_x', 0.0)) + float(dx)
            rem_y = float(getattr(self, '_rem_y', 0.0)) + float(dy)
            step_x = int(round(rem_x))
            step_y = int(round(rem_y))
            rem_x -= step_x
            rem_y -= step_y
            if rem_x > 1.0:
                rem_x = 1.0
            elif rem_x < -1.0:
                rem_x = -1.0
            if rem_y > 1.0:
                rem_y = 1.0
            elif rem_y < -1.0:
                rem_y = -1.0
            self._rem_x = rem_x
            self._rem_y = rem_y
            self._last_step = (step_x, step_y)
            return step_x, step_y

    @abstractmethod
    def move(self, dx: float, dy: float) -> bool: ...

    def reset(self) -> None:
        lock = getattr(self, '_rem_lock', None)
        if lock is not None:
            with lock:
                self._rem_x = 0.0
                self._rem_y = 0.0
                self._last_step = (0, 0)
        else:
            self._rem_x = 0.0
            self._rem_y = 0.0
            self._last_step = (0, 0)

    def close(self) -> None: pass


class SendInputMover(MouseMover):
    """SendInput 软注入：兼容性最好，但高完整性窗口会丢事件。"""

    name = 'SendInput'

    def __init__(self, platform: Optional[BasePlatform] = None):
        self._p = platform or get_platform()
        self._rem_lock = threading.Lock()
        self._rem_x = 0.0
        self._rem_y = 0.0
        if not self._p.is_windows:
            log('[MouseMover] SendInput 后端在非 Windows 平台上为空实现（仅用于单测/调试）', LOG_WARN)
        else:
            log('[MouseMover] SendInput 模式已初始化')

    def move(self, dx: float, dy: float) -> bool:
        step_x, step_y = self._quantize(dx, dy)
        if step_x == 0 and step_y == 0:
            return True
        return self._p.send_input_mouse(step_x, step_y)


class GhubMover(MouseMover):
    """罗技 G HUB 驱动级注入：调用官方驱动，绕过 Windows 消息队列，键盘零延迟。"""
    name = 'Logitech G HUB'

    def __init__(self, dll_path: Optional[str] = None):
        import ctypes
        if dll_path is None:
            dll_path = os.path.join(APP_DIR, 'ghub_mouse.dll')
        if not os.path.exists(dll_path):
            raise FileNotFoundError('未找到 ghub_mouse.dll（%s）' % dll_path)

        try:
            self._dll = ctypes.CDLL(dll_path)
        except OSError as e:
            raise RuntimeError('ghub_mouse.dll 加载失败: %s' % e)

        self._dll.mouse_open.restype = ctypes.c_bool
        self._dll.mouse_open.argtypes = []
        self._dll.moveR.restype = None
        self._dll.moveR.argtypes = [ctypes.c_int, ctypes.c_int]
        self._dll.mouse_close.restype = None
        self._dll.mouse_close.argtypes = []

        if not self._dll.mouse_open():
            raise RuntimeError('打开罗技驱动失败：请确认 G HUB (2021) 已启动并在后台运行')

        self._lock = threading.Lock()
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._last_step = (0, 0)
        log('[MouseMover] 罗技 G HUB 模式已初始化: %s' % dll_path)

    def reset(self) -> None:
        with self._lock:
            self._rem_x = 0.0
            self._rem_y = 0.0
            self._last_step = (0, 0)

    def move(self, dx: float, dy: float) -> bool:
        if dx == 0.0 and dy == 0.0 and self._rem_x == 0.0 and self._rem_y == 0.0:
            self._last_step = (0, 0)
            return True
        try:
            with self._lock:
                self._rem_x += float(dx)
                self._rem_y += float(dy)
                step_x = int(round(self._rem_x))
                step_y = int(round(self._rem_y))
                self._rem_x -= step_x
                self._rem_y -= step_y
                if self._rem_x > 1.0: self._rem_x = 1.0
                elif self._rem_x < -1.0: self._rem_x = -1.0
                if self._rem_y > 1.0: self._rem_y = 1.0
                elif self._rem_y < -1.0: self._rem_y = -1.0

                self._last_step = (step_x, step_y)
                if step_x != 0 or step_y != 0:
                    self._dll.moveR(step_x, step_y)
            return True
        except Exception as e:
            log('[Ghub] moveR 调用失败: %s' % e, LOG_WARN)
            return False

    def close(self) -> None:
        try:
            with self._lock:
                self._dll.mouse_close()
        except Exception:
            pass


def _make_interception_stroke_struct(ctypes_mod):
    """interception 的鼠标 stroke 布局（128 bit，字段顺序不能改）。"""
    class InterceptionMouseStroke(ctypes_mod.Structure):
        _fields_ = [
            ('state', ctypes_mod.c_ushort),
            ('flags', ctypes_mod.c_ushort),
            ('rolling', ctypes_mod.c_short),
            ('x', ctypes_mod.c_int),
            ('y', ctypes_mod.c_int),
            ('information', ctypes_mod.c_uint),
        ]
    return InterceptionMouseStroke


class InterceptionMover(MouseMover):
    """内核驱动级注入：不会被高完整性窗口丢弃，但需要 interception.dll。"""

    name = 'Interception'

    MOUSE_MOVE_RELATIVE = 0x0000
    MOUSE_LEFT_BUTTON_DOWN = 0x0001
    MOUSE_LEFT_BUTTON_UP = 0x0002
    MOUSE_RIGHT_BUTTON_DOWN = 0x0004
    MOUSE_RIGHT_BUTTON_UP = 0x0008

    def __init__(self, dll_path: Optional[str] = None):
        import ctypes

        if dll_path is None:
            dll_path = os.path.join(APP_DIR, 'interception.dll')
        if not os.path.exists(dll_path):
            raise FileNotFoundError(
                '未找到 interception.dll（%s）。请把与 Python 位数一致的 dll 放到程序目录，'
                '或把 mouse_mode 改回 sendinput。' % dll_path)

        try:
            self._dll = ctypes.CDLL(dll_path)
        except OSError as e:
            raise RuntimeError(
                'interception.dll 加载失败（最常见原因：dll 位数与 Python 不一致，'
                '64 位 Python 必须配 64 位 dll）: %s' % e)

        self._stroke_t = _make_interception_stroke_struct(ctypes)
        self._ctypes = ctypes
        self._lock = threading.Lock()
        self._send_err_rl = RateLimit(2.0)
        self._null_rl = RateLimit(5.0)

        self._dll.interception_create_context.restype = ctypes.c_void_p
        self._dll.interception_create_context.argtypes = []
        self._dll.interception_send.restype = ctypes.c_int
        self._dll.interception_send.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(self._stroke_t), ctypes.c_uint]
        self._dll.interception_destroy_context.restype = None
        self._dll.interception_destroy_context.argtypes = [ctypes.c_void_p]
        self._dll.interception_is_mouse.restype = ctypes.c_int
        self._dll.interception_is_mouse.argtypes = [ctypes.c_int]
        self._dll.interception_is_keyboard.restype = ctypes.c_int
        self._dll.interception_is_keyboard.argtypes = [ctypes.c_int]

        self._ctx = self._dll.interception_create_context()
        if not self._ctx:
            raise RuntimeError(
                'interception_create_context 返回 NULL：驱动未安装 / 未以管理员身份运行 / '
                '与其他拦截式软件冲突。')

        self._device = self._probe_mouse_device()
        log('[MouseMover] Interception 模式已初始化 (device=%d, dll=%s)'
            % (self._device, dll_path))

    def _probe_mouse_device(self) -> int:
        """探测鼠标设备号。探测失败必须 raise——旧版兜底成 1 会把鼠标事件发到键盘设备，
        表现为"完全不动且没有任何报错"，是最难查的故障。"""
        for i in range(1, 21):
            try:
                if self._dll.interception_is_mouse(i):
                    return i
            except OSError as e:
                raise RuntimeError('interception_is_mouse(%d) 调用失败: %s' % (i, e))
        raise RuntimeError(
            'interception 未探测到任何鼠标设备（1..20 全部非鼠标）。'
            '请确认驱动已安装、设备已插好，必要时先运行 interception 的 install-interception.exe。')

    def move(self, dx: float, dy: float) -> bool:
        with self._lock:
            ctx = self._ctx
        if not ctx:
            # 主线程 stop() 已经关掉 context：这里再发就是 use-after-free
            if self._null_rl.ready():
                log('[Interception] context 已关闭，丢弃鼠标事件（程序正在退出）', LOG_WARN)
            return False
        step_x, step_y = self._quantize(dx, dy)
        if step_x == 0 and step_y == 0:
            return True
        stroke = self._stroke_t()
        stroke.state = 0
        stroke.flags = self.MOUSE_MOVE_RELATIVE   # 规范值 0，而非旧版随手写的 0/其它
        stroke.rolling = 0
        stroke.x = step_x
        stroke.y = step_y
        stroke.information = 0
        ret = self._dll.interception_send(ctx, self._device, self._ctypes.byref(stroke), 1)
        if ret != 1:
            if self._send_err_rl.ready():
                log('[Interception] interception_send 返回 %d（期望 1），驱动可能被卸载' % ret, LOG_WARN)
            return False
        return True

    def close(self) -> None:
        with self._lock:
            ctx = self._ctx
            self._ctx = None
        if ctx:
            try:
                self._dll.interception_destroy_context(ctx)
            except OSError as e:
                log('[Interception] destroy_context 失败: %s' % e, LOG_WARN)


class SerialMover(MouseMover):
    """Arduino 硬件鼠标（可选，需要 pyserial）。"""

    name = 'Serial'

    def __init__(self, port: str = 'COM3', baud: int = 115200):
        self._port = port
        self._baud = int(baud)
        self._serial = None
        self._err_rl = RateLimit(2.0)
        if port.lower() == 'auto':
            detected = self._detect_arduino_port()
            if not detected:
                raise RuntimeError('serial_port=auto 但未探测到 Arduino/CH340/CP210x 设备')
            port = detected
        self._open(port, self._baud)

    @staticmethod
    def _detect_arduino_port() -> Optional[str]:
        try:
            from serial.tools import list_ports
        except ImportError:
            log('[Serial] 未安装 pyserial（pip install pyserial），无法自动探测串口', LOG_WARN)
            return None
        for p in list_ports.comports():
            desc = (p.description or '').lower()
            mfg = (p.manufacturer or '').lower()
            if any(k in desc or k in mfg
                   for k in ('arduino', 'ch340', 'ch341', 'cp210', 'usb serial')):
                return p.device
        return None

    def _open(self, port: str, baud: int) -> None:
        try:
            import serial
        except ImportError:
            raise RuntimeError('mouse_mode=serial 但未安装 pyserial（pip install pyserial）')
        try:
            self._serial = serial.Serial(port, baud, timeout=0)
        except Exception as e:
            raise RuntimeError('打开串口 %s@%d 失败: %s' % (port, baud, e))
        log('[Serial] 等待 Arduino 复位...')
        time.sleep(2)
        log('[MouseMover] Serial 模式已初始化: %s @ %dbps' % (port, baud))

    def move(self, dx: float, dy: float) -> bool:
        if not (self._serial and self._serial.is_open):
            if self._err_rl.ready():
                log('[Serial] 串口未就绪，丢弃鼠标事件', LOG_WARN)
            return False
        step_x, step_y = self._quantize(dx, dy)
        if step_x == 0 and step_y == 0:
            return True
        try:
            self._serial.write(('%d,%d\n' % (step_x, step_y)).encode('ascii'))
            return True
        except Exception as e:
            if self._err_rl.ready():
                log('[Serial] 写串口失败: %s' % e, LOG_WARN)
            return False

    def close(self) -> None:
        if self._serial and self._serial.is_open:
            try:
                self._serial.close()
            except Exception as e:
                log('[Serial] 关闭串口失败: %s' % e, LOG_WARN)


def create_mouse_mover(cfg: Any, platform: Optional[BasePlatform] = None) -> MouseMover:
    """按配置创建移动后端。每种后端失败都打印真实原因后再回退（绝不静默）。"""
    mode = str(getattr(cfg, 'mouse_mode', 'sendinput') or 'sendinput').strip().lower()
    plat = platform or get_platform()

    if mode == 'ghub':
        dll = str(getattr(cfg, 'ghub_dll', 'ghub_mouse.dll') or 'ghub_mouse.dll')
        if not os.path.isabs(dll):
            dll = os.path.join(APP_DIR, dll)
        try:
            return GhubMover(dll)
        except Exception as e:
            log('[MouseMover] 罗技驱动初始化失败: %s' % e, LOG_ERROR)
            log('[MouseMover] → 回退 SendInput', LOG_WARN)
        return SendInputMover(plat)

    if mode == 'interception':
        dll = str(getattr(cfg, 'interception_dll', 'interception.dll') or 'interception.dll')
        if not os.path.isabs(dll):
            dll = os.path.join(APP_DIR, dll)
        try:
            return InterceptionMover(dll)
        except (OSError, RuntimeError, AttributeError) as e:
            log('[MouseMover] Interception 初始化失败: %s' % e, LOG_ERROR)
            log('[MouseMover] → 回退 SendInput（高完整性窗口可能丢事件）。'
                '把 mouse_mode 改回 sendinput 可消除此告警。', LOG_WARN)
        return SendInputMover(plat)

    if mode == 'serial':
        try:
            return SerialMover(str(getattr(cfg, 'serial_port', 'COM3')),
                               int(getattr(cfg, 'serial_baud', 115200)))
        except (RuntimeError, ValueError) as e:
            log('[MouseMover] Serial 初始化失败: %s' % e, LOG_ERROR)
            log('[MouseMover] → 回退 SendInput', LOG_WARN)
        return SendInputMover(plat)

    if mode != 'sendinput':
        log('[MouseMover] 未知的 mouse_mode=%r，按 sendinput 处理' % mode, LOG_WARN)
    return SendInputMover(plat)


# ==============================================================================
