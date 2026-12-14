from __future__ import annotations
import os, sys, time, struct, math, socket, threading, gc, json, configparser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from abc import ABC, abstractmethod
from common import log, LOG_DEBUG, LOG_INFO, BasePlatform, get_platform
# 12. 压枪控制器（下压永久禁用，保留类与配置键）
# ==============================================================================
class RecoilController:
    """压枪下压已禁用：update() 恒返回 0，永远不产生任何下压位移。

    保留类和 recoil_* 配置键只为兼容旧 config.ini，后续要恢复功能时在这里实现即可。
    """

    enabled = False

    def __init__(self, cfg: Any = None):
        self.cfg = cfg

    def update(self, left_mouse_held: bool = False, ads_active: bool = False) -> int:
        return 0

    def close(self) -> None:
        pass


# ==============================================================================
# 13. 按键轮询（F2/F3/F4/F5 的底座，可用假平台单测）
# ==============================================================================
class KeyPoller:
    """轮询 GetAsyncKeyState，把"按下沿"变成一次性事件。"""

    def __init__(self, platform: Optional[BasePlatform] = None,
                 keys: Sequence[int] = (), interval: float = 0.02):
        self._p = platform or get_platform()
        self._interval = float(interval)
        self._keys: List[int] = []
        self._events: Dict[int, bool] = {}
        self._state: Dict[int, bool] = {}
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.set_keys(keys)

    def set_keys(self, keys: Sequence[int]) -> None:
        with self._lock:
            for vk in keys:
                vk = int(vk)
                if vk not in self._keys:
                    self._keys.append(vk)
                self._events.setdefault(vk, False)
                self._state.setdefault(vk, False)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name='KeyPoller')
        self._thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        self._stop_evt.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout)
        self._thread = None

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            with self._lock:
                keys = tuple(self._keys)
            for vk in keys:
                pressed = self._p.get_async_key_state(vk)
                if pressed and not self._state.get(vk, False):
                    with self._lock:
                        self._events[vk] = True
                self._state[vk] = pressed
            self._stop_evt.wait(self._interval)

    def triggered(self, vk: int) -> bool:
        with self._lock:
            if self._events.get(int(vk), False):
                self._events[int(vk)] = False
                return True
        return False


def resolve_aim_key_on_reload(ini_ref: Optional[str], override: Optional[str],
                              ini_value: Optional[str]) -> Tuple[Optional[str], Optional[str], str, str]:
    """F4 热重载时决定瞄准键的最终取值。

    旧版问题：F5 在运行期把 hotkey_aim 切到左键，F4 热重载又把 ini 里的右键读回来，
    而且没有任何提示，表现为"F5 突然失效"。

    规则（优先级从高到低）：
      1. ini 里的值变了（用户真的去改了文件）→ 以 ini 为准，清掉运行期覆盖；
      2. 否则如果存在 F5 运行期覆盖 → 保留覆盖，不被 ini 旧值盖回去；
      3. 都没有 → 用 ini 值。

    返回 (新的 ini 基线, 新的覆盖值, 最终生效的瞄准键, 原因)
    """
    if ini_value is not None and ini_value != ini_ref:
        return ini_value, None, ini_value, 'ini_changed'
    if override:
        return ini_ref, override, override, 'keep_override'
    return ini_ref, None, (ini_value if ini_value is not None else ini_ref), 'none'


# ==============================================================================
