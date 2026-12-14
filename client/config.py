from __future__ import annotations
import os, sys, time, struct, math, socket, threading, gc, json, configparser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from abc import ABC, abstractmethod
from common import log, LOG_INFO, LOG_WARN, LOG_ERROR, VK_MAP, CONFIG_PATH, UDP_RECV_TIMEOUT, VK_RIGHT_MOUSE, MAX_PAYLOAD, JPEG_QUALITY, JPEG_QUALITY_FALLBACK
# 4. 配置
# ==============================================================================
# (属性名, 段名, 键名, 类型) — 单表驱动，保证 ini 里每一项都真的被读取
_FIELD_SPEC: List[Tuple[str, str, str, str]] = [
    ('server_ip',              'Network',    'server_ip',              'str'),
    ('server_port',            'Network',    'server_port',            'int'),
    ('protocol',               'Network',    'protocol',               'lower'),
    ('transport',              'Network',    'transport',              'lower'),
    ('cmd_channel',            'Network',    'cmd_channel',            'lower'),
    ('cmd_ack_timeout',        'Network',    'cmd_ack_timeout',        'float'),

    ('detect_w',               'Detection',  'detect_width',           'int'),
    ('detect_h',               'Detection',  'detect_height',          'int'),
    ('circle_capture',         'Detection',  'circle_capture',         'bool'),
    ('capture_fps',            'Detection',  'capture_fps',            'int'),
    ('capture_only_while_aiming', 'Detection', 'capture_only_while_aiming', 'bool'),
    ('capture_backend',        'Detection',  'capture_backend',        'lower'),

    ('sensitivity',            'Mouse',      'mouse_sensitivity',      'float'),
    ('fov_w',                  'Mouse',      'mouse_fov_width',        'float'),
    ('fov_outer_mult',         'Mouse',      'mouse_fov_outer_mult',   'float'),
    ('fov_h',                  'Mouse',      'mouse_fov_height',       'float'),
    ('lock_target',            'Mouse',      'mouse_lock_target',      'bool'),
    ('auto_aim',               'Mouse',      'mouse_auto_aim',         'bool'),
    ('ads_speed_multiplier',   'Mouse',      'ads_speed_multiplier',   'float'),

    ('body_y_offset',          'Aim',        'body_y_offset',          'float'),
    ('deadzone',               'Aim',        'deadzone',               'int'),
    ('max_move',               'Aim',        'max_move',               'int'),
    ('lock_max_lost_frames',   'Aim',        'lock_max_lost_frames',   'int'),
    ('lock_assoc_radius',      'Aim',        'lock_assoc_radius',      'float'),

    ('ai_conf',                'AI',         'ai_conf',                'float'),

    ('hotkey_aim',             'Hotkeys',    'hotkey_aim',             'str'),
    ('hotkey_exit',            'Hotkeys',    'hotkey_exit',            'str'),
    ('hotkey_pause',           'Hotkeys',    'hotkey_pause',           'str'),
    ('hotkey_reload',          'Hotkeys',    'hotkey_reload',          'str'),
    ('hotkey_aim_switch',      'Hotkeys',    'hotkey_aim_switch',      'str'),

    ('predict_enabled',        'Prediction', 'predict_enabled',        'bool'),
    ('leaky_pi_enabled',       'Prediction', 'leaky_pi_enabled',       'bool'),
    ('leaky_pi_ki',            'Prediction', 'leaky_pi_ki',            'float'),
    ('leaky_pi_decay',         'Prediction', 'leaky_pi_decay',         'float'),
    ('leaky_pi_max',           'Prediction', 'leaky_pi_max',           'float'),
    ('mouse_mode',             'Mouse Mode', 'mouse_mode',             'lower'),
    ('ghub_dll',               'Mouse Mode', 'ghub_dll',               'str'),
    ('serial_port',            'Mouse Mode', 'serial_port',            'str'),
    ('serial_baud',            'Mouse Mode', 'serial_baud',            'int'),
    ('interception_dll',       'Mouse Mode', 'interception_dll',       'str'),

    ('recoil_control',         'Recoil',     'recoil_control',         'bool'),
    ('recoil_strength',        'Recoil',     'recoil_strength',        'int'),
    ('recoil_delay',           'Recoil',     'recoil_delay',           'int'),
    ('recoil_trigger',         'Recoil',     'recoil_trigger',         'str'),
    ('recoil_hipfire_strength', 'Recoil',    'recoil_hipfire_strength', 'int'),
    ('recoil_hipfire_delay',   'Recoil',     'recoil_hipfire_delay',   'int'),

    ('finetune_enabled',       'Fine-tune',  'finetune_enabled',       'bool'),
    ('finetune_key',           'Fine-tune',  'finetune_key',           'str'),
    ('finetune_multiplier',    'Fine-tune',  'finetune_multiplier',    'float'),

    ('anti_detect_jitter',     'Anti-Detect', 'anti_detect_jitter',    'float'),

    ('jpeg_quality',           'Diagnostics', 'jpeg_quality',          'int'),
    ('jpeg_quality_fallback',  'Diagnostics', 'jpeg_quality_fallback', 'int'),
    ('max_payload',            'Diagnostics', 'max_payload',           'int'),
    ('udp_recv_timeout',       'Diagnostics', 'udp_recv_timeout',      'float'),
    ('net_fail_reconnect',     'Diagnostics', 'net_fail_reconnect',    'int'),
    ('log_max_kb',             'Diagnostics', 'log_max_kb',            'int'),
    ('gc_disable',             'Diagnostics', 'gc_disable',            'bool'),

    ('pipeline_mode',          'Pipeline',    'pipeline_mode',         'lower'),
    ('control_hz',             'Pipeline',    'control_hz',            'int'),
    ('e_core_affinity',        'Pipeline',    'e_core_affinity',       'bool'),
    ('kalman_enabled',         'Pipeline',    'kalman_enabled',        'bool'),
    ('kalman_measurement_noise', 'Pipeline',  'kalman_measurement_noise', 'float'),
    ('speed_curve_enabled',    'Pipeline',    'speed_curve_enabled',   'bool'),
    ('hysteresis_px',          'Pipeline',    'hysteresis_px',         'float'),
    ('snap_radius',            'Pipeline',    'snap_radius',           'float'),
    ('snap_boost',             'Pipeline',    'snap_boost',            'float'),
    ('curve_near_radius',      'Pipeline',    'curve_near_radius',     'float'),
    ('curve_far_radius',       'Pipeline',    'curve_far_radius',      'float'),
    ('curve_min_mult',         'Pipeline',    'curve_min_mult',        'float'),
    ('curve_max_mult',         'Pipeline',    'curve_max_mult',        'float'),
    ('curve_exponent',         'Pipeline',    'curve_exponent',        'float'),
    ('speed_comp_lead_ms',     'Pipeline',    'speed_comp_lead_ms',    'float'),
    ('zero_cross_damp_factor', 'Pipeline',    'zero_cross_damp_factor','float'),
    ('soft_ramp_px',           'Aim',         'soft_ramp_px',          'float'),
    ('posture_aware_enabled',  'Aim',         'posture_aware_enabled', 'bool'),
    ('speed_comp_enabled',     'Pipeline',    'speed_comp_enabled',    'bool'),
    ('speed_comp_strength',    'Pipeline',    'speed_comp_strength',   'float'),
    ('zero_cross_damp',        'Pipeline',    'zero_cross_damp',       'bool'),

    # ---- 游戏 7类别 IFF + 混血跟枪扩展项（全支持 F4 热重载）----
    ('e_core_mask',            'Pipeline',    'e_core_mask',           'int'),
    ('hybrid_aim_enabled',     'Pipeline',    'hybrid_aim_enabled',    'bool'),
    ('allow_classes',          'Aim',         'allow_classes',         'str'),
    ('ignore_classes',         'Aim',         'ignore_classes',        'str'),
    ('suppress_near_ally',     'Aim',         'suppress_near_ally',    'bool'),
    ('merge_head_body',        'Aim',         'merge_head_body',       'bool'),
    ('prefer_head',            'Aim',         'prefer_head',           'bool'),
    ('head_y_offset',          'Aim',         'head_y_offset',         'float'),
    ('stable_frames',          'Aim',         'stable_frames',         'int'),
    ('size_ratio',             'Aim',         'size_ratio',            'float'),
    ('micro_slice_ticks',      'Pipeline',    'micro_slice_ticks',     'int'),
    ('motion_comp_enabled',    'Pipeline',    'motion_comp_enabled',   'bool'),
    ('motion_comp_px_per_count', 'Pipeline',  'motion_comp_px_per_count', 'float'),
    ('action_suppress_enabled','Pipeline',    'action_suppress_enabled','bool'),
    ('weapon_swap_suppress_ms','Pipeline',    'weapon_swap_suppress_ms','float'),
    ('grenade_suppress_ms',    'Pipeline',    'grenade_suppress_ms',   'float'),
]

# 不能热更新的字段（改动需重启）：采集分辨率 / 帧率 / 后端 / 服务端地址 / 鼠标后端
COLD_FIELDS = frozenset([
    'detect_w', 'detect_h', 'capture_fps', 'capture_backend',
    'capture_only_while_aiming', 'pipeline_mode', 'control_hz',
    'e_core_affinity', 'e_core_mask',
    'server_ip', 'server_port', 'protocol', 'transport',
    'mouse_mode', 'ghub_dll', 'serial_port', 'serial_baud', 'interception_dll',
])

_TRUE = frozenset(['1', 'yes', 'true', 'on', 'y', 't'])
_FALSE = frozenset(['0', 'no', 'false', 'off', 'n', 'f'])

# 数值安全区间：越界会被夹回并告警，避免 ini 写错直接让瞄准飞出
_RANGES = {
    'server_port': (1, 65535),
    'detect_w': (64, 4096), 'detect_h': (64, 4096),
    'capture_fps': (10, 500),
    'sensitivity': (0.05, 10.0),
    'ads_speed_multiplier': (0.1, 5.0),
    'finetune_multiplier': (0.05, 2.0),
    'body_y_offset': (-1.0, 1.0),
    'deadzone': (0, 200), 'max_move': (1, 500),
    'lock_max_lost_frames': (1, 200), 'lock_assoc_radius': (10.0, 800.0),
    'ai_conf': (0.01, 0.99),
    'cmd_ack_timeout': (0.05, 3.0),
    'jpeg_quality': (10, 100), 'jpeg_quality_fallback': (10, 100),
    'max_payload': (1024, 65000),
    'udp_recv_timeout': (0.005, 1.0),
    'net_fail_reconnect': (3, 600),
    'log_max_kb': (64, 65536),
    'anti_detect_jitter': (0.0, 10.0),
    'serial_baud': (1200, 4000000),
    'soft_ramp_px': (0.0, 20.0),
    'speed_comp_strength': (0.0, 0.95),
    'speed_comp_lead_ms': (0.0, 25.0),
    'zero_cross_damp_factor': (0.1, 1.0),
    'snap_radius': (0.0, 40.0),
    'snap_boost': (0.2, 3.0),
    'curve_near_radius': (5.0, 150.0),
    'curve_far_radius': (50.0, 600.0),
    'curve_min_mult': (0.1, 2.0),
    'curve_max_mult': (0.5, 4.0),
    'curve_exponent': (0.5, 5.0),
    'head_y_offset': (-0.5, 0.5),
    'stable_frames': (1, 10),
    'size_ratio': (1.1, 4.0),
    'micro_slice_ticks': (1, 8),
    'motion_comp_px_per_count': (0.2, 8.0),
    'weapon_swap_suppress_ms': (0.0, 1000.0),
    'grenade_suppress_ms': (0.0, 1500.0),
}


class Config:
    """单文件配置对象。所有 ini 项都有内置默认值，缺键/写错只会告警不会崩。"""

    def __init__(self, path: Optional[str] = None, autoload: bool = True):
        self._path = path if path is not None else CONFIG_PATH
        self._cold_baseline: Dict[str, Any] = {}

        # ---- Network ----
        self.server_ip = '127.0.0.1'
        self.server_port = 9999
        self.protocol = 'udp'
        self.transport = 'jpeg'
        self.cmd_channel = 'auto'      # auto / tcp / udp
        self.cmd_ack_timeout = 0.4
        # ---- Detection ----
        self.detect_w = 416
        self.detect_h = 416
        self.circle_capture = False    # 保留项（当前版本不参与运算）
        self.capture_fps = 144
        self.capture_only_while_aiming = True
        self.capture_backend = 'bettercam'
        # ---- Mouse ----
        self.sensitivity = 0.85
        self.fov_w = 140.0
        self.fov_outer_mult = 2.5
        self.fov_h = 140.0
        self.lock_target = True
        self.auto_aim = False
        self.ads_speed_multiplier = 1.2
        # ---- Aim ----
        self.body_y_offset = 0.25
        self.deadzone = 12
        self.max_move = 40
        self.lock_max_lost_frames = 15
        self.lock_assoc_radius = 180.0
        # ---- AI ----
        self.ai_conf = 0.50
        # ---- Hotkeys ----
        self.hotkey_aim = 'RightMouseButton'
        self.hotkey_exit = 'F2'
        self.hotkey_pause = 'F3'
        self.hotkey_reload = 'F4'
        self.hotkey_aim_switch = 'F5'
        # ---- Prediction ----
        self.predict_enabled = False
        self.leaky_pi_enabled = True
        self.leaky_pi_ki = 0.015
        self.leaky_pi_decay = 0.82
        self.leaky_pi_max = 8.0
        # ---- Mouse Mode ----
        self.mouse_mode = 'sendinput'
        self.ghub_dll = 'ghub_mouse.dll'
        self.serial_port = 'COM3'
        self.serial_baud = 115200
        self.interception_dll = 'interception.dll'
        # ---- Recoil（功能已禁用，保留键位兼容）----
        self.recoil_control = True
        self.recoil_strength = 2
        self.recoil_delay = 100
        self.recoil_trigger = 'aim_key'
        self.recoil_hipfire_strength = 3
        self.recoil_hipfire_delay = 50
        # ---- Fine-tune ----
        self.finetune_enabled = True
        self.finetune_key = 'CapsLock'
        self.finetune_multiplier = 0.4
        # ---- Anti-Detect（保留键名）----
        self.anti_detect_jitter = 1.0
        # ---- Diagnostics ----
        self.jpeg_quality = JPEG_QUALITY
        self.jpeg_quality_fallback = JPEG_QUALITY_FALLBACK
        self.max_payload = MAX_PAYLOAD
        self.udp_recv_timeout = UDP_RECV_TIMEOUT
        self.net_fail_reconnect = 30
        self.log_max_kb = 2048
        self.gc_disable = True
        # ---- Pipeline / Anti-Lag ----
        self.soft_ramp_px = 2.0
        self.posture_aware_enabled = True
        self.pipeline_mode = 'async'
        self.control_hz = 500
        self.e_core_affinity = True
        self.kalman_enabled = False
        self.kalman_measurement_noise = 35.0
        self.speed_curve_enabled = False
        self.hysteresis_px = 80.0
        self.snap_radius = 4.0
        self.snap_boost = 1.27
        self.curve_near_radius = 36.0
        self.curve_far_radius = 260.0
        self.curve_min_mult = 0.85
        self.curve_max_mult = 1.50
        self.curve_exponent = 1.8
        self.speed_comp_lead_ms = 5.0
        self.zero_cross_damp_factor = 0.65
        self.speed_comp_enabled = True
        self.speed_comp_strength = 0.88
        self.zero_cross_damp = True
        # ---- 游戏混血跟枪与 IFF 扩展参数 ----
        self.e_core_mask = 0x0F00
        self.hybrid_aim_enabled = True
        self.allow_classes = '0,1,3,5,6'
        self.ignore_classes = '2,4'
        self.suppress_near_ally = True
        self.merge_head_body = True
        self.prefer_head = True
        self.head_y_offset = 0.0
        self.stable_frames = 2
        self.size_ratio = 2.8
        self.micro_slice_ticks = 4
        self.motion_comp_enabled = True
        self.motion_comp_px_per_count = 1.0
        self.action_suppress_enabled = True
        self.weapon_swap_suppress_ms = 180.0
        self.grenade_suppress_ms = 350.0

        if autoload:
            self.load()

    # ---- 解析 ----
    @staticmethod
    def _clean(value: str) -> str:
        v = str(value)
        for ch in ('#', ';'):
            idx = v.find(ch)
            if idx >= 0:
                v = v[:idx]
        return v.strip()

    def _convert(self, key: str, raw: str, kind: str) -> Any:
        val = self._clean(raw)
        try:
            if kind == 'str':
                return val
            if kind == 'lower':
                return val.lower()
            if kind == 'int':
                return int(val, 0) if val.lower().startswith(('0x', '0o', '0b')) else int(float(val))     # 容忍 "416.0" 和 "0x0F00"
            if kind == 'float':
                return float(val)
            if kind == 'bool':
                s = val.lower()
                if s in _TRUE:
                    return True
                if s in _FALSE:
                    return False
                raise ValueError('需要布尔值(True/False)，实际为 %r' % raw)
        except (TypeError, ValueError) as e:
            log('[Config] 键 %s 的值非法（%s），保留默认值: %r'
                % (key, e, getattr(self, self._attr_for(key), None)), LOG_WARN)
            return None
        raise ValueError('未知类型 %r' % kind)

    @staticmethod
    def _attr_for(key: str) -> str:
        for attr, _sec, k, _t in _FIELD_SPEC:
            if k == key:
                return attr
        return key

    def _clamp(self, attr: str) -> None:
        rng = _RANGES.get(attr)
        if not rng:
            return
        lo, hi = rng
        cur = getattr(self, attr)
        if not isinstance(cur, (int, float)):
            return
        if cur < lo or cur > hi:
            fixed = lo if cur < lo else hi
            log('[Config] %s=%r 超出安全区间 [%r, %r]，已夹到 %r'
                % (attr, cur, lo, hi, fixed), LOG_WARN)
            setattr(self, attr, type(cur)(fixed))

    # ---- 加载 ----
    def load(self, hot_only: bool = False) -> Dict[str, Any]:
        """读取 ini。

        hot_only=True 时：只更新热字段立即生效，冷字段只把"需重启生效"的差异报出来
        （与 mark_startup() 记录的运行期基线比较）。
        返回 {'raw': {...}, 'deferred': [(attr, running, ini), ...], 'missing': bool}
        """
        result: Dict[str, Any] = {'raw': {}, 'deferred': [], 'missing': False}
        parser = configparser.RawConfigParser()
        try:
            if not os.path.exists(self._path):
                result['missing'] = True
                log('[Config] 未找到 %s，使用内置默认配置' % self._path, LOG_WARN)
                return result
            for enc in ('utf-8', 'gb18030', 'utf-8-sig', 'latin-1'):
                try:
                    read_ok = parser.read(self._path, encoding=enc)
                    if read_ok:
                        break
                except (UnicodeDecodeError, configparser.Error):
                    continue
            if not read_ok:
                result['missing'] = True
                log('[Config] 读取 %s 失败（编码/权限），使用当前配置' % self._path, LOG_WARN)
                return result
        except (configparser.Error, OSError, UnicodeDecodeError) as e:
            result['missing'] = True
            log('[Config] 解析 %s 失败: %s，使用当前配置' % (self._path, e), LOG_ERROR)
            return result

        for attr, section, key, kind in _FIELD_SPEC:
            if not parser.has_option(section, key):
                continue
            raw = parser.get(section, key)
            val = self._convert(key, raw, kind)
            if val is None:
                continue
            result['raw'][attr] = val

        for attr, val in result['raw'].items():
            if hot_only and attr in COLD_FIELDS:
                base = self._cold_baseline.get(attr, getattr(self, attr))
                if base != val:
                    result['deferred'].append((attr, base, val))
                continue
            setattr(self, attr, val)

        for attr, _s, _k, _t in _FIELD_SPEC:
            self._clamp(attr)
        return result

    def mark_startup(self) -> Dict[str, Any]:
        """记录此刻的冷字段基线（供 F4 判断"需重启生效"与真实差异）。"""
        self._cold_baseline = {f: getattr(self, f) for f in COLD_FIELDS}
        return dict(self._cold_baseline)

    # ---- VK 映射 ----
    @property
    def vk_aim(self) -> int: return VK_MAP.get(self.hotkey_aim, VK_RIGHT_MOUSE)
    @property
    def vk_exit(self) -> int: return VK_MAP.get(self.hotkey_exit, 0x71)
    @property
    def vk_pause(self) -> int: return VK_MAP.get(self.hotkey_pause, 0x72)
    @property
    def vk_reload(self) -> int: return VK_MAP.get(self.hotkey_reload, 0x73)
    @property
    def vk_aim_switch(self) -> int: return VK_MAP.get(self.hotkey_aim_switch, 0x74)
    @property
    def vk_finetune(self) -> int: return VK_MAP.get(self.finetune_key, 0x14)


# ==============================================================================
