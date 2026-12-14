from __future__ import annotations
import os, sys, time, struct, socket, threading, gc, traceback, importlib
import importlib.util
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# 内部解耦模块化
import struct as _struct
import udp_pipeline as _udp_pipe
from kalman_servo import KalmanFilter2D as _Kalman2D, SpeedCurve as _SpeedCurve
from ring_buffer_codec import (
    AdaptiveTurboJpegEncoder as _AdaptiveTurboJpegEncoder,
    ReusableFrameBuffer as _ReusableFrameBuffer,
    TurboJpegEncoder as _TurboJpegEncoder,
)
from roi_tracker import HysteresisTargetSelector as _HysteresisSelector
from hybrid_tracker import (
    HybridTargetTracker as _HybridTracker,
    SelfMotionTracker as _SelfMotionTracker,
    filter_and_merge_delta_targets as _filter_and_merge_delta_targets,
)
from speed_comp import (
    SpeedCompensation as _SpeedCompensation,
    effective_y_offset as _effective_y_offset,
    apply_anti_overshoot as _apply_anti_overshoot,
)
from common import (
    log, LOG_DEBUG, LOG_INFO, LOG_WARN, LOG_ERROR, RateLimit,
    IS_WINDOWS, APP_NAME, APP_VERSION, LOG_PATH, LOGGER,
    AIM_KEY_CYCLE, VK_RIGHT_MOUSE, CAPTURE_COLOR,
    BasePlatform, get_platform, disable_udp_conn_reset,
    KP_PURE, KP_PURE_CAP
)
from config import Config
from mouse import MouseMover, create_mouse_mover
from protocol import send_command
from targeting import (
    AimState, TargetLock, fov_gain, resolve_output_geometry, get_screen_size_by_monitor,
    compute_capture_region, ConfigError
)
from hotkey import KeyPoller, resolve_aim_key_on_reload
from network import LinkStats, send_frame_udp, reset_quality_memo

# 调小 GIL 切换阈值（500us），降低高帧率多线程（网络/输入抢锁抖动）
sys.setswitchinterval(0.0005)

_net_rebuild_rl = RateLimit(3.0)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def precheck_dependencies(cfg: Any) -> Tuple[bool, List[str], List[str]]:
    fatal: List[str] = []
    warn: List[str] = []

    missing_core = [m for m in ('numpy', 'cv2') if not _has_module(m)]
    if missing_core:
        fatal.append('缺少必需依赖: %s — pip install numpy opencv-python' % ', '.join(missing_core))

    backends = [m for m in ('rust_fast_capture', 'bettercam', 'dxcam') if _has_module(m)]
    if not backends:
        fatal.append('缺少采集后端 — 需要 rust_fast_capture、bettercam 或 dxcam')
    else:
        want = str(getattr(cfg, 'capture_backend', 'rust') or 'rust').lower()
        want_mod = 'rust_fast_capture' if want == 'rust' else want
        if want_mod not in backends:
            fallback_name = 'rust' if backends[0] == 'rust_fast_capture' else backends[0]
            warn.append('capture_backend=%s 未安装，将自动改用 %s' % (want, fallback_name))

    if not _has_module('screeninfo'):
        warn.append('未安装 screeninfo — 降级用 GetSystemMetrics 取主屏尺寸')

    if str(getattr(cfg, 'mouse_mode', '')).lower() == 'serial' and not _has_module('serial'):
        warn.append('mouse_mode=serial 但未安装 pyserial — 将回退 SendInput')

    return (len(fatal) == 0), fatal, warn


class Client:
    def __init__(self, cfg: Config, platform: Optional[BasePlatform] = None):
        self.cfg = cfg
        self.platform = platform or get_platform()
        self.paused = False
        self.connected = False

        self.aim = AimState()
        self.lock = TargetLock(cfg.lock_max_lost_frames, cfg.lock_assoc_radius)
        self.stats = LinkStats()

        self._stop_evt = threading.Event()
        self._resume_evt = threading.Event()
        self._resume_evt.set()
        self._thread: Optional[threading.Thread] = None
        self._camera = None
        self._cam_lock = threading.Lock()
        self._cam_on = False
        self._cam_region = None
        self._cam_fps = 144
        self._sock = None
        self._sock_lock = threading.Lock()
        self._mover: Optional[MouseMover] = None
        self._encoder_core: Optional[Any] = None
        self._cfg_rev = 0
        self._seq = 0
        self._running = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._mover = create_mouse_mover(self.cfg, self.platform)
        self.cfg.mark_startup()
        self._running = True
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_supervisor, daemon=True, name='ClientLoop')
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._running = False
        self._stop_evt.set()
        self._resume_evt.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout)
            if t.is_alive():
                log('[Client] 采集线程 %.1fs 内未退出，强制收尾' % timeout, LOG_WARN)
        self._thread = None
        self._stop_camera()
        self._close_socket()
        if self._mover is not None:
            try:
                self._mover.close()
            except Exception as e:
                log('[Client] 关闭移动后端失败: %s' % e, LOG_WARN)
            self._mover = None
        self.connected = False

    def set_paused(self, value: bool) -> None:
        self.paused = bool(value)

    def detach_target(self) -> None:
        self.lock.reset()
        self.aim.reset()
        if self._mover is not None:
            self._mover.reset()

    def _stop_camera(self) -> None:
        with self._cam_lock:
            cam = self._camera
            self._camera = None
            self._cam_on = False
        if cam is not None:
            try:
                cam.release() if hasattr(cam, 'release') else cam.stop()
                log('[Capture] 采集已暂停')
            except Exception as e:
                log('[Capture] camera.stop() 异常: %s' % e, LOG_WARN)

    def _cam_suspend(self, camera: Any, reason: str = '') -> None:
        if not self._cam_on:
            return
        try:
            camera.stop()
            self._cam_on = False
            log('[Capture] 采集挂起（%s）' % (reason or 'idle'), LOG_DEBUG)
        except Exception as e:
            log('[Capture] 挂起采集失败: %s' % e, LOG_WARN)

    def _cam_resume(self, camera: Any) -> None:
        if self._cam_on:
            return
        try:
            camera.start(region=self._cam_region, target_fps=self._cam_fps)
            self._cam_on = True
            log('[Capture] 采集已恢复（%s @ %dHz）' % (self._cam_region, self._cam_fps), LOG_DEBUG)
        except Exception as e:
            log('[Capture] 恢复采集失败: %s' % e, LOG_ERROR)
            raise

    def _close_socket(self) -> None:
        with self._sock_lock:
            s = self._sock
            self._sock = None
        if s is not None:
            try:
                s.close()
            except OSError as e:
                log('[Net] socket 关闭时异常: %s' % e, LOG_DEBUG)

    def _open_socket(self) -> Any:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            # 大帧（50~65KB）发送需要足够大的发送缓冲，Windows 默认 64KB 卡在边界
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
        except OSError as e:
            log('[Net] 设置 SO_RCVBUF/SO_SNDBUF 失败（可忽略）: %s' % e, LOG_DEBUG)
        s.settimeout(float(self.cfg.udp_recv_timeout))
        if IS_WINDOWS:
            _r = disable_udp_conn_reset(s)
            if _r == '':
                log('[Net] 已关闭 SIO_UDP_CONNRESET 上报（WSAIoctl）', LOG_DEBUG)
            else:
                log('[Net] 未能关闭 SIO_UDP_CONNRESET（%s）' % _r, LOG_DEBUG)
        with self._sock_lock:
            self._sock = s
        return s

    def _load_capture_module(self) -> Tuple[Any, str]:
        want = str(self.cfg.capture_backend or 'rust').lower()
        if want in ('rust', 'bettercam'):
            try:
                from rust_cam_adapter import RustCameraAdapter
                return RustCameraAdapter, 'rust'
            except Exception as e:
                log('[Capture] RustCameraAdapter 不可用: %s，回退 bettercam' % e, LOG_WARN)
        try:
            mod = importlib.import_module('bettercam')
            return mod, 'bettercam'
        except Exception as e:
            raise RuntimeError('无可用采集后端: %s' % e)

    def _open_camera(self) -> Any:
        mod, name = self._load_capture_module()
        cam = None
        try:
            if name == 'rust':
                aff = int(getattr(self.cfg, 'e_core_mask', 0x0F00)) if bool(getattr(self.cfg, 'e_core_affinity', True)) else 0
                try:
                    cam = mod(output_idx=0, output_color=CAPTURE_COLOR, affinity_mask=aff)
                except TypeError:
                    cam = mod(output_idx=0, output_color=CAPTURE_COLOR)
            else:
                cam = mod.create(output_color=CAPTURE_COLOR)
        except Exception as e:
            raise RuntimeError('%s.create() 失败: %s' % (name, e))
        if cam is None:
            raise RuntimeError('%s.create() 返回 None' % name)

        (sw, sh), src = get_screen_size_by_monitor(0)
        region = compute_capture_region(sw, sh, self.cfg.detect_w, self.cfg.detect_h)
        log('[Capture] 后端=%s 输出尺寸=%dx%d(%s) — region=%s @ %dHz'
            % (name, sw, sh, src, region, self.cfg.capture_fps))
        try:
            cam.start(region=region, target_fps=max(1, int(self.cfg.capture_fps)))
        except Exception as e:
            try:
                cam.stop()
            except Exception:
                pass
            raise RuntimeError('%s.start(region=%s) 失败: %s' % (name, region, e))
        with self._cam_lock:
            self._camera = cam
        self._cam_region = region
        self._cam_fps = max(1, int(self.cfg.capture_fps))
        self._cam_on = True
        return cam

    def _run_supervisor(self) -> None:
        backoff = 0.5
        attempt = 0
        while not self._stop_evt.is_set():
            attempt += 1
            camera = None
            try:
                camera = self._open_camera()
                self._inner_loop(camera)
                backoff = 0.5
            except ConfigError as e:
                log('[Client] 配置错误，拒绝启动采集: %s' % e, LOG_ERROR)
                self.connected = False
                break
            except Exception as e:
                log('[Client] 采集/网络线程异常（第 %d 次）: %s' % (attempt, e), LOG_ERROR)
                log(traceback.format_exc().rstrip(), LOG_ERROR)
                self.connected = False
            finally:
                self._stop_camera()
                self._close_socket()

            if self._stop_evt.is_set():
                break
            log('[Client] %.2fs 后尝试重连（第 %d 次）...' % (backoff, attempt + 1), LOG_WARN)
            self._stop_evt.wait(backoff)
            backoff = min(backoff * 2.0, 2.0)
        log('[Client] 采集线程已退出')

    def _inner_loop(self, camera: Any) -> None:
        cfg = self.cfg
        if str(getattr(cfg, 'pipeline_mode', 'async')).lower() == 'async':
            self._inner_loop_async(camera)
            return
        self._inner_loop_legacy(camera)

    def _inner_loop_async(self, camera: Any) -> None:
        cfg = self.cfg
        srv_conf = min(float(cfg.ai_conf), 0.35) if bool(getattr(cfg, 'hybrid_aim_enabled', True)) else float(cfg.ai_conf)
        res = send_command(cfg, {'action': 'set_conf', 'conf': srv_conf})
        if not res.get('ok'):
            log('[Net] 閸氾拷閸斻劍妞 set_conf 閺堬拷闁浣芥彧: %s' % ' | '.join(res.get('errors', [])), LOG_WARN)

        cx = cfg.detect_w / 2.0
        cy = cfg.detect_h / 2.0
        send_hz = max(1.0, float(getattr(cfg, 'capture_fps', 90)))
        ctrl_hz = max(50.0, float(getattr(cfg, 'control_hz', 500)))
        if bool(getattr(cfg, 'e_core_affinity', True)):
            e_core_mask = int(getattr(cfg, 'e_core_mask', 0x0F00)) or 0x0F00
        else:
            e_core_mask = 0
        kalman_on = bool(getattr(cfg, 'kalman_enabled', False))
        k_noise = float(getattr(cfg, 'kalman_measurement_noise', 35.0))
        curve_on = bool(getattr(cfg, 'speed_curve_enabled', True))
        hyst_px = float(getattr(cfg, 'hysteresis_px', 80.0))

        _RESP_HDR = _struct.Struct('!4sIfB')
        _DET = _struct.Struct('!fffffB')
        _srv_fps_box = [0.0]

        def _sunone_unpack_resp(data: bytes):
            if len(data) < _RESP_HDR.size:
                return None
            magic, seq, fps_val, count = _RESP_HDR.unpack_from(data, 0)
            if magic != b'SUN2':
                return None
            _srv_fps_box[0] = float(fps_val)
            boxes = []
            off = _RESP_HDR.size
            for _ in range(count):
                if off + _DET.size > len(data):
                    break
                x, y, w, h, conf, cls = _DET.unpack_from(data, off)
                off += _DET.size
                boxes.append((x, y, w, h, conf, float(cls)))
            return seq, boxes

        _udp_pipe.unpack_response = _sunone_unpack_resp

        encoder_core = _AdaptiveTurboJpegEncoder(
            quality=int(getattr(cfg, 'jpeg_quality', 65)),
            fallback_quality=int(getattr(cfg, 'jpeg_quality_fallback', 50)),
            n_slots=4,
            max_bytes=2 * 1024 * 1024,
            header_endian='!',
            max_packet_bytes=int(getattr(cfg, 'max_payload', 65000)),
            recover_frames=30,
            ladder=(65, 60, 55, 50),
        )

        kf = _Kalman2D(measurement_noise=k_noise)
        curve = _SpeedCurve(
            deadzone=float(getattr(cfg, 'deadzone', 0.0)),
            snap_radius=float(getattr(cfg, 'snap_radius', 4.0)),
            near_radius=float(getattr(cfg, 'curve_near_radius', 36.0)),
            far_radius=float(getattr(cfg, 'curve_far_radius', 260.0)),
            min_mult=float(getattr(cfg, 'curve_min_mult', 0.85)),
            max_mult=float(getattr(cfg, 'curve_max_mult', 1.50)),
            snap_boost=float(getattr(cfg, 'snap_boost', 1.27)),
            exponent=float(getattr(cfg, 'curve_exponent', 1.8)),
        )
        seen_cfg_rev = [self._cfg_rev]
        hyst = _HysteresisSelector(hysteresis_px=hyst_px)
        sc = _SpeedCompensation(strength=float(getattr(cfg, 'speed_comp_strength', 0.72)))

        def _parse_cls_set(raw: Any, default: Tuple[int, ...]) -> Tuple[int, ...]:
            try:
                vals = [int(x.strip()) for x in str(raw).split(',') if x.strip()]
                return tuple(vals) if vals else default
            except Exception:
                return default

        hybrid_tracker = _HybridTracker(
            max_lost=int(getattr(cfg, 'lock_max_lost_frames', 8)),
            assoc_radius=float(getattr(cfg, 'lock_assoc_radius', 140.0)),
            stable_frames=int(getattr(cfg, 'stable_frames', 2)),
            size_ratio=float(getattr(cfg, 'size_ratio', 1.8)),
            hysteresis_px=hyst_px,
        )
        motion_ring = _SelfMotionTracker(max_samples=256, lifetime_s=0.5)
        slice_pending = [0.0, 0.0, 0]  # [rem_fx, rem_fy, rem_ticks]
        residual_streak = [0]
        suppress_until = [0.0]
        prev_action_keys = [False, False, False]  # VK '1'(0x31), '2'(0x32), 'G'(0x47)

        last_state_seq = [-1]
        was_aiming = [False]
        last_status_t = [time.perf_counter()]
        last_sent_cnt = [0]
        pipe_ref = [None]
        last_err = [0.0, 0.0]
        has_last_err = [False]
        last_cmd = [0.0, 0.0]

        _last_valid_frame = [None]
        def _frame_provider():
            while not self._stop_evt.is_set():
                if self.paused:
                    if self._cam_on:
                        self._cam_suspend(camera, '用户暂停 F3')
                    self._stop_evt.wait(0.02)
                    continue
                aiming_now = bool(self.platform.get_async_key_state(cfg.vk_aim)) or bool(cfg.auto_aim)
                want_cam = aiming_now or not bool(getattr(cfg, 'capture_only_while_aiming', True))
                if not want_cam:
                    if self._cam_on:
                        self._cam_suspend(camera, '待机暂停采集')
                    self._stop_evt.wait(0.01)
                    continue
                if not self._cam_on:
                    self._cam_resume(camera)
                f = camera.get_latest_frame()
                if f is not None:
                    _last_valid_frame[0] = f
                    return f
                self._stop_evt.wait(0.002)
            return _last_valid_frame[0]

        def _clear_control_state():
            self.detach_target()
            kf.reset()
            hyst.reset()
            sc.reset()
            hybrid_tracker.reset()
            motion_ring.reset()
            slice_pending[0] = 0.0
            slice_pending[1] = 0.0
            slice_pending[2] = 0
            residual_streak[0] = 0
            has_last_err[0] = False
            last_cmd[0] = 0.0
            last_cmd[1] = 0.0
            if self._mover is not None:
                self._mover.reset()
            if pipe_ref[0] is not None:
                pipe_ref[0].invalidate_control_queue()

        def _on_control(state, delay_s, dt):
            now = time.perf_counter()
            is_aiming = (not self.paused) and (
                bool(self.platform.get_async_key_state(cfg.vk_aim)) or bool(cfg.auto_aim)
            )

            # 切枪(1/2)/捏雷(G) 边沿瞬间抑制防拉扯
            if bool(getattr(cfg, 'action_suppress_enabled', True)):
                k1 = bool(self.platform.get_async_key_state(0x31))
                k2 = bool(self.platform.get_async_key_state(0x32))
                kg = bool(self.platform.get_async_key_state(0x47))
                if (k1 and not prev_action_keys[0]) or (k2 and not prev_action_keys[1]):
                    ms = float(getattr(cfg, 'weapon_swap_suppress_ms', 180.0))
                    suppress_until[0] = max(suppress_until[0], now + ms * 0.001)
                    slice_pending[2] = 0
                if kg and not prev_action_keys[2]:
                    ms = float(getattr(cfg, 'grenade_suppress_ms', 350.0))
                    suppress_until[0] = max(suppress_until[0], now + ms * 0.001)
                    slice_pending[2] = 0
                prev_action_keys[0], prev_action_keys[1], prev_action_keys[2] = k1, k2, kg

            # 1s 状态日志与松开瞄准键的即时清理（不依赖新网络回包到达）
            if now - last_status_t[0] >= 1.0 and pipe_ref[0] is not None:
                st = pipe_ref[0].stats
                dt_s = now - last_status_t[0]
                cap_fps = (st.sent - last_sent_cnt[0]) / dt_s
                last_sent_cnt[0] = st.sent
                last_status_t[0] = now
                rtt_ms = (st.delays[-1] * 1000.0) if st.delays else 0.0
                log('[Status-Async] Cap:%.1fHz Srv:%.1f Tgt:%d Q:%d(dw:%d) RTT:%.2fms Sent:%d Recv:%d ECores:0x%X'
                    % (cap_fps, _srv_fps_box[0], len(state.boxes) if (state and state.boxes) else 0,
                       encoder_core.current_quality, encoder_core.downgrades,
                       rtt_ms, st.sent, st.received, e_core_mask))

            if not is_aiming:
                if was_aiming[0]:
                    _clear_control_state()
                    was_aiming[0] = False
                if state is not None and state.seq != last_state_seq[0]:
                    last_state_seq[0] = state.seq
                    dets = [
                        {'x': b[0], 'y': b[1], 'w': b[2], 'h': b[3], 'conf': b[4], 'cls': int(b[5])}
                        for b in (state.boxes or ())
                    ]
                    self.lock.update(dets, cx, cy, False, cfg.lock_target)
                    hybrid_tracker.update([], cx, cy, False, cfg.lock_target)
                return

            # 切枪/丢雷静默期内暂停发鼠
            if now < suppress_until[0]:
                if state is not None and state.seq != last_state_seq[0]:
                    last_state_seq[0] = state.seq
                was_aiming[0] = True
                return

            hybrid_on = bool(getattr(cfg, 'hybrid_aim_enabled', True))
            if hybrid_on:
                # 500Hz 均匀微步切片续发（填满 90Hz 帧间 11.1ms 空档，彻底消除阶梯顿挫）
                if state is None or state.seq == last_state_seq[0]:
                    if slice_pending[2] > 0 and self._mover is not None:
                        n_rem = slice_pending[2]
                        sx = slice_pending[0] / n_rem
                        sy = slice_pending[1] / n_rem
                        slice_pending[0] -= sx
                        slice_pending[1] -= sy
                        slice_pending[2] = n_rem - 1
                        if abs(sx) > 1e-6 or abs(sy) > 1e-6:
                            if self._mover.move(sx, sy):
                                lx, ly = getattr(self._mover, '_last_step', (sx, sy))
                                px_k = float(getattr(cfg, 'motion_comp_px_per_count', 1.0))
                                motion_ring.record(lx * px_k, ly * px_k, now)
                    return

                last_state_seq[0] = state.seq
                ads_active = bool(self.platform.get_async_key_state(VK_RIGHT_MOUSE))
                dets = [
                    {'x': b[0], 'y': b[1], 'w': b[2], 'h': b[3], 'conf': b[4], 'cls': int(b[5])}
                    for b in (state.boxes or ())
                ]

                hybrid_tracker.set_params(
                    max_lost=int(getattr(cfg, 'lock_max_lost_frames', 8)),
                    assoc_radius=float(getattr(cfg, 'lock_assoc_radius', 140.0)),
                    stable_frames=int(getattr(cfg, 'stable_frames', 2)),
                    size_ratio=float(getattr(cfg, 'size_ratio', 1.8)),
                    hysteresis_px=float(getattr(cfg, 'hysteresis_px', 80.0)),
                )
                allow_cls = _parse_cls_set(getattr(cfg, 'allow_classes', '0,1,3,5,6'), (0, 1, 3, 5, 6))
                ignore_cls = _parse_cls_set(getattr(cfg, 'ignore_classes', '2,4'), (2, 4))
                htargets = _filter_and_merge_delta_targets(
                    dets,
                    allow_classes=allow_cls,
                    ignore_classes=ignore_cls,
                    suppress_near_ally=bool(getattr(cfg, 'suppress_near_ally', True)),
                    merge_head_body=bool(getattr(cfg, 'merge_head_body', True)),
                    prefer_head=bool(getattr(cfg, 'prefer_head', True)),
                    body_y_offset=float(getattr(cfg, 'body_y_offset', 0.15)),
                    head_y_offset=float(getattr(cfg, 'head_y_offset', 0.0)),
                    posture_aware=bool(getattr(cfg, 'posture_aware_enabled', True)),
                    base_conf=float(getattr(cfg, 'ai_conf', 0.50)),
                    locked_hint=hybrid_tracker.last_locked_pos,
                )

                chosen = hybrid_tracker.update(htargets, cx, cy, True, bool(cfg.lock_target))
                if hybrid_tracker.switched:
                    self.aim.reset()
                    kf.reset()
                    sc.reset()
                    slice_pending[0] = 0.0
                    slice_pending[1] = 0.0
                    slice_pending[2] = 0
                    has_last_err[0] = False
                    last_cmd[0] = 0.0
                    last_cmd[1] = 0.0
                    if self._mover is not None:
                        self._mover.reset()

                if hybrid_tracker.residual or chosen is None:
                    residual_streak[0] += 1
                    if hybrid_tracker.residual and residual_streak[0] <= 2 and slice_pending[2] > 0 and self._mover is not None:
                        # 短暂 1~2 帧残影不急刹：放行已计算的剩余微步平滑收尾
                        n_rem = slice_pending[2]
                        sx = slice_pending[0] / n_rem
                        sy = slice_pending[1] / n_rem
                        slice_pending[0] -= sx
                        slice_pending[1] -= sy
                        slice_pending[2] = n_rem - 1
                        if abs(sx) > 1e-6 or abs(sy) > 1e-6:
                            if self._mover.move(sx, sy):
                                lx, ly = getattr(self._mover, '_last_step', (sx, sy))
                                px_k = float(getattr(cfg, 'motion_comp_px_per_count', 1.0))
                                motion_ring.record(lx * px_k, ly * px_k, now)
                    else:
                        sc.reset()
                        slice_pending[0] = 0.0
                        slice_pending[1] = 0.0
                        slice_pending[2] = 0
                        has_last_err[0] = False
                        last_cmd[0] = 0.0
                        last_cmd[1] = 0.0
                        if self._mover is not None:
                            self._mover.reset()
                    was_aiming[0] = True
                    return
                residual_streak[0] = 0

                # 基础画面误差 (抓帧时刻的像素偏差)
                ex_raw = chosen.pivot_x - cx
                ey_raw = chosen.pivot_y - cy

                # 自运动时间对齐（扣除从 t_cap 抓帧至今已实际发给鼠标的准星移动，防止 15ms RTT 画圈）
                if bool(getattr(cfg, 'motion_comp_enabled', True)):
                    t_cap = float(getattr(state, 't_send', 0.0))
                    if t_cap <= 0.0 and delay_s is not None:
                        t_cap = now - float(delay_s)
                    mx_moved, my_moved = motion_ring.moved_since(t_cap)
                    ex = ex_raw - mx_moved
                    ey = ey_raw - my_moved
                else:
                    ex = ex_raw
                    ey = ey_raw

                # 若刚按 F4 热重载，则免重启实时同步 SpeedCurve 参数
                if seen_cfg_rev[0] != self._cfg_rev:
                    seen_cfg_rev[0] = self._cfg_rev
                    curve.configure(
                        deadzone=float(getattr(cfg, 'deadzone', 0.0)),
                        snap_radius=float(getattr(cfg, 'snap_radius', 4.0)),
                        near_radius=float(getattr(cfg, 'curve_near_radius', 36.0)),
                        far_radius=float(getattr(cfg, 'curve_far_radius', 260.0)),
                        min_mult=float(getattr(cfg, 'curve_min_mult', 0.85)),
                        max_mult=float(getattr(cfg, 'curve_max_mult', 1.50)),
                        snap_boost=float(getattr(cfg, 'snap_boost', 1.27)),
                        exponent=float(getattr(cfg, 'curve_exponent', 1.8)),
                    )

                # 先更新速度前馈（高速跟踪擦过死区时不丢速度记忆）
                ff_x, ff_y = (0.0, 0.0)
                lead_x, lead_y = (0.0, 0.0)
                lead_ms = float(getattr(cfg, 'speed_comp_lead_ms', 5.0))
                sc_on = bool(getattr(cfg, 'speed_comp_enabled', True))
                if sc_on:
                    sc.strength = max(0.0, min(0.95, float(getattr(cfg, 'speed_comp_strength', 0.88))))
                    ff_x, ff_y = sc.step(
                        ex, ey, last_cmd[0], last_cmd[1], now,
                        same_target=not hybrid_tracker.switched,
                        lead_ms=lead_ms,
                    )
                    lead_x, lead_y = sc.lead_offset(lead_ms)

                ex_aim = ex + lead_x
                ey_aim = ey + lead_y

                # 死区判定：静止或未激活速度前馈时严守 deadzone 停动；高速持续跟枪期间保留前馈惯性
                dz = max(0.0, float(getattr(cfg, 'deadzone', 0.0)))
                curve.deadzone = dz
                sc_act_x, sc_act_y = sc.active if sc_on else (False, False)
                if not (sc_act_x or sc_act_y) and (ex * ex + ey * ey) ** 0.5 <= dz:
                    slice_pending[0] = 0.0
                    slice_pending[1] = 0.0
                    slice_pending[2] = 0
                    has_last_err[0] = False
                    last_cmd[0] = 0.0
                    last_cmd[1] = 0.0
                    if self._mover is not None:
                        self._mover.reset()
                    was_aiming[0] = True
                    return

                sens = max(0.05, float(getattr(cfg, 'sensitivity', 0.72)))
                fps_scale = min(2.0, 165.0 / max(30.0, send_hz))
                base_kp = min(0.65, max(0.02, (KP_PURE / sens) * fps_scale))
                gate = fov_gain(ex_aim, ey_aim, cfg)
                if gate <= 0.0:
                    slice_pending[0] = 0.0
                    slice_pending[1] = 0.0
                    slice_pending[2] = 0
                    was_aiming[0] = True
                    return

                gain = base_kp * gate * (
                    float(getattr(cfg, 'ads_speed_multiplier', 1.0)) if ads_active else 1.0
                )
                finetune = bool(cfg.finetune_enabled) and self.platform.get_key_toggle_state(cfg.vk_finetune)
                if finetune:
                    gain *= float(getattr(cfg, 'finetune_multiplier', 0.8))

                if bool(getattr(cfg, 'speed_curve_enabled', True)):
                    # 纯位置三段响应曲线（近心段 1.08x，不再打 9 折）
                    fx, fy = curve.step(ex_aim, ey_aim, gain=gain, quantize=False)
                else:
                    fx = ex_aim * gain
                    fy = ey_aim * gain

                fx += ff_x
                fy += ff_y

                if bool(getattr(cfg, 'zero_cross_damp', True)) and has_last_err[0]:
                    zcd_f = max(0.1, min(1.0, float(getattr(cfg, 'zero_cross_damp_factor', 0.65))))
                    fx, fy = _apply_anti_overshoot(
                        fx, fy, ex_aim, ey_aim, last_err[0], last_err[1], ff_x, ff_y,
                        self._mover if (abs(ex_aim) < 4.0 or abs(ey_aim) < 4.0) else None,
                        zero_cross_damp=zcd_f,
                    )

                max_m = float(abs(int(getattr(cfg, 'max_move', 75))))
                if max_m > 0.0:
                    if fx > max_m: fx = max_m
                    elif fx < -max_m: fx = -max_m
                    if fy > max_m: fy = max_m
                    elif fy < -max_m: fy = -max_m

                last_err[0] = ex_aim
                last_err[1] = ey_aim
                has_last_err[0] = True
                last_cmd[0] = fx
                last_cmd[1] = fy

                # 500Hz N 拍均匀微步切片（90Hz 下默认 5 拍 = 10ms 均匀撒满帧间隔）
                n_ticks = max(1, min(8, int(getattr(cfg, 'micro_slice_ticks', 4))))
                if n_ticks >= 2 and (abs(fx) >= 0.8 or abs(fy) >= 0.8) and self._mover is not None:
                    f1x, f1y = fx / n_ticks, fy / n_ticks
                    slice_pending[0] = fx - f1x
                    slice_pending[1] = fy - f1y
                    slice_pending[2] = n_ticks - 1
                    if self._mover.move(f1x, f1y):
                        lx, ly = getattr(self._mover, '_last_step', (f1x, f1y))
                        px_k = float(getattr(cfg, 'motion_comp_px_per_count', 1.0))
                        motion_ring.record(lx * px_k, ly * px_k, now)
                else:
                    slice_pending[0] = 0.0
                    slice_pending[1] = 0.0
                    slice_pending[2] = 0
                    if (fx != 0.0 or fy != 0.0) and self._mover is not None:
                        if self._mover.move(fx, fy):
                            lx, ly = getattr(self._mover, '_last_step', (fx, fy))
                            px_k = float(getattr(cfg, 'motion_comp_px_per_count', 1.0))
                            motion_ring.record(lx * px_k, ly * px_k, now)

                was_aiming[0] = True
                return

            # ---- 旧控制链兜底分支（hybrid_aim_enabled = False 时生效）----
            # 严格帧去重：新包未到达前绝对不重复消费旧坐标，杜绝 500Hz 重复累加导致的画圆圈
            if state is None or state.seq == last_state_seq[0]:
                return
            last_state_seq[0] = state.seq

            ads_active = bool(self.platform.get_async_key_state(VK_RIGHT_MOUSE))
            dets = []
            if state.boxes:
                for b in state.boxes:
                    dets.append({'x': b[0], 'y': b[1], 'w': b[2], 'h': b[3], 'conf': b[4], 'cls': int(b[5])})

            best = None
            if dets:
                chosen = hyst.select([(d['x'], d['y'], d['w'], d['h'], d['conf'], d['cls']) for d in dets], (cx, cy))
                if chosen is not None:
                    best = {'x': chosen[0], 'y': chosen[1], 'w': chosen[2], 'h': chosen[3], 'conf': chosen[4], 'cls': int(chosen[5])}
            if best is None:
                best = self.lock.update(dets, cx, cy, True, cfg.lock_target)

            if self.lock.switched:
                self.aim.reset()
                kf.reset()
                sc.reset()
                has_last_err[0] = False
                last_cmd[0] = 0.0
                last_cmd[1] = 0.0
                if pipe_ref[0] is not None:
                    pipe_ref[0].invalidate_control_queue()
                if self._mover is not None:
                    self._mover.reset()

            if best is not None:
                tx, ty = best['x'], best['y']
                tw, th = best.get('w', 0.0), best.get('h', 0.0)
                raw_off = float(getattr(cfg, 'body_y_offset', 0.0))
                posture_on = bool(getattr(cfg, 'posture_aware_enabled', True))
                eff_off = _effective_y_offset(tw, th, raw_off, posture_on)
                ty_adj = ty - th * eff_off

                kalman_live = bool(getattr(cfg, 'kalman_enabled', False))
                curve_live = bool(getattr(cfg, 'speed_curve_enabled', False))
                sc_live = bool(getattr(cfg, 'speed_comp_enabled', True))
                sc.strength = max(0.0, min(0.95, float(getattr(cfg, 'speed_comp_strength', 0.72))))
                zcd_live = bool(getattr(cfg, 'zero_cross_damp', True))

                if kalman_live:
                    lag = float(delay_s) if delay_s is not None else 0.0
                    kf.update(tx, ty_adj, t=now - lag, delay_s=lag)
                    est = kf.predict(now=now)
                    if est is not None:
                        tx, ty_adj = est.x, est.y

                if curve_live:
                    dx = tx - cx
                    dy = ty_adj - cy
                    gain = float(getattr(cfg, 'sensitivity', 0.72)) * (
                        float(getattr(cfg, 'ads_speed_multiplier', 1.0)) if ads_active else 1.0
                    )
                    finetune = bool(cfg.finetune_enabled) and self.platform.get_key_toggle_state(cfg.vk_finetune)
                    if finetune:
                        gain *= float(getattr(cfg, 'finetune_multiplier', 0.8))
                    step_scale = gain * min(1.0, dt * 144.0)
                    fx, fy = curve.step(dx, dy, gain=step_scale, quantize=False)
                else:
                    finetune = bool(cfg.finetune_enabled) and self.platform.get_key_toggle_state(cfg.vk_finetune)
                    ty_for_aim = ty_adj + raw_off * th
                    fx, fy = self.aim.compute_float(tx, ty_for_aim, th, cx, cy, cfg, ads_active, finetune, None, now)

                ex = tx - cx
                ey = ty_adj - cy
                ff_x, ff_y = (0.0, 0.0)
                if sc_live:
                    ff_x, ff_y = sc.step(ex, ey, last_cmd[0], last_cmd[1], now, same_target=not self.lock.switched)
                    fx += ff_x
                    fy += ff_y

                if zcd_live and has_last_err[0]:
                    fx, fy = _apply_anti_overshoot(
                        fx, fy, ex, ey, last_err[0], last_err[1], ff_x, ff_y, self._mover
                    )

                max_m = float(abs(int(getattr(cfg, 'max_move', 75))))
                if max_m > 0.0:
                    if fx > max_m: fx = max_m
                    elif fx < -max_m: fx = -max_m
                    if fy > max_m: fy = max_m
                    elif fy < -max_m: fy = -max_m

                last_err[0] = ex
                last_err[1] = ey
                has_last_err[0] = True
                last_cmd[0] = fx
                last_cmd[1] = fy

                if (fx != 0.0 or fy != 0.0) and self._mover is not None:
                    self._mover.move(fx, fy)
            else:
                sc.reset()
                has_last_err[0] = False
                last_cmd[0] = 0.0
                last_cmd[1] = 0.0

            was_aiming[0] = True

        pipe = _udp_pipe.UdpPipeline(
            server_addr=(cfg.server_ip, int(cfg.server_port)),
            frame_provider=_frame_provider,
            encoder=encoder_core,
            on_control_tick=_on_control,
            send_hz=send_hz,
            control_hz=ctrl_hz,
            affinity_mask=e_core_mask,
            header_endian='!',
        )
        self._encoder_core = encoder_core
        pipe_ref[0] = pipe
        self.connected = True
        log('[Net-Async] 启动全双工异步收发线程 → %s:%d (send=%.0fHz ctrl=%.0fHz ECores=0x%X)'
            % (cfg.server_ip, cfg.server_port, send_hz, ctrl_hz, e_core_mask))
        pipe.start()
        try:
            while not self._stop_evt.is_set():
                if pipe.thread_errors:
                    raise RuntimeError('Async pipeline thread error: %r' % (pipe.thread_errors[0],))
                self._stop_evt.wait(0.2)
        finally:
            self._encoder_core = None
            pipe.close()
            self.connected = False

    def _inner_loop_legacy(self, camera: Any) -> None:
        cfg = self.cfg
        self._open_socket()
        self.connected = True
        log('[Net] 连接目标 %s:%d（UDP, 超时 %.0fms）'
            % (cfg.server_ip, cfg.server_port, cfg.udp_recv_timeout * 1000))

        res = send_command(cfg, {'action': 'set_conf', 'conf': cfg.ai_conf})
        if not res.get('ok'):
            log('[Net] 启动时 set_conf 未送达: %s' % ' | '.join(res.get('errors', [])), LOG_WARN)

        cx = cfg.detect_w / 2.0
        cy = cfg.detect_h / 2.0
        cap_cnt = 0
        cap_t = time.perf_counter()
        _next_frame_t = cap_t
        srv_fps = 0.0
        net_streak = 0
        was_aiming = False

        while not self._stop_evt.is_set():
            if self.paused:
                self._cam_suspend(camera, '用户暂停 F3')
                self._resume_evt.wait(0.2)
                _next_frame_t = time.perf_counter()
                continue

            aiming_now = bool(self.platform.get_async_key_state(cfg.vk_aim)) or bool(cfg.auto_aim)
            want_cam = aiming_now or not bool(getattr(cfg, 'capture_only_while_aiming', True))
            if want_cam and not self._cam_on:
                try:
                    self._cam_resume(camera)
                except Exception as e:
                    log('[Capture] 恢复采集失败: %s' % e, LOG_ERROR)
                    raise
            elif not want_cam and self._cam_on:
                self._cam_suspend(camera, '未按住瞄准键')
            if not want_cam:
                self._stop_evt.wait(0.01)
                _next_frame_t = time.perf_counter()
                continue

            # 按 capture_fps 锁帧（默认 144Hz），使用平台高精度等待替代 1.5ms CPU 忙等自旋
            _target_interval = 1.0 / max(1.0, float(getattr(cfg, 'capture_fps', 144)))
            _now_t = time.perf_counter()
            _wait_s = _next_frame_t - _now_t
            if _wait_s > 0.0:
                self.platform.sleep_precise(_wait_s)
                _now_t = time.perf_counter()
            if _now_t - _next_frame_t > _target_interval:
                _next_frame_t = _now_t + _target_interval
            else:
                _next_frame_t += _target_interval

            frame = camera.get_latest_frame()
            if frame is None:
                self._stop_evt.wait(0.001)
                continue

            cap_cnt += 1
            self._seq = (self._seq + 1) & 0xFFFFFFFF
            _prev_local_drops = self.stats.oversize + self.stats.err
            parsed = send_frame_udp(self._get_sock(), frame, cfg, self._seq, self.stats)
            if parsed is None:
                if (self.stats.oversize + self.stats.err) == _prev_local_drops:
                    net_streak += 1
                    limit = int(getattr(cfg, 'net_fail_reconnect', 30))
                    if net_streak >= limit and limit > 0 and _net_rebuild_rl.ready():
                        log('[Net] 连续 %d 秒无有效回包 → 重建 UDP socket' % net_streak, LOG_WARN)
                        self._close_socket()
                        self._open_socket()
                        net_streak = 0
                continue
            if net_streak:
                log('[Net] 链路恢复（此前连续 %d 次失败）' % net_streak, LOG_INFO)
                net_streak = 0

            dets = parsed.get('detections', [])
            srv_fps = float(parsed.get('fps', 0.0))
            now = time.perf_counter()

            is_aiming = self.platform.get_async_key_state(cfg.vk_aim) or bool(cfg.auto_aim)
            ads_active = self.platform.get_async_key_state(VK_RIGHT_MOUSE)

            if is_aiming:
                best = self.lock.update(dets, cx, cy, True, cfg.lock_target)
                if self.lock.switched:
                    self.aim.reset()
                    if self._mover is not None:
                        self._mover.reset()
                    log('[Lock] 目标切换（%s）→ AimState 已重置' % self.lock.state, LOG_DEBUG)
                finetune = (bool(cfg.finetune_enabled)
                            and self.platform.get_key_toggle_state(cfg.vk_finetune))
                if best is not None:
                    fx, fy = self.aim.compute_float(best['x'], best['y'], best.get('h', 0.0),
                                                    cx, cy, cfg, ads_active, finetune,
                                                    None, now)
                    if (fx != 0.0 or fy != 0.0) and self._mover is not None:
                        self._mover.move(fx, fy)
                was_aiming = True
            else:
                if was_aiming:
                    self.detach_target()
                    was_aiming = False
                self.lock.update(dets, cx, cy, False, cfg.lock_target)

            if now - cap_t >= 1.0:
                cap_fps = cap_cnt / (now - cap_t)
                snap = self.stats.take()
                log('[Status] Cap:%.1fHz Srv:%.1f Tgt:%d Lock:%s | %s'
                    % (cap_fps, srv_fps, len(dets),
                       'ON' if self.lock.locked is not None else 'OFF',
                       LinkStats.format(snap)))
                cap_cnt = 0
                cap_t = now

        log('[Client] 内层循环结束（sent=%d）' % self._seq, LOG_DEBUG)

    def _get_sock(self) -> Any:
        with self._sock_lock:
            return self._sock

    def on_config_reload(self) -> List[Tuple[str, Any, Any]]:
        result = self.cfg.load(hot_only=True)
        self._cfg_rev += 1
        self.lock.set_params(self.cfg.lock_max_lost_frames, self.cfg.lock_assoc_radius)
        reset_quality_memo()
        if getattr(self, '_encoder_core', None) is not None:
            self._encoder_core.reset_quality_memo()
        return result.get('deferred', [])


def _banner(cfg: Config) -> None:
    log('=' * 60)
    log(' %s — %s (Modular Architecture)' % (APP_NAME, APP_VERSION))
    log('=' * 60)
    log(' Server     : %s:%d (%s/%s)' % (cfg.server_ip, cfg.server_port,
                                        cfg.protocol, cfg.transport))
    log(' Detect Res : %dx%d @ %dHz (JPEG q%d/%d)'
        % (cfg.detect_w, cfg.detect_h, cfg.capture_fps,
           cfg.jpeg_quality, cfg.jpeg_quality_fallback))
    log(' Capture    : %s | Mouse: %s' % (cfg.capture_backend, cfg.mouse_mode))
    log(' Target Lock: %s (max_lost=%d, radius=%.0fpx)'
        % ('ON (Sticky)' if cfg.lock_target else 'OFF',
           cfg.lock_max_lost_frames, cfg.lock_assoc_radius))
    log(' Aim Base   : Sens=%s | Deadzone=%s | MaxMove=%s | Y-offset=%s'
        % (cfg.sensitivity, cfg.deadzone, cfg.max_move, cfg.body_y_offset))
    log(' Hotkeys    : %s=退出  %s=暂停  %s=重载  %s=切换瞄准 (当前 %s)'
        % (cfg.hotkey_exit, cfg.hotkey_pause, cfg.hotkey_reload,
           cfg.hotkey_aim_switch, cfg.hotkey_aim))
    log('=' * 60)


def main(argv: Optional[Sequence[str]] = None) -> int:
    platform = get_platform()

    platform.init()
    if platform.is_windows:
        if not platform.ensure_admin():
            return 0
        platform.begin_timer(1)

    cfg = Config()
    try:
        LOGGER.set_path(LOG_PATH, max(64, int(cfg.log_max_kb)) * 1024)
    except Exception as e:
        log('[Logger] 日志文件配置失败: %s' % e, LOG_WARN)

    _banner(cfg)

    ok, fatal, warn = precheck_dependencies(cfg)
    for m in fatal:
        log('[Precheck] %s' % m, LOG_ERROR)
    for m in warn:
        log('[Precheck] %s' % m, LOG_WARN)
    if not ok:
        log('[Precheck] 依赖预检失败，退出。', LOG_ERROR)
        return 2

    gc_was_enabled = gc.isenabled()
    if cfg.gc_disable and gc_was_enabled:
        gc.collect()
        gc.freeze()
        gc.disable()
        log('[Perf] gc 已冻结并关闭（退出时恢复）')

    poller = KeyPoller(platform, [cfg.vk_exit, cfg.vk_pause, cfg.vk_reload,
                                  cfg.vk_aim_switch])
    poller.start()

    client = Client(cfg, platform)
    exit_code = 0
    try:
        client.start()
        aim_idx = (AIM_KEY_CYCLE.index(cfg.hotkey_aim)
                   if cfg.hotkey_aim in AIM_KEY_CYCLE else 0)
        ini_aim_key = cfg.hotkey_aim
        aim_override: Optional[str] = None

        while True:
            time.sleep(0.05)

            if poller.triggered(cfg.vk_exit):
                log('[Hotkey] %s 退出触发' % cfg.hotkey_exit)
                break

            if poller.triggered(cfg.vk_pause):
                client.set_paused(not client.paused)
                log('[Hotkey] %s: 状态=%s'
                    % (cfg.hotkey_pause, '已暂停（采集/控制全部停止）' if client.paused else '已恢复'))

            if poller.triggered(cfg.vk_reload):
                log('[Hotkey] %s: 閲嶆柊鍔犺浇 config.ini ...' % cfg.hotkey_reload)
                deferred = client.on_config_reload()
                ini_aim_key, aim_override, effective, why = resolve_aim_key_on_reload(
                    ini_aim_key, aim_override, cfg.hotkey_aim)
                cfg.hotkey_aim = effective
                if why == 'ini_changed':
                    log('[Hotkey] ini 中 hotkey_aim 已变更 → 采用 %s' % effective)
                elif why == 'keep_override':
                    log('[Hotkey] 保留 F5 运行期切换的瞄准键 %s' % effective)
                poller.set_keys([cfg.vk_exit, cfg.vk_pause, cfg.vk_reload, cfg.vk_aim_switch])

                log('[Hotkey] 已热更新: 灵敏度=%s 死区=%s max_move=%s Y偏移=%s conf=%s'
                    ' ads=%s fine=%s lock_lost=%s lock_r=%s'
                    % (cfg.sensitivity, cfg.deadzone, cfg.max_move, cfg.body_y_offset,
                       cfg.ai_conf, cfg.ads_speed_multiplier, cfg.finetune_multiplier,
                       cfg.lock_max_lost_frames, cfg.lock_assoc_radius))
                if deferred:
                    log('[Hotkey] 以下配置无法热更新，需重启生效: '
                        + ', '.join('%s(%r→%r)' % (a, b, n) for a, b, n in deferred),
                        LOG_WARN)
                else:
                    log('[Hotkey] 无待重启项')
                srv_conf = min(float(cfg.ai_conf), 0.35) if bool(getattr(cfg, 'hybrid_aim_enabled', True)) else float(cfg.ai_conf)
                res = send_command(cfg, {'action': 'set_conf', 'conf': srv_conf})
                if not res.get('ok'):
                    log('[Hotkey] set_conf 下发失败', LOG_WARN)

            if poller.triggered(cfg.vk_aim_switch):
                aim_idx = (aim_idx + 1) % len(AIM_KEY_CYCLE)
                cfg.hotkey_aim = AIM_KEY_CYCLE[aim_idx]
                aim_override = cfg.hotkey_aim
                client.detach_target()
                log('[Hotkey] %s: 瞄准键切换为 -> %s' % (cfg.hotkey_aim_switch, cfg.hotkey_aim))

    except KeyboardInterrupt:
        log('[Main] 收到 Ctrl-C，准备退出')
    except Exception as e:
        log('[Main] 未捕获异常: %s' % e, LOG_ERROR)
        log(traceback.format_exc().rstrip(), LOG_ERROR)
        exit_code = 1
    finally:
        poller.stop()
        client.stop()
        if cfg.gc_disable and gc_was_enabled:
            gc.unfreeze()
            gc.enable()
            log('[Perf] gc 已恢复')
        platform.shutdown()
        log('[Main] Client Exited.')
        LOGGER.close()
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
