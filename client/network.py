from __future__ import annotations
import os, sys, time, struct, socket
from typing import Any, Callable, Dict, List, Optional, Tuple
from common import (
    log, LOG_DEBUG, LOG_INFO, LOG_WARN, LOG_ERROR,
    RateLimit, MAX_PAYLOAD, JPEG_QUALITY, JPEG_QUALITY_FALLBACK,
    MAX_DIRTY_SKIP, HEADER_SIZE
)
from protocol import pack_header, parse_response

_net_err_rl = RateLimit(1.0)
_net_rebuild_rl = RateLimit(3.0)
_oversize_rl = RateLimit(2.0)
_last_good_q = [0]
_recover_streak = [0]
_UDP_IPV4_MAX = 65507

# 全局初始化 TurboJPEG 实例（单例）及常量缓存
_turbo_jpeg = None
_tj_consts = None


def reset_quality_memo() -> None:
    _last_good_q[0] = 0
    _recover_streak[0] = 0


def get_turbo_jpeg():
    global _turbo_jpeg, _tj_consts
    if _turbo_jpeg is None:
        try:
            from turbojpeg import TurboJPEG, TJSAMP_420, TJPF_BGR, TJPF_BGRA
            _turbo_jpeg = TurboJPEG()
            _tj_consts = (TJSAMP_420, TJPF_BGR, TJPF_BGRA)
        except Exception:
            _turbo_jpeg = False
            _tj_consts = None
    return _turbo_jpeg if _turbo_jpeg is not False else None


class LinkStats:
    """每秒成功/超时/脏包/错误计数，附带帧大小采样（用于定上限）。"""
    __slots__ = ('sent', 'ok', 'timeout', 'dirty', 'oversize', 'err', 'legacy',
                 'rtt_sum', 'rtt_max', 'rtt_n', 'last_q', 'q_downgrades',
                 'sz_sum', 'sz_max', 'sz_n', 'sz_hi')

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sent = 0
        self.ok = 0
        self.timeout = 0
        self.dirty = 0
        self.oversize = 0
        self.err = 0
        self.legacy = 0
        self.rtt_sum = 0.0
        self.rtt_max = 0.0
        self.rtt_n = 0
        self.last_q = JPEG_QUALITY
        self.q_downgrades = 0
        self.sz_sum = 0
        self.sz_max = 0
        self.sz_n = 0
        self.sz_hi = 0

    def take(self) -> Dict[str, Any]:
        snap = {
            'sent': self.sent, 'ok': self.ok, 'timeout': self.timeout,
            'dirty': self.dirty, 'oversize': self.oversize, 'err': self.err,
            'legacy': self.legacy,
            'rtt_avg': (self.rtt_sum / self.rtt_n) if self.rtt_n else 0.0,
            'rtt_max': self.rtt_max,
            'last_q': self.last_q, 'q_downgrades': self.q_downgrades,
            'sz_avg': (self.sz_sum / self.sz_n) if self.sz_n else 0.0,
            'sz_max': self.sz_max, 'sz_hi': self.sz_hi
        }
        self.reset()
        return snap

    @staticmethod
    def format(snap: Dict[str, Any]) -> str:
        sent = max(1, snap.get('sent', 0))
        loss = 100.0 * (sent - snap.get('ok', 0)) / sent
        return ('Net sent:%d ok:%d(%.0f%%) timeout:%d dirty:%d err:%d oversize:%d legacy:%d'
                ' rtt:%.2f/%.2fms q:%d down:%d'
                ' sz:%.1f/%.1fKB hi:%d'
                % (snap.get('sent', 0), snap.get('ok', 0), 100.0 - loss,
                   snap.get('timeout', 0), snap.get('dirty', 0),
                   snap.get('err', 0), snap.get('oversize', 0), snap.get('legacy', 0),
                   snap.get('rtt_avg', 0.0), snap.get('rtt_max', 0.0),
                   snap.get('last_q', 0), snap.get('q_downgrades', 0),
                   snap.get('sz_avg', 0.0) / 1000.0, snap.get('sz_max', 0) / 1000.0,
                   snap.get('sz_hi', 0)))


def ensure_bgr(frame: Any) -> Any:
    if getattr(frame, 'ndim', 0) != 3 or getattr(frame, 'shape', (0, 0, 0))[2] != 4:
        return frame
    try:
        import cv2
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    except ImportError:
        return frame


def encode_jpeg_fast(frame: Any, quality: int) -> Optional[bytes]:
    """极速 JPEG 编码：优先 TurboJPEG + YUV420 子采样（直吞 BGRA 免转换）；不可用则降级 cv2。"""
    global _turbo_jpeg
    tj = get_turbo_jpeg()
    if tj is not None and _tj_consts is not None:
        samp_420, pf_bgr, pf_bgra = _tj_consts
        try:
            is_bgra = (getattr(frame, 'ndim', 0) == 3
                       and getattr(frame, 'shape', (0, 0, 0))[2] == 4)
            pf = pf_bgra if is_bgra else pf_bgr
            return tj.encode(frame, quality=int(quality),
                             jpeg_subsample=samp_420, pixel_format=pf)
        except Exception as e:
            _turbo_jpeg = False
            log('[Encode] TurboJPEG 编码失败，降级 OpenCV: %s' % e, LOG_WARN)

    # 降级走 OpenCV（需确保 3 通道 BGR）
    try:
        import cv2
        bgr = ensure_bgr(frame)
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            return buf.tobytes()
    except Exception as e:
        log('[Encode] JPEG 编码异常: %s' % e, LOG_ERROR)
    return None


def _send_packet(sock: Any, header: bytes, data: bytes, addr: Tuple[str, int]) -> bool:
    sendmsg = getattr(sock, 'sendmsg', None)
    if sendmsg is not None:
        try:
            sendmsg([header, memoryview(data)], [], 0, addr)
            return True
        except TypeError:
            pass
    sock.sendto(header + data, addr)
    return True


def send_frame_udp(sock: Any, frame: Any, cfg: Any, seq: int,
                   stats: Optional[LinkStats] = None,
                   encode: Optional[Callable[[Any, int], Optional[bytes]]] = None,
                   addr: Optional[Tuple[str, int]] = None) -> Optional[Dict[str, Any]]:
    """Hot Path：发送一帧并接收最新响应。"""
    encoder = encode or encode_jpeg_fast
    target = addr or (cfg.server_ip, int(cfg.server_port))
    max_payload = int(getattr(cfg, 'max_payload', MAX_PAYLOAD))
    effective_max = min(max_payload, _UDP_IPV4_MAX - HEADER_SIZE)

    if stats is not None:
        stats.sent += 1

    base_q = max(10, min(100, int(getattr(cfg, 'jpeg_quality', JPEG_QUALITY))))
    memo_q = min(_last_good_q[0], base_q) if _last_good_q[0] else base_q
    # 稳健降级阶梯：只降不升。上次成功的档位优先，其后严格小于它的档位降序排列。
    # 下限 Q50 是画质-置信度实测底线（Q45 及以下马赛克档已切除），
    # 旧写法 (memo, base, 55, 50) 在 memo=50 时会变成 [50, 60, 55]（非单调，白编两次大图）。
    fallback_q = max(50, min(100, int(getattr(cfg, 'jpeg_quality_fallback', 50))))
    _cand = sorted({q for q in (base_q, 55, fallback_q) if 50 <= q <= 100}, reverse=True)
    if not _cand:
        _cand = [base_q]
    ladder = [memo_q] + [q for q in _cand if q < memo_q]

    data = None
    chosen_q = ladder[0]
    tried = []          # [(质量, 字节数)]，实际编出来的每一档，用于日志和采样
    _encoded_any = False
    for _q in ladder:
        data = encoder(frame, _q)
        if not data:
            continue
        _encoded_any = True
        tried.append((_q, len(data)))
        chosen_q = _q
        if len(data) <= effective_max:
            break
    else:
        data = None

    # 采样：记录本帧最低档编码结果（最能反映真实帧大小），高位阈值随 max_payload 联动
    if tried and stats is not None:
        _sz = tried[-1][1]
        stats.sz_sum += _sz
        stats.sz_n += 1
        if _sz > stats.sz_max:
            stats.sz_max = _sz
        if _sz > int(effective_max * 0.92):
            stats.sz_hi += 1

    if not _encoded_any:
        if stats is not None:
            stats.err += 1
        if _oversize_rl.ready():
            log('[Net] JPEG 编码全部失败（%d 档全部返回空）' % len(ladder), LOG_WARN)
        return None

    if not data or len(data) > effective_max:
        if stats is not None:
            stats.oversize += 1
        if _oversize_rl.ready():
            _detail = ' '.join('Q%d=%dB' % (q, n) for q, n in tried)
            log('[Net] 帧被丢弃：%d 档全部超限（%s，上限 %d）'
                % (len(tried), _detail, effective_max), LOG_WARN)
        return None

    _last_good_q[0] = chosen_q
    if chosen_q < ladder[0]:
        _recover_streak[0] = 0
    elif chosen_q < base_q and len(data) <= int(effective_max * 0.80):
        _recover_streak[0] += 1
        if _recover_streak[0] >= 30:
            higher = [q for q in _cand if q > chosen_q]
            _last_good_q[0] = min(higher) if higher else min(base_q, chosen_q + 5)
            _recover_streak[0] = 0
    else:
        _recover_streak[0] = 0

    if stats is not None:
        stats.last_q = chosen_q
        if chosen_q < ladder[0]:
            stats.q_downgrades += 1

    header = pack_header(seq, len(data))
    t_send = time.perf_counter()
    try:
        _send_packet(sock, header, data, target)
    except OSError as e:
        if stats is not None:
            stats.err += 1
        log('[Net] sendto 失败: %s' % e, LOG_WARN)
        return None

    for _ in range(MAX_DIRTY_SKIP + 1):
        try:
            resp = sock.recvfrom(65536)[0]
        except socket.timeout:
            if stats is not None:
                stats.timeout += 1
            return None
        except OSError as e:
            if stats is not None:
                stats.err += 1
            if _net_err_rl.ready():
                log('[Net] recvfrom 异常: %s' % e, LOG_DEBUG)
            return None

        parsed = parse_response(seq, resp)
        if parsed is None:
            if stats is not None:
                stats.dirty += 1
            continue
        if stats is not None:
            stats.ok += 1
            _rtt = (time.perf_counter() - t_send) * 1000.0
            stats.rtt_sum += _rtt
            stats.rtt_n += 1
            if _rtt > stats.rtt_max:
                stats.rtt_max = _rtt
            if parsed.get('legacy'):
                stats.legacy += 1
        return parsed

    if stats is not None:
        stats.dirty += 1
    return None
