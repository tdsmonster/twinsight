from __future__ import annotations
import os, sys, time, struct, math, socket, threading, gc, json, configparser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from abc import ABC, abstractmethod
from common import log, LOG_DEBUG, LOG_WARN, LOG_ERROR, PROTO_MAGIC_VERSION, HEADER_FMT, RESP_MAGIC_V2, HEADER_SIZE, MAX_DETECTIONS
# 5. 协议编解码（纯逻辑，零依赖）
# ==============================================================================
def pack_header(seq: int, length: int) -> bytes:
    return struct.pack(HEADER_FMT, int(seq) & 0xFFFFFFFF, int(length))


def pack_detections(dets: Sequence[Dict[str, Any]]) -> bytes:
    out = bytearray()
    for d in dets:
        out += struct.pack('!fffff', float(d['x']), float(d['y']), float(d['w']),
                           float(d['h']), float(d.get('conf', 0.0)))
        out += struct.pack('!B', int(d.get('class_id', 0)) & 0xFF)
    return bytes(out)


def unpack_detections(data: bytes, offset: int = 0, count: Optional[int] = None) -> List[Dict[str, Any]]:
    """解析检测框数组，越界即停（绝不让 struct.error 冒出去）。"""
    dets: List[Dict[str, Any]] = []
    if count is None:
        count = (len(data) - offset) // 21
    for _ in range(max(0, min(int(count), MAX_DETECTIONS))):
        if offset + 21 > len(data):
            break
        x, y, w, h, conf = struct.unpack_from('!fffff', data, offset)
        offset += 20
        dets.append({'x': x, 'y': y, 'w': w, 'h': h, 'conf': conf,
                     'class_id': data[offset]})
        offset += 1
    return dets


def pack_response(seq: int, fps: float, dets: Sequence[Dict[str, Any]]) -> bytes:
    """服务端侧应实现的回包格式（测试里也用它当假服务端）：

        !II seq, payload_len | !f fps | !B count | count * (!fffff + !B)

    与请求帧头对称：前 8 字节同样是 (seq, length)。
    """
    payload = struct.pack('!fB', float(fps), len(dets) & 0xFF) + pack_detections(dets)
    return pack_header(seq, len(payload)) + payload


def _decode_payload(data: bytes, offset: int, seq: int, seq_ok: bool) -> Optional[Dict[str, Any]]:
    if len(data) < offset + 5:
        return None
    fps = struct.unpack_from('!f', data, offset)[0]
    count = data[offset + 4]
    if count > MAX_DETECTIONS:
        return None
    if not (0.0 <= fps <= 10000.0):        # 同时挡掉 NaN（比较恒为 False）
        return None
    need = offset + 5 + count * 21
    if len(data) < need:
        return None                        # 截断包当作脏包
    return {
        'seq': seq,
        'fps': fps,
        'count': count,
        'detections': unpack_detections(data, offset + 5, count),
        'legacy': not seq_ok,
        'truncated': False,
    }


def parse_response(seq: int, data: bytes) -> Optional[Dict[str, Any]]:
    """解析服务端回包。

    规则：
      1. 前 4 字节 == seq  → 按 v2 格式解析（offset 4）。
      2. 前 4 字节明显是另一个 seq（|delta| <= 1e6）→ 旧帧/乱序包，直接丢弃（返回 None）。
      3. 否则按旧格式（无 seq 头，offset 0）尝试解析一次，fps/count 合理才接受，
         保证客户端升级后老服务端仍然可用。
    """
    try:
        return _parse_response(seq, data)
    except (struct.error, ValueError, IndexError, TypeError):
        return None


def _parse_response(seq: int, data: bytes) -> Optional[Dict[str, Any]]:
    n = len(data)
    if n < 5:
        return None
    seq32 = int(seq) & 0xFFFFFFFF
    rseq = struct.unpack_from('!I', data, 0)[0]

    # ---- 0) 服务端 v2 格式（v6.0 服务端实际线上格式）----
    #     [magic b'SUN2'][seq:u32 回显] + body(fps:f32, count:u8, dets...)
    #     magic 是自描述的，永远不会和 fps 的位模式混淆，所以优先判定。
    if n >= 9 and data[0:4] == RESP_MAGIC_V2:
        echo = struct.unpack_from('!I', data, 4)[0]
        if echo != seq32:
            return None                                 # 旧帧/乱序帧 → 丢弃
        res = _decode_payload(data, 8, seq32, True)
        if res is not None and 13 + res['count'] * 21 != n:
            return None                                 # 长度不自洽 → 脏包
        return res

    # ---- 1) 备用 v2 格式：!II(seq, length) + payload ----
    if rseq == seq32:
        if n < HEADER_SIZE + 5:
            return None
        declared = struct.unpack_from('!I', data, 4)[0]
        # 规范实现写"载荷长度"；也容忍服务端误写成"整包长度"或干脆写 0。
        # 序列号已经过滤了旧帧/乱序帧，长度字段这里只做基本的自洽性检查。
        if declared not in (n - HEADER_SIZE, n, 0):
            return None                                 # length 字段不自洽 → 脏包
        return _decode_payload(data, HEADER_SIZE, seq32, True)

    # ---- 2) 差值很小 → 一定是序号不匹配的新格式包（丢包/乱序/迟到的旧回包），丢弃 ----
    delta = (rseq - seq32) & 0xFFFFFFFF
    if delta >= 0x80000000:
        delta -= 0x100000000
    if abs(delta) <= 1000000:
        return None

    # ---- 3) 前 4 字节不像 seq（旧格式的 fps float 会是个巨大的整数）→ 旧格式兼容解析 ----
    res = _decode_payload(data, 0, seq32, False)
    if res is None:
        return None
    if res['fps'] < 1.0 or res['fps'] > 5000.0:
        return None                                    # 旧格式要求 fps 必须真实
    if 5 + res['count'] * 21 != n:
        return None                                    # 长度必须严丝合缝，防误判
    return res


# ==============================================================================

# 8. 命令通道（set_conf 等）
# ==============================================================================
def _default_sock_factory(proto: str):
    if proto == 'tcp':
        return socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def send_command(cfg: Any, cmd_dict: Dict[str, Any],
                 sock_factory: Optional[Callable[[str], Any]] = None) -> Dict[str, Any]:
    """向服务端下发命令。

    默认 auto：先 TCP（1s 超时），失败再 UDP 单包 'CMD:'+json 并等 ACK。
    任何失败都写真实原因到日志，并回传 errors 列表（旧版返回值被全程忽略 = 静默失败）。
    """
    factory = sock_factory or _default_sock_factory
    payload = b'CMD:' + json.dumps(cmd_dict, separators=(',', ':')).encode('utf-8')
    addr = (str(cfg.server_ip), int(cfg.server_port))
    channel = str(getattr(cfg, 'cmd_channel', 'auto') or 'auto').lower()
    errors: List[str] = []

    if channel in ('auto', 'tcp'):
        try:
            s = factory('tcp')
            try:
                s.settimeout(1.0)
                s.connect(addr)
                s.sendall(struct.pack('!I', len(payload)) + payload)
            finally:
                try:
                    s.close()
                except OSError:
                    pass
            log('[CMD] %s 已通过 TCP 发送' % cmd_dict.get('action', '?'), LOG_DEBUG)
            return {'ok': True, 'channel': 'tcp', 'errors': errors}
        except OSError as e:
            errors.append('TCP: %s' % e)
            log('[CMD] TCP 通道失败（%s），尝试 UDP' % e, LOG_DEBUG)

    if channel in ('auto', 'tcp', 'udp'):
        try:
            s = factory('udp')
            try:
                s.settimeout(float(getattr(cfg, 'cmd_ack_timeout', 0.4)))
                s.sendto(payload, addr)
                resp = s.recvfrom(1024)[0]
            finally:
                try:
                    s.close()
                except OSError:
                    pass
            head = bytes(resp[:8]).upper()
            if head.startswith(b'ACK') or head.startswith(b'OK'):
                log('[CMD] %s 已通过 UDP 发送并收到 ACK'
                    % cmd_dict.get('action', '?'), LOG_DEBUG)
                return {'ok': True, 'channel': 'udp', 'errors': errors}
            errors.append('UDP: 回包不是 ACK（收到 %r）' % bytes(resp[:16]))
            log('[CMD] UDP 已发出但服务端未回合法 ACK（收到 %r）。'
                '服务端需要实现 CMD/ACK 处理。' % bytes(resp[:16]), LOG_WARN)
        except socket.timeout:
            errors.append('UDP: 等待 ACK 超时')
            log('[CMD] UDP 已发出但 %.2fs 内没有 ACK——服务端未实现命令通道。'
                % float(getattr(cfg, 'cmd_ack_timeout', 0.4)), LOG_WARN)
        except OSError as e:
            errors.append('UDP: %s' % e)
            log('[CMD] UDP 命令发送失败: %s' % e, LOG_WARN)

    log('[CMD] %s 下发失败：%s' % (cmd_dict.get('action', '?'), ' | '.join(errors)), LOG_ERROR)
    return {'ok': False, 'channel': 'none', 'errors': errors}


# ==============================================================================
