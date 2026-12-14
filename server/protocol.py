"""
protocol.py — 服务端 ←→ 客户端 二进制帧协议（v1 / v2）
====================================================================
纯逻辑模块：**不依赖 numpy / cv2 / torch**，任何 Python 3.9 解释器都能 import，
因此协议的双向兼容性可以在 macOS 上被单测完整覆盖。

--------------------------------------------------------------------------------
一、请求（客户端 → 服务端，UDP 单个 datagram 或 TCP 一条消息）

  v1（旧，640 帧模式）:
      [jpeg_len : uint32 BE] [jpeg bytes ...]
      头部长度 = 4

  v2（新，带序列号）:
      [seq      : uint32 BE] [jpeg_len : uint32 BE] [jpeg bytes ...]
      头部长度 = 8

  v2 的唯一新增是 seq（客户端自增序号），用于让回包能和请求精确配对，
  从而可以在客户端侧测量真实往返延迟、丢弃过期回包。

  ⚠ 向后兼容的关键：服务端必须先按 v2 严格校验，再退回 v1。
     判定条件（三条同时满足才算 v2）：
        1) 包长 >= 8
        2) packet[8:10] == FF D8（JPEG SOI）
        3) 8 + jpeg_len == 实际包长
     旧客户端发包时 packet[4:8] 是 JPEG 起始字节 FF D8 FF E0，
     解出来的 seq 会是 0xFFD8FFE0（巨大的非法值），且 8+len 不可能等于包长，
     所以旧包不会误判成 v2 —— 已由单测 test_protocol_backward_compat 固化。

二、回包（服务端 → 客户端）

  v1（旧）:
      [fps : float32 BE] [count : uint8] [count × 21 字节检测]
      每个检测: [x:f32][y:f32][w:f32][h:f32][conf:f32][cls:u8]

  v2（新）:
      [magic : uint32 BE = 'SUN2' = 0x53554E32] [seq : uint32 BE 回显]
      [fps : float32 BE] [count : uint8] [count × 21 字节检测]
      即：8 字节 v2 头 + 与 v1 完全相同的 body。

  服务端按“本次请求的版本”决定回包版本：v2 请求→v2 回包，v1 请求→v1 回包。
  因此新旧客户端可以独立升级，互不影响。

三、心跳（不变）
      C → S : b'PING:' + 8 任意字节
      S → C : b'PONG:' + 同样的 8 字节（UDP / TCP 两条通道都支持）
      注意 PING 包以 'PING' 开头，前 4 字节解成 uint32 是 0x50494E47，
      不可能通过上面的帧头校验，两者不会冲突。
"""

import struct

# ---------------------------------------------------------------- 常量
HDR_REQ_V1 = struct.Struct('!I')        # jpeg_len
HDR_REQ_V2 = struct.Struct('!II')       # seq, jpeg_len
HDR_RESP_V2 = struct.Struct('!II')      # magic, seq

MAGIC_V2 = 0x53554E32                   # b'SUN2' 大端解出的 uint32
MAGIC_V2_BYTES = b'SUN2'

JPEG_SOI = b'\xff\xd8'                  # JPEG Start Of Image
PING_PREFIX = b'PING:'
PONG_PREFIX = b'PONG:'

HDR_LEN_V1 = HDR_REQ_V1.size            # 4
HDR_LEN_V2 = HDR_REQ_V2.size            # 8

DET_STRUCT = struct.Struct('!fffffB')   # 21 字节/检测
BODY_HDR = struct.Struct('!fB')         # fps, count
DET_SIZE = DET_STRUCT.size              # 21

MAX_DETS_WIRE = 255                     # count 是 uint8
SEQ_MASK = 0xFFFFFFFF                   # seq 是 uint32


class FramePacket(object):
    """解析后的一个请求帧。"""

    __slots__ = ('seq', 'jpeg', 'version')

    def __init__(self, seq, jpeg, version):
        self.seq = seq            # v1 恒为 0
        self.jpeg = jpeg          # memoryview / bytes / bytearray
        self.version = version    # 1 或 2

    def __repr__(self):
        return 'FramePacket(seq=%d, len=%d, v%d)' % (
            self.seq, len(self.jpeg), self.version)


# ---------------------------------------------------------------- 请求：打包（客户端侧 / 单测用）
def pack_frame_v1(jpeg_bytes):
    """v1 请求包：只有长度头 + JPEG。"""
    jpeg_bytes = bytes(jpeg_bytes)
    return HDR_REQ_V1.pack(len(jpeg_bytes)) + jpeg_bytes


def pack_frame_v2(jpeg_bytes, seq):
    """v2 请求包：seq + 长度头 + JPEG。"""
    jpeg_bytes = bytes(jpeg_bytes)
    return HDR_REQ_V2.pack(int(seq) & SEQ_MASK, len(jpeg_bytes)) + jpeg_bytes


def pack_ping(token):
    """心跳包（v1/v2 通用）。token 不足 8 字节会右补 \x00，超长截断。"""
    token = bytes(token)
    if len(token) < 8:
        token = token + b'\x00' * (8 - len(token))
    return PING_PREFIX + token[:8]


# ---------------------------------------------------------------- 请求：解析（服务端侧）
def parse_request(packet):
    """
    解析客户端请求包。

    返回 FramePacket（v1 或 v2），无法识别时返回 None（调用方直接丢弃）。
    packet 可以是 bytes / bytearray / memoryview（UDP recvfrom_into 的切片）。

    这里追求零拷贝：返回的 jpeg 是原 buffer 的切片视图/切片，不再二次复制。
    """
    n = len(packet)
    if n < HDR_LEN_V1 + 2:          # 头 + 至少 2 字节 SOI
        return None

    view = packet if isinstance(packet, (memoryview, bytes, bytearray)) else bytes(packet)

    # ---- 先试 v2（严格三重校验，避免把 v1 误判成 v2）
    if n >= HDR_LEN_V2 + 2:
        seq, jpeg_len = HDR_REQ_V2.unpack_from(view, 0)
        if bytes(view[8:10]) == JPEG_SOI and jpeg_len + HDR_LEN_V2 == n:
            return FramePacket(seq, view[HDR_LEN_V2:HDR_LEN_V2 + jpeg_len], 2)

    # ---- 退回 v1（保持旧服务端的宽容：允许包尾有冗余字节）
    jpeg_len = HDR_REQ_V1.unpack_from(view, 0)[0]
    if bytes(view[4:6]) == JPEG_SOI and jpeg_len + HDR_LEN_V1 <= n:
        return FramePacket(0, view[HDR_LEN_V1:HDR_LEN_V1 + jpeg_len], 1)

    return None


# ---------------------------------------------------------------- 回包：body（v1/v2 共用）
def pack_body(fps, dets):
    """
    旧格式 body：[fps:f32][count:u8][count × [x,y,w,h,conf:f32 + cls:u8]]
    dets: [{'x','y','w','h','conf','cls'}, ...]
    本函数与 v5.x 的 build_binary_response 逐字节等价（单测已比对）。
    """
    count = min(len(dets), MAX_DETS_WIRE)
    buf = bytearray(BODY_HDR.size + count * DET_SIZE)
    BODY_HDR.pack_into(buf, 0, float(fps), count)
    off = BODY_HDR.size
    for i in range(count):
        d = dets[i]
        DET_STRUCT.pack_into(buf, off,
                             float(d['x']), float(d['y']),
                             float(d['w']), float(d['h']),
                             float(d['conf']), int(d.get('cls', 0)) & 0xFF)
        off += DET_SIZE
    return bytes(buf)


def pack_response(fps, dets, seq=None):
    """
    组回包。
      seq is None → v1 回包（旧客户端）
      seq 是整数  → v2 回包（magic + seq 回显 + 同样的 body）
    """
    body = pack_body(fps, dets)
    if seq is None:
        return body
    return HDR_RESP_V2.pack(MAGIC_V2, int(seq) & SEQ_MASK) + body


# ---------------------------------------------------------------- 回包：解析（客户端侧 / 单测用）
def parse_response(packet):
    """
    解析服务端回包，同时支持 v1 / v2。

    返回 dict:
        {'version': 1|2, 'seq': int|None, 'fps': float, 'dets': [...]}
    无法识别返回 None。
    """
    n = len(packet)
    if n < BODY_HDR.size:
        return None
    view = packet if isinstance(packet, (memoryview, bytes, bytearray)) else bytes(packet)

    # 候选解析起点：优先试 v2（magic 命中），再退回 v1。
    # 长度自校验把「fps 的位模式恰好等于 MAGIC_V2」这种理论巧合也挡掉：
    # v2 试失败会自动按 v1 再解析一次，所以两种格式都不会因为巧合而解析不了。
    candidates = []
    if n >= HDR_RESP_V2.size + BODY_HDR.size:
        magic, echoed = HDR_RESP_V2.unpack_from(view, 0)
        if magic == MAGIC_V2:
            candidates.append((2, echoed, HDR_RESP_V2.size))
    candidates.append((1, None, 0))

    for version, seq, off in candidates:
        if n < off + BODY_HDR.size:
            continue
        fps, count = BODY_HDR.unpack_from(view, off)
        if n != off + BODY_HDR.size + count * DET_SIZE:
            continue
        dets = []
        p = off + BODY_HDR.size
        for _ in range(count):
            x, y, w, h, c, cls = DET_STRUCT.unpack_from(view, p)
            dets.append({'x': x, 'y': y, 'w': w, 'h': h, 'conf': c, 'cls': cls})
            p += DET_SIZE
        return {'version': version, 'seq': seq, 'fps': fps, 'dets': dets}

    return None


def is_ping(packet):
    return bytes(packet[:5]) == PING_PREFIX


def make_pong(packet):
    """从 PING 包生成 PONG 包：回显 PING 之后的 8 字节。"""
    return PONG_PREFIX + bytes(packet[5:13])
