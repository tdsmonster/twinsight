"""udp_pipeline.py — full-duplex, three-thread asynchronous UDP vision transport + control pipeline.

Threads
-------
1. Sender  (144..300 Hz, configurable): frame_provider() -> encoder(frame) -> header+payload -> sendto.
   Records seq -> t_send in a fixed-size ring table and never waits for a reply.
2. Receiver (event driven): recvfrom with short timeout, drops stale / out-of-order packets
   (uint32 serial-number arithmetic, wrap-safe), computes delay_s = now - t_send and publishes
   the latest state in a lock-protected slot.
3. Control (500 Hz fixed cadence): calls on_control_tick(latest_state, delay_s, dt).
   invalidate_control_queue() bumps queue_generation so not-yet-consumed states are discarded.

Wire format
-----------
Client -> server : struct "<II" (seq, payload_len) + payload (JPEG bytes)
                   byte order configurable via ``UdpPipeline(header_endian=...)``: "<" (default,
                   little-endian) or "!" / ">" (big-endian network order, for external "!II" servers)
Server -> client : struct "<IH" (seq, n_boxes) + n_boxes * struct "<ffffff"
                   (x, y, w, h, score, cls) — see pack_response / unpack_response.

Portable: on non-Windows hosts the high-resolution timer / affinity calls degrade gracefully
(busy-wait-tail sleeps and os.sched_setaffinity where available) so unit tests run anywhere.
"""
from __future__ import annotations

import ctypes
import inspect
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

IS_WINDOWS = sys.platform == "win32"

HEADER = struct.Struct("<II")           # seq, payload_len (default little-endian)
HEADER_STRUCTS = {e: struct.Struct(e + "II") for e in ("<", ">", "!")}
RESP_HEADER = struct.Struct("<IH")      # seq, n_boxes
BOX = struct.Struct("<ffffff")          # x, y, w, h, score, cls
UINT32_MASK = 0xFFFFFFFF
MAX_DATAGRAM = 65507

Box = Tuple[float, float, float, float, float, float]


# --------------------------------------------------------------------------- helpers
def seq_newer(a: int, b: int) -> bool:
    """True if uint32 sequence ``a`` is strictly newer than ``b`` (RFC 1982 serial arithmetic)."""
    diff = (a - b) & UINT32_MASK
    return diff != 0 and diff < 0x80000000


def header_struct(endian: str = "<") -> struct.Struct:
    """Cached (seq, payload_len) header Struct for ``endian`` in {"<", ">", "!"}."""
    try:
        return HEADER_STRUCTS[endian]
    except (KeyError, TypeError):
        raise ValueError(f"header_endian must be one of '<', '>', '!' (got {endian!r})") from None


def pack_frame(seq: int, payload, header_endian: str = "<") -> bytes:
    return header_struct(header_endian).pack(seq & UINT32_MASK, len(payload)) + bytes(payload)


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def pack_response(seq: int, boxes: Sequence[Box]) -> bytes:
    out = bytearray(RESP_HEADER.pack(seq & UINT32_MASK, len(boxes)))
    for b in boxes:
        out += BOX.pack(*b)
    return bytes(out)


def unpack_response(data: bytes) -> Optional[Tuple[int, List[Box]]]:
    if len(data) < RESP_HEADER.size:
        return None
    seq, n = RESP_HEADER.unpack_from(data, 0)
    need = RESP_HEADER.size + n * BOX.size
    if len(data) < need:
        return None
    boxes = [BOX.unpack_from(data, RESP_HEADER.size + i * BOX.size) for i in range(n)]
    return seq, boxes


# --------------------------------------------------------------------------- timing / affinity
class HighResTimer:
    """Periodic absolute-deadline sleeper.

    Windows: timeBeginPeriod(1) + CreateWaitableTimerExW(HIGH_RESOLUTION) for the coarse part,
    then a short spin for the final ``spin_s`` to hit the deadline precisely.
    Elsewhere: time.sleep + spin tail.
    """

    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x00000002
    TIMER_ALL_ACCESS = 0x1F0003

    def __init__(self, spin_s: float = 0.0006):
        self.spin_s = spin_s
        self._handle = None
        self._period_set = False
        if IS_WINDOWS:
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                self._period_set = True
            except Exception:
                pass
            try:
                k32 = ctypes.windll.kernel32
                k32.CreateWaitableTimerExW.restype = ctypes.c_void_p
                h = k32.CreateWaitableTimerExW(None, None, self.CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                               self.TIMER_ALL_ACCESS)
                if h:
                    self._handle = ctypes.c_void_p(h)
            except Exception:
                self._handle = None

    def sleep_until(self, deadline: float, stop: Optional[threading.Event] = None) -> None:
        now = time.perf_counter()
        coarse = deadline - now - self.spin_s
        if coarse > 0:
            if self._handle is not None:
                k32 = ctypes.windll.kernel32
                due = ctypes.c_longlong(-int(coarse * 1e7))  # relative, 100ns units
                if k32.SetWaitableTimer(self._handle, ctypes.byref(due), 0, None, None, False):
                    k32.WaitForSingleObject(self._handle, 0xFFFFFFFF)
                else:
                    time.sleep(coarse)
            else:
                time.sleep(coarse)
        while time.perf_counter() < deadline:
            if stop is not None and stop.is_set():
                return

    def close(self) -> None:
        if IS_WINDOWS:
            if self._handle is not None:
                ctypes.windll.kernel32.CloseHandle(self._handle)
                self._handle = None
            if self._period_set:
                ctypes.windll.winmm.timeEndPeriod(1)
                self._period_set = False


def set_current_thread_affinity(mask: int) -> bool:
    """Bind the calling thread to ``mask`` (bit i = logical CPU i). mask == 0 -> all cores (no-op)."""
    if not mask:
        return True
    if IS_WINDOWS:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetThreadAffinityMask.restype = ctypes.c_size_t
        return bool(k32.SetThreadAffinityMask(k32.GetCurrentThread(), mask))
    if hasattr(os, "sched_setaffinity"):
        cpus = {i for i in range(mask.bit_length()) if mask >> i & 1}
        try:
            os.sched_setaffinity(0, cpus)  # Linux: 0 == calling thread
            return True
        except OSError:
            return False
    return False  # macOS: unsupported, silently ignored


# --------------------------------------------------------------------------- state containers
@dataclass
class PipelineState:
    seq: int
    boxes: List[Box]
    t_send: float
    t_recv: float
    delay_s: float
    generation: int


@dataclass
class PipelineStats:
    sent: int = 0
    send_errors: int = 0
    received: int = 0
    dropped_stale: int = 0
    dropped_unknown: int = 0
    dropped_malformed: int = 0
    control_ticks: int = 0
    control_skipped_invalidated: int = 0
    send_intervals: List[float] = field(default_factory=list)
    control_intervals: List[float] = field(default_factory=list)
    delays: List[float] = field(default_factory=list)


class SendTimeRing:
    """Fixed-size seq -> t_send table (no per-frame allocation, no dict growth)."""

    def __init__(self, size: int = 1024):
        self.size = size
        self._seq = [-1] * size
        self._t = [0.0] * size
        self._gen = [0] * size

    def put(self, seq: int, t: float, generation: int = 0) -> None:
        i = seq % self.size
        self._seq[i] = seq
        self._t[i] = t
        self._gen[i] = generation

    def get(self, seq: int) -> Optional[Tuple[float, int]]:
        i = seq % self.size
        if self._seq[i] == seq:
            return self._t[i], self._gen[i]
        return None


# --------------------------------------------------------------------------- pipeline
class UdpPipeline:
    def __init__(
        self,
        server_addr: Tuple[str, int],
        frame_provider: Callable[[], object],
        encoder: Callable[[object], object],
        on_control_tick: Optional[Callable[[Optional[PipelineState], Optional[float], float], None]] = None,
        send_hz: float = 165.0,
        control_hz: float = 500.0,
        affinity_mask: int = 0,
        control_affinity_mask: Optional[int] = None,
        recv_timeout_s: float = 0.005,
        ring_size: int = 1024,
        start_seq: int = 0,
        bind_addr: Tuple[str, int] = ("0.0.0.0", 0),
        record_stats: bool = True,
        stats_cap: int = 200_000,
        sock: Optional[socket.socket] = None,
        header_endian: str = "<",
    ):
        if not (1.0 <= send_hz <= 1000.0):
            raise ValueError("send_hz out of range")
        self.header_endian = header_endian
        self.header = header_struct(header_endian)   # validates before any socket is created
        self.server_addr = server_addr
        self.frame_provider = frame_provider
        self.encoder = encoder
        self.on_control_tick = on_control_tick
        self.send_period = 1.0 / send_hz
        self.control_period = 1.0 / control_hz
        self.affinity_mask = affinity_mask
        self.control_affinity_mask = affinity_mask if control_affinity_mask is None else control_affinity_mask
        self.recv_timeout_s = recv_timeout_s
        self.record_stats = record_stats
        self.stats_cap = stats_cap

        self.sock = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if sock is None:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 22)
            self.sock.bind(bind_addr)
        self.sock.settimeout(recv_timeout_s)
        if IS_WINDOWS:
            try:
                import ctypes
                ws2 = ctypes.WinDLL('ws2_32', use_last_error=True)
                inbuf = ctypes.c_uint32(0)
                got = ctypes.c_uint32(0)
                ws2.WSAIoctl(ctypes.c_size_t(int(self.sock.fileno())), 0x9800000C,
                             ctypes.byref(inbuf), ctypes.sizeof(inbuf),
                             None, 0, ctypes.byref(got), None, None)
            except Exception:
                pass

        self._ring = SendTimeRing(ring_size)
        self._ring_lock = threading.Lock()
        self._next_seq = start_seq & UINT32_MASK
        self._last_valid_seq: Optional[int] = None

        self._state_lock = threading.Lock()
        self._latest: Optional[PipelineState] = None
        self._state_version = 0         # bumps on every accepted packet
        self._consumed_version = 0
        self._generation = 0

        self.stats = PipelineStats()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self.thread_errors: List[BaseException] = []

    # ------------------------------------------------------------------ public API
    @property
    def queue_generation(self) -> int:
        return self._generation

    @property
    def last_valid_seq(self) -> Optional[int]:
        return self._last_valid_seq

    def invalidate_control_queue(self) -> int:
        """Discard any state not yet delivered to the control callback. Returns the new generation."""
        with self._state_lock:
            self._generation += 1
            self._latest = None
            self._consumed_version = self._state_version
            return self._generation

    def latest_state(self) -> Optional[PipelineState]:
        with self._state_lock:
            return self._latest

    def start(self) -> "UdpPipeline":
        if self._threads:
            raise RuntimeError("already started")
        self._stop.clear()
        for name, fn in (("udp-recv", self._recv_loop), ("udp-send", self._send_loop),
                         ("udp-ctrl", self._control_loop)):
            t = threading.Thread(target=self._guard(fn), name=name, daemon=True)
            self._threads.append(t)
        for t in self._threads:
            t.start()
        return self

    def stop(self, timeout: float = 2.0) -> bool:
        """Stop all threads; returns True if every thread joined within ``timeout``."""
        self._stop.set()
        deadline = time.monotonic() + timeout
        ok = True
        for t in self._threads:
            t.join(max(0.0, deadline - time.monotonic()))
            ok &= not t.is_alive()
        self._threads = []
        return ok

    def close(self) -> None:
        self.stop()
        try:
            self.sock.close()
        except OSError:
            pass

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ packet handling (testable)
    def handle_packet(self, data: bytes, now: Optional[float] = None) -> bool:
        """Validate one response datagram; returns True if accepted as the newest state."""
        parsed = unpack_response(data)
        if parsed is None:
            self.stats.dropped_malformed += 1
            return False
        seq, boxes = parsed
        if self._last_valid_seq is not None and not seq_newer(seq, self._last_valid_seq):
            self.stats.dropped_stale += 1
            return False
        with self._ring_lock:
            entry = self._ring.get(seq)
        if entry is None:
            self.stats.dropped_unknown += 1
            return False
        t_send, send_gen = entry
        now = time.perf_counter() if now is None else now
        delay = now - t_send
        self._last_valid_seq = seq
        with self._state_lock:
            if send_gen != self._generation:
                # frame was captured before invalidate_control_queue(): never feed it to control
                self.stats.control_skipped_invalidated += 1
                return False
            self._state_version += 1
            self._latest = PipelineState(seq, boxes, t_send, now, delay, self._generation)
        self.stats.received += 1
        if self.record_stats and len(self.stats.delays) < self.stats_cap:
            self.stats.delays.append(delay)
        return True

    def record_send(self, seq: int, t_send: float) -> None:
        """Register seq -> (t_send, current queue_generation) in the ring table."""
        with self._ring_lock:
            self._ring.put(seq & UINT32_MASK, t_send, self._generation)

    def take_state(self) -> Tuple[Optional[PipelineState], bool]:
        """Return (latest_state, is_new) for the control loop; respects queue_generation."""
        with self._state_lock:
            st = self._latest
            if st is not None and st.generation != self._generation:
                self.stats.control_skipped_invalidated += 1
                return None, False
            is_new = self._state_version != self._consumed_version
            self._consumed_version = self._state_version
            return st, is_new

    # ------------------------------------------------------------------ thread bodies
    def _guard(self, fn):
        def run():
            try:
                fn()
            except BaseException as e:  # surface to tests / caller
                self.thread_errors.append(e)
                self._stop.set()
        return run

    def _send_loop(self) -> None:
        set_current_thread_affinity(self.affinity_mask)
        timer = HighResTimer()
        try:
            period = self.send_period
            next_t = time.perf_counter()
            last = None
            header = self.header
            endian = self.header_endian
            hdr = bytearray(header.size)
            packet_encoder = getattr(self.encoder, "encode_packet", None)
            pass_endian = False
            if packet_encoder is not None:
                pass_endian = _accepts_kwarg(packet_encoder, "header_endian")
                if not pass_endian and endian != "<":
                    packet_encoder = None   # legacy encode_packet is "<II"-only: use generic path
            while not self._stop.is_set():
                timer.sleep_until(next_t, self._stop)
                if self._stop.is_set():
                    break
                now = time.perf_counter()
                if self.record_stats and last is not None and len(self.stats.send_intervals) < self.stats_cap:
                    self.stats.send_intervals.append(now - last)
                last = now
                frame = self.frame_provider()
                seq = self._next_seq
                if packet_encoder is not None:
                    # zero-copy path: header + JPEG already contiguous in a reusable slot
                    if pass_endian:
                        packet = packet_encoder(frame, seq, header_endian=endian)
                    else:
                        packet = packet_encoder(frame, seq)
                else:
                    payload = self.encoder(frame)
                    if payload is None:
                        packet = None
                    else:
                        header.pack_into(hdr, 0, seq, len(payload))
                        packet = b"".join((hdr, payload))
                if packet is None:
                    self.stats.send_errors += 1
                else:
                    t_send = time.perf_counter()
                    self.record_send(seq, t_send)
                    try:
                        self.sock.sendto(packet, self.server_addr)
                        self.stats.sent += 1
                    except OSError:
                        self.stats.send_errors += 1
                    self._next_seq = (seq + 1) & UINT32_MASK
                next_t += period
                # fell behind by more than one period: re-anchor instead of bursting
                if time.perf_counter() - next_t > period:
                    next_t = time.perf_counter() + period
        finally:
            timer.close()

    def _recv_loop(self) -> None:
        set_current_thread_affinity(self.affinity_mask)
        buf = bytearray(MAX_DATAGRAM)
        view = memoryview(buf)
        while not self._stop.is_set():
            try:
                n, _ = self.sock.recvfrom_into(buf)
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    break
                continue  # e.g. WSAECONNRESET from ICMP port unreachable
            self.handle_packet(bytes(view[:n]))

    def _control_loop(self) -> None:
        set_current_thread_affinity(self.control_affinity_mask)
        timer = HighResTimer()
        try:
            period = self.control_period
            next_t = time.perf_counter() + period
            last = time.perf_counter()
            while not self._stop.is_set():
                timer.sleep_until(next_t, self._stop)
                if self._stop.is_set():
                    break
                now = time.perf_counter()
                dt = now - last
                last = now
                if self.record_stats and len(self.stats.control_intervals) < self.stats_cap:
                    self.stats.control_intervals.append(dt)
                st, _ = self.take_state()
                if self.on_control_tick is not None:
                    self.on_control_tick(st, None if st is None else st.delay_s, dt)
                self.stats.control_ticks += 1
                next_t += period
                if now - next_t > period:
                    next_t = now + period
        finally:
            timer.close()
