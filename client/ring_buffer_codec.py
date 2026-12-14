"""ring_buffer_codec.py — zero-allocation frame ring buffer + reusable-output JPEG encoder.

* ReusableFrameBuffer : N pre-allocated ``bytearray`` slots exposed through ``memoryview`` /
  NumPy views. Steady-state per-frame heap allocation of the 1.6 MB BGRA frame is zero.
* TurboJpegEncoder    : PyTurboJPEG (BGRA in, YUV 4:2:0, encodes *directly* into a reusable
  slot via ``dst=``) with automatic fall-back to ``cv2.imencode`` (output copied into the slot).
  ``encode_packet`` writes the UDP header in front of the JPEG in the same slot so the packet can
  be handed to ``socket.sendto`` without any join/concatenation.
* gc_allocation_benchmark : naive-vs-reusable comparison over N frames (tracemalloc + GC stats).
"""
from __future__ import annotations

import gc
import struct
import threading
import time
import tracemalloc
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HEADER = struct.Struct("<II")  # default wire header (seq, payload_len); matches udp_pipeline.HEADER
HEADER_SIZE = HEADER.size       # fixed 8-byte offset of the JPEG payload inside a packet slot

# Pre-built header codecs, one per supported byte order ("<" little, ">" / "!" big / network).
# Looked up per frame -> no per-call Struct construction.
HEADER_STRUCTS: Dict[str, struct.Struct] = {e: struct.Struct(e + "II") for e in ("<", ">", "!")}


def header_struct(endian: str = "<") -> struct.Struct:
    """Return the cached ``(seq, payload_len)`` header Struct for byte order ``endian``.

    ``"<"`` = little-endian (default, internal wire format); ``"!"`` / ``">"`` = big-endian
    (network order, for external ``!II`` servers). Raises ValueError for anything else.
    """
    try:
        return HEADER_STRUCTS[endian]
    except (KeyError, TypeError):
        raise ValueError(f"header_endian must be one of '<', '>', '!' (got {endian!r})") from None


# =========================================================================== ring buffer
class ReusableFrameBuffer:
    """Fixed ring of ``n_slots`` pre-allocated byte slots of ``slot_bytes`` each.

    A slot handed out by ``acquire`` / ``write`` stays valid until the ring wraps around
    (``n_slots`` later acquisitions); size ``n_slots`` >= number of frames simultaneously in flight.
    """

    def __init__(self, slot_bytes: int, n_slots: int = 4):
        if slot_bytes <= 0 or n_slots <= 0:
            raise ValueError("slot_bytes and n_slots must be > 0")
        self.slot_bytes = int(slot_bytes)
        self.n_slots = int(n_slots)
        self._store = bytearray(self.slot_bytes * self.n_slots)
        self._mv = memoryview(self._store)
        self._slots = [self._mv[i * self.slot_bytes:(i + 1) * self.slot_bytes] for i in range(self.n_slots)]
        self._next = 0
        self._lock = threading.Lock()
        self.acquired = 0

    def acquire(self) -> Tuple[int, memoryview]:
        """Return (slot_index, full writable memoryview of the slot); advances the ring."""
        with self._lock:
            i = self._next
            self._next = (i + 1) % self.n_slots
            self.acquired += 1
        return i, self._slots[i]

    def slot(self, index: int) -> memoryview:
        return self._slots[index]

    def write(self, data) -> memoryview:
        """Copy ``data`` (any buffer) into the next slot; returns a view of exactly len(data) bytes."""
        src = memoryview(data).cast("B")
        n = src.nbytes
        if n > self.slot_bytes:
            raise ValueError(f"frame of {n} bytes exceeds slot size {self.slot_bytes}")
        _, mv = self.acquire()
        mv[:n] = src
        return mv[:n]

    def as_ndarray(self, view: memoryview, shape, dtype=np.uint8) -> np.ndarray:
        """Zero-copy NumPy view onto (part of) a slot."""
        return np.frombuffer(view, dtype=dtype, count=int(np.prod(shape))).reshape(shape)

    def ndarray_slot(self, shape, dtype=np.uint8) -> Tuple[int, np.ndarray]:
        i, mv = self.acquire()
        return i, self.as_ndarray(mv, shape, dtype)


# =========================================================================== encoder
class TurboJpegEncoder:
    """Thread-safe JPEG encoder writing into a reusable ring of output slots.

    backend: "auto" (PyTurboJPEG if importable & library loads, else OpenCV), "turbojpeg", "cv2".
    The returned memoryview stays valid for ``n_slots - 1`` further encode calls.
    """

    def __init__(self, quality: int = 80, subsample: str = "420", backend: str = "auto",
                 n_slots: int = 4, max_bytes: int = 2 * 1024 * 1024, header_endian: str = "<"):
        self.quality = int(quality)
        self.header_endian = header_endian
        self._header = header_struct(header_endian)
        self.subsample = subsample
        self._lock = threading.Lock()
        self._out = ReusableFrameBuffer(max_bytes + HEADER_SIZE, n_slots)
        # per-slot payload views at the fixed 8-byte header offset, built once
        self._payload_views = [self._out.slot(i)[HEADER_SIZE:] for i in range(self._out.n_slots)]
        self._cv2_params = None
        self._bgr_scratch: Optional[np.ndarray] = None
        self._tj = None
        self.backend = None
        if backend in ("auto", "turbojpeg"):
            try:
                import turbojpeg as _tjmod  # noqa: F401
                from turbojpeg import TurboJPEG
                self._tj = TurboJPEG()
                self._tjmod = _tjmod
                self.backend = "turbojpeg"
            except Exception:
                if backend == "turbojpeg":
                    raise
        if self.backend is None:
            import cv2  # noqa: F401
            self._cv2 = cv2
            self.backend = "cv2"

    # ---------------------------------------------------------------- internals
    def _tj_params(self, frame: np.ndarray):
        m = self._tjmod
        ch = 1 if frame.ndim == 2 else frame.shape[2]
        pf = {1: m.TJPF_GRAY, 3: m.TJPF_BGR, 4: m.TJPF_BGRA}[ch]
        ss = m.TJSAMP_GRAY if ch == 1 else {"420": m.TJSAMP_420, "422": m.TJSAMP_422,
                                             "444": m.TJSAMP_444}[self.subsample]
        return pf, ss

    def _encode_into(self, frame: np.ndarray, dst: memoryview) -> int:
        if self.backend == "turbojpeg":
            pf, ss = self._tj_params(frame)
            _, n = self._tj.encode(frame, quality=self.quality, pixel_format=pf,
                                   jpeg_subsample=ss, dst=dst)
            return int(n)
        cv2 = self._cv2
        img = frame
        if frame.ndim == 3 and frame.shape[2] == 4:
            if self._bgr_scratch is None or self._bgr_scratch.shape[:2] != frame.shape[:2]:
                self._bgr_scratch = np.empty(frame.shape[:2] + (3,), np.uint8)
            cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR, dst=self._bgr_scratch)
            img = self._bgr_scratch
        params = self._cv2_params
        if params is None:
            params = [cv2.IMWRITE_JPEG_QUALITY, self.quality]
            if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR"):
                params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                           {"420": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
                            "422": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422,
                            "444": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444}[self.subsample]]
            self._cv2_params = params
        ok, enc = cv2.imencode(".jpg", img, params)
        if not ok:
            raise RuntimeError("cv2.imencode failed")
        n = enc.nbytes
        if n > dst.nbytes:
            raise ValueError("encoded frame exceeds slot size")
        dst[:n] = memoryview(enc).cast("B")
        return n

    # ---------------------------------------------------------------- public API
    def encode(self, frame: np.ndarray) -> memoryview:
        """Encode to JPEG; returns a memoryview into a reusable slot (no per-frame bytes object
        with the turbojpeg backend)."""
        frame = np.ascontiguousarray(frame)
        with self._lock:
            i, mv = self._out.acquire()
            n = self._encode_into(frame, self._payload_views[i])
            return mv[HEADER_SIZE:HEADER_SIZE + n]

    __call__ = encode

    def encode_packet(self, frame: np.ndarray, seq: int, header_endian: Optional[str] = None) -> memoryview:
        """Zero-allocation packet path.

        Acquires a pre-allocated ``bytearray`` slot, encodes the JPEG directly at the fixed
        ``HEADER_SIZE`` (8-byte) offset, then ``pack_into`` writes ``[seq, payload_len]`` in front
        of it in the same slot. The returned memoryview is a complete datagram that can be passed
        straight to ``sock.sendto`` -- no ``header + payload`` concatenation / bytes copy.

        ``header_endian`` overrides the encoder default (``"<"`` little, ``"!"``/``">"`` big).
        The view stays valid for ``n_slots - 1`` further encode calls.
        """
        hdr = self._header if header_endian is None else header_struct(header_endian)
        frame = np.ascontiguousarray(frame)
        with self._lock:
            i, mv = self._out.acquire()
            n = self._encode_into(frame, self._payload_views[i])
            hdr.pack_into(mv, 0, seq & 0xFFFFFFFF, n)
            return mv[:HEADER_SIZE + n]

    def encode_bytes(self, frame: np.ndarray) -> bytes:
        """Convenience (allocating) variant."""
        return bytes(self.encode(frame))


class AdaptiveTurboJpegEncoder(TurboJpegEncoder):
    """支持阶梯自适应降质与 30 帧记忆迟滞回升的零分配 UDP JPEG 编码器。

    - 针对目标游戏复杂草地等高熵帧：若主画质 (默认 Q65) 编出来超过 max_packet_bytes (<=65507),
      立即在同一个 slot 内按 Q65 -> Q60 -> Q55 -> Q50 降档重编，彻底避免 sendto 报 WSAEMSGSIZE 10040 整帧丢弃；
    - 记忆当前安全档位，连续 recover_frames(30) 帧低于 80% 上限时才上探一档回升，避免每帧重复编两次。
    """

    def __init__(
        self,
        quality: int = 65,
        fallback_quality: int = 50,
        subsample: str = "420",
        backend: str = "auto",
        n_slots: int = 4,
        max_bytes: int = 2 * 1024 * 1024,
        header_endian: str = "!",
        max_packet_bytes: int = 65000,
        recover_frames: int = 30,
        ladder: Sequence[int] = (65, 60, 55, 50),
    ):
        super().__init__(
            quality=quality,
            subsample=subsample,
            backend=backend,
            n_slots=n_slots,
            max_bytes=max_bytes,
            header_endian=header_endian,
        )
        self.base_quality = max(10, min(100, int(quality)))
        self.fallback_quality = max(10, min(100, int(fallback_quality)))
        self.max_packet_bytes = max(1024, min(65507, int(max_packet_bytes)))
        self.recover_frames = max(1, int(recover_frames))
        cands = sorted(
            {int(q) for q in tuple(ladder) + (self.base_quality, self.fallback_quality)
             if self.fallback_quality <= int(q) <= self.base_quality},
            reverse=True,
        )
        self.ladder: List[int] = cands if cands else [self.base_quality]
        self.current_quality: int = self.ladder[0]
        self._recover_streak: int = 0
        self.last_payload_bytes: int = 0
        self.downgrades: int = 0
        self.oversize_drops: int = 0

    def reset_quality_memo(self) -> None:
        self.current_quality = self.ladder[0]
        self._recover_streak = 0

    def encode_packet(self, frame: np.ndarray, seq: int, header_endian: Optional[str] = None) -> Optional[memoryview]:
        hdr = self._header if header_endian is None else header_struct(header_endian)
        frame = np.ascontiguousarray(frame)
        max_payload = self.max_packet_bytes - HEADER_SIZE

        cur = self.current_quality
        try_order = [cur] + [q for q in self.ladder if q < cur]
        if not try_order:
            try_order = [self.ladder[-1]]

        with self._lock:
            i, mv = self._out.acquire()
            pv = self._payload_views[i]
            orig_q = self.quality
            chosen_q = try_order[-1]
            chosen_n = 0
            try:
                for q in try_order:
                    self.quality = q
                    self._cv2_params = None
                    n = self._encode_into(frame, pv)
                    chosen_q = q
                    chosen_n = n
                    if n <= max_payload:
                        break
            finally:
                self.quality = orig_q

            if chosen_n <= 0 or chosen_n > max_payload:
                self.oversize_drops += 1
                self._recover_streak = 0
                return None

            self.last_payload_bytes = chosen_n
            if chosen_q < cur:
                self.current_quality = chosen_q
                self._recover_streak = 0
                self.downgrades += 1
            elif chosen_q < self.ladder[0] and chosen_n <= int(max_payload * 0.78):
                # ~50KB 以下连续 30 帧才回升一档
                self._recover_streak += 1
                if self._recover_streak >= self.recover_frames:
                    higher = [q for q in self.ladder if q > chosen_q]
                    if higher:
                        self.current_quality = min(higher)
                    self._recover_streak = 0
            else:
                self._recover_streak = 0

            hdr.pack_into(mv, 0, seq & 0xFFFFFFFF, chosen_n)
            return mv[:HEADER_SIZE + chosen_n]


# =========================================================================== GC / allocation benchmark
def _gc_collections() -> int:
    return sum(s["collections"] for s in gc.get_stats())


def gc_allocation_benchmark(n_frames: int = 3000, shape=(640, 640, 4), quality: int = 80,
                            backend: str = "auto", encode: bool = True,
                            source: Optional[np.ndarray] = None) -> Dict[str, Dict[str, float]]:
    """Compare a naive capture->encode loop against the reusable-buffer loop.

    naive    : per frame ``bytes(src)`` (what ``PyBytes::new`` does in the capture layer, 1.6 MB),
               ``np.frombuffer``, ``encoder -> bytes``, ``header + payload`` concatenation.
    reusable : copy into a ``ReusableFrameBuffer`` slot, zero-copy NumPy view,
               ``TurboJpegEncoder.encode_packet`` into a reusable slot.

    Returns per-variant: net heap growth (bytes, tracemalloc current after - before),
    transient peak above baseline, GC collections triggered, and mean per-frame time.
    """
    if source is None:
        rng = np.random.default_rng(0)
        # smooth-ish synthetic content so JPEG size is realistic (not pure noise)
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        base = ((xx * 3 + yy * 2) % 256).astype(np.uint8)
        source = np.empty(shape, np.uint8)
        for c in range(shape[2]):
            source[..., c] = base
        source[::7, ::5] = rng.integers(0, 255, size=source[::7, ::5].shape, dtype=np.uint8)
    source = np.ascontiguousarray(source)
    src_mv = memoryview(source).cast("B")
    nbytes = source.nbytes

    enc = TurboJpegEncoder(quality=quality, backend=backend) if encode else None

    def naive_once(seq: int):
        raw = bytes(src_mv)                                   # 1.6 MB PyBytes per frame
        frame = np.frombuffer(raw, np.uint8).reshape(shape)
        if enc is not None:
            payload = enc.encode_bytes(frame)
            pkt = HEADER.pack(seq, len(payload)) + payload    # extra concat copy
            return len(pkt)
        return len(raw)

    ring = ReusableFrameBuffer(nbytes, n_slots=3)

    def reusable_once(seq: int):
        _, mv = ring.acquire()
        mv[:nbytes] = src_mv                                  # copy into pre-allocated slot
        frame = np.frombuffer(mv, np.uint8, count=nbytes).reshape(shape)
        if enc is not None:
            return enc.encode_packet(frame, seq).nbytes
        return nbytes

    results: Dict[str, Dict[str, float]] = {}
    for name, fn in (("naive", naive_once), ("reusable", reusable_once)):
        for i in range(20):  # warm-up: lazily-created caches, scratch buffers
            fn(i)
        gc.collect()
        tracemalloc.start()
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        gc0 = _gc_collections()
        t0 = time.perf_counter()
        for i in range(n_frames):
            fn(i)
        dt = time.perf_counter() - t0
        after, peak = tracemalloc.get_traced_memory()
        gc1 = _gc_collections()
        tracemalloc.stop()
        results[name] = {
            "frames": n_frames,
            "net_heap_growth_bytes": after - before,
            "peak_transient_bytes": peak - before,
            "gc_collections": gc1 - gc0,
            "mean_ms_per_frame": dt / n_frames * 1e3,
            "frame_bytes": nbytes,
            "backend": enc.backend if enc else "none",
        }
    return results


if __name__ == "__main__":  # pragma: no cover
    import json
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    print(json.dumps(gc_allocation_benchmark(n), indent=2))
