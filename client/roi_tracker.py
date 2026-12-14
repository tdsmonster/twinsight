"""roi_tracker.py — ROI two-stage windowing, hysteresis multi-box selection and scale gain presets.

Pure Python / NumPy, no hardware dependencies.

* ``RoiWindowManager``      full-frame search (e.g. 640x640) <-> local ROI tracking (320x320 / 416x416)
                            with integer window origins, so ROI <-> global mapping is an exact
                            integer offset (round-trip error == 0 px for pixel coordinates).
* ``HysteresisTargetSelector`` picks one box among several candidates (nested parent/child boxes or
                            two nearby targets) with a centre-distance hysteresis radius (default
                            80 px) so the choice does not flip between candidates frame to frame.
* ``ScaleGainPresets``      named ``PhaseCalibrator`` gain ``K`` presets per scale/window size,
                            O(1) switching and atomic JSON persistence.

Box convention (same as ``udp_pipeline.Box``): ``(cx, cy, w, h, *extra)`` — centre x/y, width,
height, then any extra fields (score, cls, ...) which are passed through untouched.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

Box = Sequence[float]
Gain = Union[float, Tuple[float, float]]

MODE_FULL = "full"
MODE_ROI = "roi"


# ============================================================================ geometry helpers
def _box_xyxy(b: Box) -> Tuple[float, float, float, float]:
    cx, cy, w, h = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5


def _xyxy_box(x0: float, y0: float, x1: float, y1: float, extra: Sequence) -> tuple:
    return ((x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0) + tuple(extra)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _size2(v: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(v, (int, np.integer)):
        w = h = int(v)
    else:
        w, h = (int(x) for x in v)
    if w <= 0 or h <= 0:
        raise ValueError(f"size must be positive (got {v!r})")
    return w, h


@dataclass(frozen=True)
class Window:
    """Immutable capture window in global (full-frame) pixel coordinates.

    ``x0``/``y0`` are integers, so mapping is an exact integer translation. Keep the ``Window``
    a frame was captured with (e.g. keyed by ``seq``) and pass it to ``to_global_coords`` when the
    detection for that frame arrives — the manager may have moved on to a newer window by then.
    """
    x0: int
    y0: int
    w: int
    h: int
    mode: str

    @property
    def x1(self) -> int:
        return self.x0 + self.w

    @property
    def y1(self) -> int:
        return self.y0 + self.h

    @property
    def center(self) -> Tuple[float, float]:
        return self.x0 + self.w * 0.5, self.y0 + self.h * 0.5

    def to_global(self, box: Box, clamp: bool = True) -> tuple:
        """ROI-local box -> global box. With ``clamp`` the box edges are first clipped to the window
        (a detector may report boxes that overhang the crop), so the result never leaves the
        window and therefore never leaves the full frame."""
        x0, y0, x1, y1 = _box_xyxy(box)
        if clamp:
            x0, x1 = _clamp(x0, 0.0, self.w), _clamp(x1, 0.0, self.w)
            y0, y1 = _clamp(y0, 0.0, self.h), _clamp(y1, 0.0, self.h)
        return _xyxy_box(x0 + self.x0, y0 + self.y0, x1 + self.x0, y1 + self.y0, box[4:])

    def to_local(self, box: Box, clamp: bool = False) -> tuple:
        """Global box -> ROI-local box (inverse of ``to_global``)."""
        x0, y0, x1, y1 = _box_xyxy(box)
        x0, x1, y0, y1 = x0 - self.x0, x1 - self.x0, y0 - self.y0, y1 - self.y0
        if clamp:
            x0, x1 = _clamp(x0, 0.0, self.w), _clamp(x1, 0.0, self.w)
            y0, y1 = _clamp(y0, 0.0, self.h), _clamp(y1, 0.0, self.h)
        return _xyxy_box(x0, y0, x1, y1, box[4:])

    def point_to_global(self, x: float, y: float) -> Tuple[float, float]:
        return x + self.x0, y + self.y0

    def point_to_local(self, x: float, y: float) -> Tuple[float, float]:
        return x - self.x0, y - self.y0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


# ============================================================================ RoiWindowManager
class RoiWindowManager:
    """Two-stage capture window: full-frame search <-> local ROI tracking.

    State machine (call ``update`` once per detection result):

    * ``full``: each frame with a valid target increments a streak; after ``acquire_frames``
      consecutive valid frames switch to ``roi`` centred on the target (``center_on="target"``)
      or on the frame centre (``center_on="screen"``). A frame without target resets the streak.
    * ``roi``: a valid target refreshes ``last_seen``; with ``center_on="target"`` the window is
      re-centred on it once it drifts more than ``recenter_px`` from the window centre (deadband
      avoids moving the crop every frame for 1-2 px jitter). If no valid target was seen for
      ``lost_timeout_s`` the manager falls back to ``full``.

    Window origins are integers clamped to ``[0, full - roi]`` so the ROI never leaves the frame.
    Targets are passed in **global** coordinates (map detections with the window of the frame
    they came from: ``window.to_global(box)``).
    """

    ALLOWED_ROI = ((320, 320), (416, 416))

    def __init__(self, full_size: Union[int, Sequence[int]] = 640,
                 roi_size: Union[int, Sequence[int]] = 320,
                 acquire_frames: int = 3, lost_timeout_s: float = 0.07,
                 center_on: str = "target", recenter_px: float = 32.0,
                 min_score: float = 0.0, strict_sizes: bool = False):
        self.full_w, self.full_h = _size2(full_size)
        self.roi_w, self.roi_h = _size2(roi_size)
        if self.roi_w > self.full_w or self.roi_h > self.full_h:
            raise ValueError("roi_size must not exceed full_size")
        if strict_sizes and (self.roi_w, self.roi_h) not in self.ALLOWED_ROI:
            raise ValueError(f"roi_size must be one of {self.ALLOWED_ROI}")
        if acquire_frames < 1:
            raise ValueError("acquire_frames must be >= 1")
        if lost_timeout_s < 0:
            raise ValueError("lost_timeout_s must be >= 0")
        if center_on not in ("target", "screen"):
            raise ValueError("center_on must be 'target' or 'screen'")
        self.acquire_frames = int(acquire_frames)
        self.lost_timeout_s = float(lost_timeout_s)
        self.center_on = center_on
        self.recenter_px = float(recenter_px)
        self.min_score = float(min_score)
        self._lock = threading.Lock()
        self._full = Window(0, 0, self.full_w, self.full_h, MODE_FULL)
        self._window = self._full
        self._streak = 0
        self._last_seen: Optional[float] = None
        self.switches_to_roi = 0
        self.switches_to_full = 0

    # ------------------------------------------------------------------ properties
    @property
    def mode(self) -> str:
        return self._window.mode

    @property
    def window(self) -> Window:
        """Current capture window (immutable snapshot; safe to keep alongside a frame seq)."""
        return self._window

    @property
    def full_window(self) -> Window:
        return self._full

    @property
    def streak(self) -> int:
        return self._streak

    # ------------------------------------------------------------------ geometry
    def clamp_origin(self, x0: float, y0: float) -> Tuple[int, int]:
        """Round to integer pixels and clamp so the ROI lies fully inside the full frame."""
        xi = int(math.floor(x0 + 0.5))
        yi = int(math.floor(y0 + 0.5))
        return (int(_clamp(xi, 0, self.full_w - self.roi_w)),
                int(_clamp(yi, 0, self.full_h - self.roi_h)))

    def roi_centered_at(self, cx: float, cy: float) -> Window:
        x0, y0 = self.clamp_origin(cx - self.roi_w * 0.5, cy - self.roi_h * 0.5)
        return Window(x0, y0, self.roi_w, self.roi_h, MODE_ROI)

    def to_global_coords(self, roi_box: Box, window: Optional[Window] = None,
                         clamp: bool = True) -> tuple:
        """ROI-local box -> global box using ``window`` (default: the current window)."""
        return (window or self._window).to_global(roi_box, clamp=clamp)

    def to_roi_coords(self, global_box: Box, window: Optional[Window] = None,
                      clamp: bool = False) -> tuple:
        return (window or self._window).to_local(global_box, clamp=clamp)

    def clamp_box_to_frame(self, box: Box) -> tuple:
        """Clip a global box to the full frame."""
        return self._full.to_global(box, clamp=True)

    # ------------------------------------------------------------------ state machine
    def _valid(self, target: Optional[Box]) -> bool:
        if target is None:
            return False
        if len(target) < 4 or not all(math.isfinite(float(v)) for v in target[:4]):
            return False
        if float(target[2]) <= 0 or float(target[3]) <= 0:
            return False
        if len(target) > 4 and float(target[4]) < self.min_score:
            return False
        return True

    def update(self, target: Optional[Box], now: Optional[float] = None) -> Window:
        """Feed the selected target (global coords) or ``None``; returns the window to capture next."""
        now = time.perf_counter() if now is None else now
        with self._lock:
            w = self._window
            if self._valid(target):
                cx, cy = float(target[0]), float(target[1])
                self._last_seen = now
                if w.mode == MODE_FULL:
                    self._streak += 1
                    if self._streak >= self.acquire_frames:
                        self._window = self._roi_for(cx, cy)
                        self.switches_to_roi += 1
                else:
                    self._streak += 1
                    if self.center_on == "target":
                        wcx, wcy = w.center
                        if math.hypot(cx - wcx, cy - wcy) > self.recenter_px:
                            self._window = self.roi_centered_at(cx, cy)
            else:
                if w.mode == MODE_FULL:
                    self._streak = 0
                elif self._last_seen is None or now - self._last_seen >= self.lost_timeout_s:
                    self._fall_back()
            return self._window

    def _roi_for(self, cx: float, cy: float) -> Window:
        if self.center_on == "screen":
            return self.roi_centered_at(self.full_w * 0.5, self.full_h * 0.5)
        return self.roi_centered_at(cx, cy)

    def _fall_back(self) -> None:
        self._window = self._full
        self._streak = 0
        self.switches_to_full += 1

    def tick(self, now: Optional[float] = None) -> Window:
        """Timeout check without a new detection (e.g. from the control loop)."""
        now = time.perf_counter() if now is None else now
        with self._lock:
            if (self._window.mode == MODE_ROI and self._last_seen is not None
                    and now - self._last_seen >= self.lost_timeout_s):
                self._fall_back()
            return self._window

    def force_full(self) -> Window:
        with self._lock:
            if self._window.mode == MODE_ROI:
                self._fall_back()
            self._streak = 0
            return self._window

    def reset(self) -> None:
        with self._lock:
            self._window = self._full
            self._streak = 0
            self._last_seen = None

    # ------------------------------------------------------------------ capture helpers
    def crop(self, frame: np.ndarray, window: Optional[Window] = None,
             out: Optional[np.ndarray] = None) -> np.ndarray:
        """Crop ``frame`` (full_h x full_w [x C]) to ``window``.

        Without ``out`` returns a (non-contiguous) view — no copy. With ``out`` (pre-allocated,
        shape ``(win.h, win.w, ...)``) copies into it and returns it: a contiguous buffer an
        encoder can consume with zero per-frame allocation.
        """
        w = window or self._window
        if frame.shape[0] < self.full_h or frame.shape[1] < self.full_w:
            raise ValueError(f"frame {frame.shape[:2]} smaller than full_size {(self.full_h, self.full_w)}")
        view = frame[w.y0:w.y1, w.x0:w.x1]
        if out is None:
            return view
        if out.shape[:2] != (w.h, w.w):
            raise ValueError(f"out shape {out.shape[:2]} != window {(w.h, w.w)}")
        np.copyto(out, view)
        return out


# ============================================================================ HysteresisTargetSelector
def _contains(parent: Box, child: Box, margin: float = 0.0) -> bool:
    px0, py0, px1, py1 = _box_xyxy(parent)
    cx0, cy0, cx1, cy1 = _box_xyxy(child)
    return (cx0 >= px0 - margin and cy0 >= py0 - margin and cx1 <= px1 + margin and cy1 <= py1 + margin)


class HysteresisTargetSelector:
    """Stable single-target choice among several candidate boxes.

    Rules (per ``select`` call, boxes in one consistent coordinate frame):

    1. **Nested boxes** — a candidate fully containing a smaller one (area ratio <=
       ``nest_area_ratio``) is a *parent*; with ``prefer_child`` the child is chosen instead.
       The child's position relative to its parent is remembered, so on a frame where only the
       parent is detected (child flickered out) the selector outputs the child position projected
       from the parent instead of jumping to the parent centre (``max_hold_frames`` frames).
    2. **Lock hysteresis** — while locked, only candidates whose centre is within
       ``hysteresis_px`` (default 80 px) of the locked centre are considered (closest wins). A
       different, possibly "better" target farther away can never steal the lock.
    3. **Loss** — if nothing is within the radius the last locked box is held for up to
       ``max_miss_frames`` frames (returned with ``held=True`` in ``last_info``); after that the
       lock is released and a new target is acquired by distance to ``ref`` (crosshair / window
       centre), score as tie-breaker.
    """

    def __init__(self, hysteresis_px: float = 80.0, prefer_child: bool = True,
                 nest_area_ratio: float = 0.8, nest_margin_px: float = 2.0,
                 max_miss_frames: int = 3, max_hold_frames: int = 6, min_score: float = 0.0):
        if hysteresis_px <= 0:
            raise ValueError("hysteresis_px must be > 0")
        self.hysteresis_px = float(hysteresis_px)
        self.prefer_child = bool(prefer_child)
        self.nest_area_ratio = float(nest_area_ratio)
        self.nest_margin_px = float(nest_margin_px)
        self.max_miss_frames = int(max_miss_frames)
        self.max_hold_frames = int(max_hold_frames)
        self.min_score = float(min_score)
        self.reset()

    def reset(self) -> None:
        self.locked: Optional[tuple] = None
        self._lock_is_child = False
        self._child_rel: Optional[Tuple[float, float, float, float]] = None   # child vs parent (normalised)
        self._miss = 0
        self._hold = 0
        self.switches = 0          # lock released after loss (only way the target can change)
        self.acquisitions = 0
        self.last_info: Dict[str, object] = {}

    # ------------------------------------------------------------------ helpers
    def _filter(self, candidates: Sequence[Box]) -> List[tuple]:
        out = []
        for b in candidates:
            if b is None or len(b) < 4:
                continue
            if float(b[2]) <= 0 or float(b[3]) <= 0:
                continue
            if len(b) > 4 and float(b[4]) < self.min_score:
                continue
            out.append(tuple(b))
        return out

    def _nesting(self, cands: List[tuple]) -> Tuple[List[int], Dict[int, int]]:
        """Return (indices of leaf candidates, child_index -> parent_index)."""
        n = len(cands)
        areas = [c[2] * c[3] for c in cands]
        parents: Dict[int, int] = {}
        is_parent = [False] * n
        for i in range(n):
            best = None
            for j in range(n):
                if i == j or areas[i] > areas[j] * self.nest_area_ratio:
                    continue
                if _contains(cands[j], cands[i], self.nest_margin_px):
                    if best is None or areas[j] < areas[best]:
                        best = j          # tightest enclosing parent
            if best is not None:
                parents[i] = best
                is_parent[best] = True
        if not self.prefer_child:
            return list(range(n)), parents
        return [i for i in range(n) if not is_parent[i]], parents

    @staticmethod
    def _dist(b: Box, x: float, y: float) -> float:
        return math.hypot(float(b[0]) - x, float(b[1]) - y)

    def _remember_child(self, child: tuple, parent: Optional[tuple]) -> None:
        if parent is None:
            self._child_rel = None
            return
        pw, ph = max(parent[2], 1e-6), max(parent[3], 1e-6)
        self._child_rel = ((child[0] - parent[0]) / pw, (child[1] - parent[1]) / ph,
                           child[2] / pw, child[3] / ph)

    def _project_child(self, parent: tuple) -> tuple:
        rx, ry, rw, rh = self._child_rel
        return (parent[0] + rx * parent[2], parent[1] + ry * parent[3],
                rw * parent[2], rh * parent[3]) + tuple(parent[4:])

    def _looks_like_parent(self, c: tuple) -> bool:
        """``c`` is (probably) the parent of the locked child: much larger and enclosing its centre."""
        lk = self.locked
        if c[2] * c[3] * self.nest_area_ratio < lk[2] * lk[3]:
            return False
        x0, y0, x1, y1 = _box_xyxy(c)
        return x0 <= lk[0] <= x1 and y0 <= lk[1] <= y1

    def _release(self) -> None:
        self.locked = None
        self._lock_is_child = False
        self._child_rel = None
        self._hold = 0
        self._miss = 0

    def _take(self, box: tuple, parent: Optional[tuple]) -> tuple:
        self._lock_is_child = parent is not None
        if parent is not None:
            self._remember_child(box, parent)
        self.locked = box
        self._miss = 0
        self._hold = 0
        return box

    # ------------------------------------------------------------------ main API
    def select(self, candidates: Sequence[Box], ref: Optional[Tuple[float, float]] = None) -> Optional[tuple]:
        """Choose one box. ``ref`` = reference point used for (re)acquisition (e.g. crosshair)."""
        cands = self._filter(candidates)
        leaves, parents = self._nesting(cands)
        info: Dict[str, object] = {"n": len(cands), "held": False, "projected": False, "acquired": False}
        self.last_info = info

        if self.locked is not None:
            lx, ly = float(self.locked[0]), float(self.locked[1])
            child_mode = self._lock_is_child and self._child_rel is not None
            near = []
            for i in leaves:
                d = self._dist(cands[i], lx, ly)
                if d < self.hysteresis_px and not (child_mode and self._looks_like_parent(cands[i])):
                    near.append((d, i))
            if near:
                _, i = min(near)
                return self._take(cands[i], cands[parents[i]] if i in parents else None)
            # locked on a child that flickered out while its parent is still detected:
            # follow the projected child position instead of jumping to the parent centre
            if child_mode:
                like = [c for c in cands if self._looks_like_parent(c)]
                if like:
                    par = min(like, key=lambda c: self._dist(self._project_child(c), lx, ly))
                    if self._hold < self.max_hold_frames:
                        box = self._project_child(par)
                        self.locked = box
                        self._hold += 1
                        self._miss = 0
                        info["projected"] = True
                        return box
                    # hold exhausted while parent is still present: smoothly transition to parent
                    self._release()
                    return self._take(par, None)
            self._miss += 1
            if self._miss <= self.max_miss_frames:
                info["held"] = True          # keep the lock, never jump to a far candidate
                return None
            self._release()
            self.switches += 1               # lock lost -> next acquisition may be another target

        if not leaves:
            return None
        if ref is None:
            i = max(leaves, key=lambda k: (cands[k][4] if len(cands[k]) > 4 else 0.0))
        else:
            rx, ry = ref
            i = min(leaves, key=lambda k: (self._dist(cands[k], rx, ry),
                                           -(cands[k][4] if len(cands[k]) > 4 else 0.0)))
        self.acquisitions += 1
        info["acquired"] = True
        self._child_rel = None
        return self._take(cands[i], cands[parents[i]] if i in parents else None)


# ============================================================================ ScaleGainPresets
class ScaleGainPresets:
    """Named gain presets ``K`` (``PhaseCalibrator`` output) per scale / window size.

    * ``select(name)`` / ``k`` are O(1) dict lookups — safe to call every control tick.
    * Values are a scalar ``K`` or a per-axis ``(Kx, Ky)`` tuple.
    * ``save`` writes JSON atomically (temp file + ``os.replace``); ``load`` restores it.
    """

    VERSION = 1

    def __init__(self, presets: Optional[Mapping[str, Gain]] = None, active: Optional[str] = None,
                 default_k: Gain = 1.0):
        self._lock = threading.Lock()
        self._presets: Dict[str, Gain] = {}
        self.default_k = self._norm(default_k)
        for name, k in (presets or {}).items():
            self._presets[str(name)] = self._norm(k)
        self._active = None
        self._k = self.default_k
        if active is not None:
            self.select(active)
        elif self._presets:
            self.select(next(iter(self._presets)))

    # ------------------------------------------------------------------ values
    @staticmethod
    def _norm(k) -> Gain:
        if isinstance(k, (list, tuple, np.ndarray)):
            if len(k) != 2:
                raise ValueError(f"per-axis gain must have 2 values (got {k!r})")
            kx, ky = float(k[0]), float(k[1])
            if not (math.isfinite(kx) and math.isfinite(ky)):
                raise ValueError(f"gain must be finite (got {k!r})")
            return (kx, ky)
        kf = float(k)
        if not math.isfinite(kf):
            raise ValueError(f"gain must be finite (got {k!r})")
        return kf

    @staticmethod
    def key_for(window_or_size) -> str:
        """Canonical preset name for a window / size: ``"640x640"``, ``"320x320"``..."""
        if isinstance(window_or_size, Window):
            return f"{window_or_size.w}x{window_or_size.h}"
        w, h = _size2(window_or_size)
        return f"{w}x{h}"

    def set(self, name: str, k: Gain) -> None:
        name = str(name)
        k = self._norm(k)
        with self._lock:
            self._presets[name] = k
            if self._active == name:
                self._k = k

    def set_from_calibrator(self, name: str, calibrator) -> Gain:
        """Store ``calibrator.gain()``. A per-axis result with one axis never excited (``nan``,
        e.g. only horizontal moves were calibrated) takes the other axis' value (isotropic)."""
        k = calibrator.gain()
        if k is None:
            raise ValueError("calibrator has no samples")
        if isinstance(k, tuple):
            kx, ky = k
            if math.isnan(kx) and math.isnan(ky):
                raise ValueError("calibrator produced no finite gain")
            k = (ky if math.isnan(kx) else kx, kx if math.isnan(ky) else ky)
        self.set(name, k)
        return self._presets[str(name)]

    def get(self, name: str, default: Optional[Gain] = None) -> Optional[Gain]:
        return self._presets.get(str(name), default)

    def remove(self, name: str) -> None:
        with self._lock:
            self._presets.pop(str(name))
            if self._active == str(name):
                self._active = None
                self._k = self.default_k

    def select(self, name) -> Gain:
        """O(1) switch of the active preset (accepts a name, a ``Window`` or a size)."""
        if not isinstance(name, str):
            name = self.key_for(name)
        with self._lock:
            k = self._presets[name]          # KeyError for unknown preset
            self._active = name
            self._k = k
            return k

    @property
    def active(self) -> Optional[str]:
        return self._active

    @property
    def k(self) -> Gain:
        return self._k

    def kxy(self) -> Tuple[float, float]:
        k = self._k
        return k if isinstance(k, tuple) else (k, k)

    def names(self) -> List[str]:
        return list(self._presets)

    def __contains__(self, name) -> bool:
        return str(name) in self._presets

    def __len__(self) -> int:
        return len(self._presets)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        def enc(k):
            return list(k) if isinstance(k, tuple) else k
        with self._lock:
            return {"version": self.VERSION, "active": self._active, "default_k": enc(self.default_k),
                    "presets": {n: enc(k) for n, k in self._presets.items()}}

    @classmethod
    def from_dict(cls, d: Mapping) -> "ScaleGainPresets":
        if int(d.get("version", 1)) != cls.VERSION:
            raise ValueError(f"unsupported presets version {d.get('version')!r}")
        return cls(d.get("presets", {}), active=d.get("active"), default_k=d.get("default_k", 1.0))

    def save(self, path: str) -> None:
        data = json.dumps(self.to_dict(), indent=1, sort_keys=True)
        d = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(prefix=".presets_", suffix=".tmp", dir=d)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: str) -> "ScaleGainPresets":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
