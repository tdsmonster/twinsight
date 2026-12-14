<div align="center">

# 🎯 TwinSight

**Dual-host, low-latency vision pipeline · 500 Hz closed-loop control**

Rust DXGI capture → TurboJPEG over UDP → nvJPEG + TensorRT + CUDA Graph → tracking & mouse control

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-DXGI%20DDA-B7410E?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![TensorRT](https://img.shields.io/badge/TensorRT-FP16%20%2B%20CUDA%20Graph-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[中文](README.md) | English

</div>

> **Status: final snapshot of a personal experiment.** Tuned for the author's two specific laptops (i7-13700HX + RTX 5060 Laptop ↔ Ryzen 9 5980HS + RTX 3050 Laptop). **Not plug-and-play.** Read [Hardware tuning](#-hardware-tuning-must-read) before copying any numbers.

---

## What it is

TwinSight splits the real-time vision loop across two Windows machines:

- **Client (gaming PC)**: Rust DXGI Desktop Duplication grabs the centre 640×640 region, TurboJPEG encodes it and sends it over UDP (~90 Hz); a 500 Hz closed-loop mouse controller runs in the same process.
- **Server (inference PC)**: the UDP thread only receives packets; nvJPEG decodes on GPU, a TensorRT FP16 engine + CUDA Graph runs detection, class-aware NMS packs the result and echoes `seq` back.

Measured end-to-end RTT in the author's setup is around 10 ms (server inference is 5–6 ms of that).

## Features

- **Rust DXGI Desktop Duplication capture** (PyO3 extension, `client/rust_capture/`): 3-slot ring buffer, always takes the latest frame, `DXGI_MAP_FLAG_DO_NOT_WAIT`.
- **TurboJPEG adaptive quality ladder**: BGRA → JPEG directly (Q65 → 60 → 55 → 50), auto step-down when the frame exceeds `max_payload` (65000 B), step-up after 30 stable frames.
- **UDP protocol v2 (SUN2)**: `seq` echo + length header; v1 frames still accepted. Three async threads: Sender / Receiver / Control (fixed 500 Hz).
- **All-GPU server pipeline**: preallocated buffers (`recvfrom_into`), nvJPEG decode into VRAM, in-place normalisation, TensorRT engine, CUDA Graph, single packed D2H + class-aware NMS.
- **Tracking & control**: 7-class IFF filter, head/body merging, multi-frame lock state machine, self-motion compensation, velocity feed-forward, 4-tick micro-step at 500 Hz, sub-pixel mouse residue; mouse backends: SendInput (default, no extra deps) / G HUB / Interception / serial.
- **F4 hot reload**: re-reads `config.ini` while running; hot fields apply immediately, cold fields are reported as "requires restart".

## Architecture

```text
Client (Windows · Python)                     Server (Windows · NVIDIA GPU)
─────────────────────────────                 ──────────────────────────────
Rust DXGI capture 640×640 BGRA                UDP recv thread (no decode)
        │                                             │
TurboJPEG Q65→50 adaptive                             ▼
        │  UDP: seq+len + JPEG (~29–40 KB)      nvJPEG → GPU normalize
        ▼                                             │
udp_pipeline: Sender/Receiver/Control          TensorRT FP16 + CUDA Graph
        │  reply: seq + boxes                          │
        ▼                                             ▼
hybrid_tracker → locking → compensation        class-aware NMS → reply
        ▼
500 Hz control · 4-tick micro step · mouse
```

## Measured numbers (author's hardware)

| Metric | Result | Conditions |
| :--- | :--- | :--- |
| Server per-frame total (nvJPEG + TRT + NMS) | p50 **5.22 ms**, p95 5.85 ms | RTX 3050 Laptop 4 GB, 640×640 FP16 + CUDA Graph, GPU locked 1700 MHz, 90 Hz pacing, 300 frames |
| Server, GPU not locked | mean 6.84 ms | same, GPU dropped to ~1086 MHz / 17.5 W |
| Server saturated throughput | 4.80 ms/frame → ~208 fps | locked 1700 MHz, 300 back-to-back frames |
| Client TurboJPEG encode | ~2.96 ms/frame on E-core, ~1.20 ms/frame on P-core | i7-13700HX, 640×640 BGRA→JPEG |
| End-to-end RTT (client stats) | p50 10.4 ms / p95 12.0 ms | 90 Hz capture |
| Network | ping avg 2 ms, 0 % loss; 29–40 KB/frame, ~18–34 Mbps | 1 Gbps Ethernet ↔ Wi-Fi 6 5 GHz (1201 Mbps link) |
| Capture rate | 90 Hz (other configs 75 Hz / 105 Hz) | `capture_fps` vs server frame time |

## Quick start

Requirements: client — Windows 10/11, Python 3.12, `numpy`, `opencv-python`, `turbojpeg`, Rust + `maturin` (for `rust_capture`); server — Windows, NVIDIA GPU (≥ 4 GB VRAM), `numpy`, `opencv-python`, CUDA `torch` + `torchvision`, `tensorrt`.

```bash
# Server
cd server
pip install numpy opencv-python torch torchvision tensorrt
# put your TensorRT engine(s) in server/models/ and set [AI] ai_model_name / ai_model_image_size
python server.py

# Client
cd client
pip install numpy opencv-python turbojpeg
cd rust_capture && maturin develop --release && cd ..
# set [Network] server_ip in config.ini; mouse_mode defaults to ghub -> use sendinput if you don't have ghub_mouse.dll
python main.py
```

> **No model weights or TensorRT engines are included.** Train/export your own (output layout expected by `server/postprocess.py`, e.g. `(1, 4+nc, 8400)`).

Hotkeys: `F2` quit · `F3` pause · `F4` reload config · `F5` switch aim button.

## 🧠 Hardware tuning (must read)

- **Core binding**: the author runs an **i7-13700HX (8 P + 8 E)** and pins capture/encode/network threads to E-cores (`e_core_mask = 0x0F00`, CPUs 8–11), leaving P-cores 0–7 to the game. **If your CPU has no P/E split or a different numbering, do not copy `0x0F00`** — try one or two P-cores for the worker threads (in fact TurboJPEG is faster on P-cores: 1.20 ms vs 2.96 ms), or disable `e_core_affinity` first and measure.
- **GPU clock lock (optional)**: `nvidia-smi -lgc 1700,1700` before the server and `nvidia-smi -rgc` after; tuned for RTX 3050 Laptop, pick your own value.
- **Frame rate vs budget**: `capture_fps = 90` (11.1 ms interval) leaves ~2× headroom over a 5–6 ms server frame; 144 Hz was tried and dropped.
- **Network**: 29–40 KB per frame fragments into 20–35 IP packets — prefer wired / 5 GHz LAN. Bandwidth is not the bottleneck (2–4 % of link).
- See [`docs/tuning.md`](docs/tuning.md) for more details.

## Design decisions (tried, not kept)

- **Decode/inference pipeline overlap**: at 90 Hz pacing it made latency *worse* (5.28 → 6.61 ms, p95 5.85 → 10.45 ms) because a single frame (5.3 ms) already fits in the 11.1 ms interval; only saturated throughput improved (~208 → 240 fps).
- **144 Hz capture**: server saturates near 208 fps, leaving too little headroom; client E-core encode would take 43 % of a core. Dropped.
- **NVENC H.264 single-packet transport**: I-frame (~23.5 KB) exceeds the single-packet budget; abandoned, back to JPEG over UDP.
- **Two-stage ROI**: skeleton kept (`roi_mode`, default `off`), not validated in real use.
- **INT8**: not done (no calibration set / accuracy evaluation).

## Limitations

- Only validated on the author's hardware; other machines need adaptation.
- Models, training data, TensorRT engines, `ghub_mouse.dll` and Interception driver are not included.
- Windows-only APIs (DXGI Desktop Duplication, Win32 input); non-Windows hosts can only run the pure-logic unit tests.
- No further development or support.

## Credits

- `client/algo_sunone2.py` and `algo_32cd99.py` are Python re-implementations of ideas from two public projects (`SunOner/sunone_aimbot_2`, `32CD99/32CD99-yolo_mouse_DeltaForce`), used for comparison testing.
- Thanks to `windows-rs`, `pyo3`, PyTurboJPEG, TensorRT and torchvision.

## License

[MIT](LICENSE) — for research and technical discussion only; do not use it to disrupt fair play in online games.
