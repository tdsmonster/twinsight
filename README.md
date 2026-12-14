<div align="center">

# 🎯 TwinSight

**双机分布式 · 实时视觉推理 · 500Hz 闭环控制**

Rust DXGI 抓屏 → TurboJPEG over UDP → nvJPEG + TensorRT + CUDA Graph → 目标跟踪与鼠标控制

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-DXGI%20DDA-B7410E?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![TensorRT](https://img.shields.io/badge/TensorRT-FP16%20%2B%20CUDA%20Graph-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

中文 | [English](README.en.md)

</div>

> **状态：已封版。** 这是一次个人实验的最终版本 —— 只针对作者自己的两台笔记本调过参数，**不是开箱即用的通用软件**。
> 换一台机器（尤其是没有大小核的 CPU）请先读 [硬件调优（必读）](#-硬件调优必读)。

---

## 这是什么

把「抓屏 → 编码 → 传输 → 解码 → 推理 → 回传 → 控制」整条链路拆到两台 Windows 机器上：

- **客户端（游戏机）**：Rust 调 DXGI Desktop Duplication 抓屏幕中心 640×640，TurboJPEG 编码，UDP 发出（约 90Hz）；同一进程里跑 500Hz 的闭环鼠标控制。
- **服务端（推理机）**：UDP 线程只收包不解码；nvJPEG 在 GPU 上解码，TensorRT FP16 引擎 + CUDA Graph 推理，按类 NMS 后把结果带 `seq` 回传。

这样游戏机不碰 CUDA、不抢显卡，推理机的 GPU 专心推理。作者本地实测端到端 RTT 约 10ms（含服务端单帧推理 5~6ms）。

---

## 项目亮点

- **Rust DXGI Desktop Duplication 抓屏**（PyO3 扩展，`client/rust_capture/`）
  - 3 槽环形缓冲，只取最新帧；带 `Drop` 兜底析构与线程绑核参数。
  - `DXGI_MAP_FLAG_DO_NOT_WAIT` 非阻塞取帧，桌面内容不变时不出新帧（这是 DXGI 的正常行为）。
- **TurboJPEG 自适应质量阶梯**
  - BGRA 直接编码为 JPEG（Q65 → 60 → 55 → 50 阶梯），超 `max_payload`（65000B）时自动降档，稳定 30 帧后回升。
- **UDP 协议 v2（SUN2）**
  - `seq` 回显 + 长度头，回包带 `seq` 用来丢陈旧包、量真实 RTT；旧式 v1 帧仍兼容。
  - 3 线程异步管线：Sender / Receiver（事件驱动）/ Control（500Hz 固定节拍）。
- **服务端全 GPU 推理**（`server/fast_infer.py`）
  - `recvfrom_into` 预分配缓冲零分配收包 → nvJPEG GPU 解码 → 原地归一化 → TensorRT 引擎 → 单次 D2H 的按类 NMS。
  - CUDA Graph 降低发射开销；`torchvision.io.decode_jpeg(device='cuda')` 解出的直接是 RGB，省掉色彩转换。
- **目标跟踪 + 闭环控制**（`client/hybrid_tracker.py`、`targeting.py`、`speed_comp.py`）
  - 7 类 IFF 过滤、头身合轨、多帧锁定状态机、自运动补偿（扣除已发出的鼠标位移）、速度前馈、500Hz 4 拍微步。
  - 鼠标后端支持 SendInput（Windows 原生，默认零依赖）/ G HUB / Interception / 串口；亚像素残差累积。
- **F4 热重载**
  - 运行中按 F4 重新读取 `config.ini`，热字段立即生效，冷字段（分辨率 / 帧率 / 后端 / 地址）会列出需重启的差异。

---

## 架构

```text
┌────────────────────── 客户端 (Windows · Python) ──────────────────────┐
│                                                                      │
│  [DXGI Desktop Duplication · Rust/PyO3 · 640×640 BGRA]               │
│            │  3 槽环形缓冲，取最新帧                                  │
│            ▼                                                         │
│  [TurboJPEG BGRA 直编 · Q65→60→55→50 自适应]                          │
│            │  UDP：seq+len 头 + JPEG（每帧约 29~40KB）                │
│            ▼                                                         │
│  [udp_pipeline 三线程：Sender / Receiver / Control]                  │
│            │  回包：seq 回显 + (x,y,w,h,score,cls) 列表              │
│            ▼                                                         │
│  [hybrid_tracker：IFF 过滤 → 头身合轨 → 锁定状态机 → 自运动补偿]       │
│            ▼                                                         │
│  [500Hz 控制环 · 4 拍微步 · 速度前馈 · 亚像素鼠标位移]                │
└────────────┬─────────────────────────────────────────┬───────────────┘
             │ UDP/JPEG（640×640，~90Hz）              │ UDP 回包
             ▼                                         ▲
┌────────────────────── 服务端 (Windows · NVIDIA GPU) ─┴───────────────┐
│  [UDP 收包线程 · recvfrom_into · 只收包不解码]                        │
│            ▼                                                         │
│  [nvJPEG 解码 → GPU 归一化 → TensorRT FP16 → CUDA Graph]              │
│            ▼                                                         │
│  [按类 NMS（单次打包 D2H）→ 回包封包]                                 │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 实测数据

以下是作者本地两台笔记本的实测，**换硬件会变**，条件写在右侧。

| 指标 | 实测 | 条件 |
| :--- | :--- | :--- |
| 服务端单帧全流程（nvJPEG + TRT + NMS） | p50 **5.22ms** / p95 5.85ms（mean 5.28） | RTX 3050 Laptop 4GB，640×640 FP16 + CUDA Graph，GPU 锁 1700MHz，90Hz 节奏 300 帧 |
| 服务端（不锁频） | mean 6.84ms | 同上，GPU 随负载降到 ~1086MHz / 17.5W |
| 服务端饱和吞吐 | 4.80ms/帧 → **约 208fps** | 锁 1700MHz，连发 300 帧 |
| 客户端 TurboJPEG 编码 | E 核 ~2.96ms/帧；P 核 ~1.20ms/帧 | i7-13700HX，640×640 BGRA→JPEG |
| 端到端 RTT（客户端统计） | p50 10.4ms / p95 12.0ms | 90Hz 采集，含服务端推理、编码与网络 |
| 网络往返（ping） | 平均 2ms，60 包 0 丢包；每帧 29~40KB，约 18~34Mbps | 客户端 1Gbps 有线 ↔ 服务端 WiFi 6（5GHz，1201Mbps 链路） |
| 采集帧率 | 90Hz（另一游戏配置 75Hz / 105Hz） | `capture_fps` 可按服务端单帧耗时调整 |

---

## 目录结构

```text
twinsight/
├── client/                       # 客户端（游戏机）
│   ├── main.py                   # 主循环、热键、采集/网络/控制线程
│   ├── config.ini                # 客户端配置（中文注释，F4 热重载）
│   ├── config.py                 # 配置加载、区间校验、热/冷字段
│   ├── common.py                 # 平台抽象、Win32 定时器、常量
│   ├── network.py                # TurboJPEG 编码阶梯、UDP 收发统计
│   ├── udp_pipeline.py           # 三线程异步 UDP 管线
│   ├── protocol.py               # 二进制协议（v1 / v2 SUN2）
│   ├── targeting.py              # 瞄准控制（P 控制、FOV、目标锁定）
│   ├── hybrid_tracker.py         # IFF 过滤、头身合轨、锁定状态机、自运动补偿
│   ├── speed_comp.py             # 速度前馈 / 防过冲
│   ├── kalman_servo.py           # 卡尔曼滤波器 + 三段速度曲线
│   ├── roi_tracker.py            # 迟滞目标选择器
│   ├── ring_buffer_codec.py      # 帧缓冲 + TurboJPEG 编解码封装
│   ├── mouse.py                  # 多后端鼠标驱动（SendInput / G HUB / Interception / 串口）
│   ├── algo_32cd99.py            # 上游算法复刻（32CD99）
│   ├── algo_sunone2.py           # 上游算法复刻（sunone_aimbot_2）
│   ├── rust_capture/             # Rust DXGI 抓屏源码（PyO3）
│   ├── test_*.py                 # 单测 / 仿真
│   └── start_client.bat
├── server/                       # 服务端（推理机）
│   ├── server.py                 # 三线程主循环（TCP 命令 / UDP 收包 / Det）
│   ├── fast_infer.py             # TensorRT + CUDA Graph + nvJPEG
│   ├── postprocess.py            # 与后端无关的 YOLO 解码 + 按类 NMS
│   ├── protocol.py               # 服务端协议解析 / 回包
│   ├── roi.py                    # 两段式 ROI 骨架（默认关闭）
│   ├── config.ini                # 服务端配置
│   └── start_server.bat
├── docs/
│   ├── architecture.md           # 链路拆解与延迟预算
│   ├── tuning.md                 # 硬件调优笔记（必读）
│   └── protocol.md               # UDP / TCP 报文格式
├── LICENSE                       # MIT
└── README.md / README.en.md
```

---

## 快速开始

### 环境要求

- **客户端**：Windows 10/11（DirectX 11+），Python 3.12，`numpy`、`opencv-python`、`turbojpeg`；Rust 工具链 + `maturin`（编译 `rust_capture`）；备选抓屏后端 `bettercam` 或 `dxcam`。
- **服务端**：Windows，NVIDIA GPU（≥ 4GB 显存），Python 3.9+，`numpy`、`opencv-python`、CUDA 版 `torch` + `torchvision`、`tensorrt`。
- 两台机器在同一局域网（有线更好；作者环境是客户端有线 + 服务端 WiFi 6）。

### 服务端

```bash
cd server
pip install numpy opencv-python torch torchvision tensorrt
# 1) 把你的 TensorRT 引擎（*.engine）放到 server/models/
# 2) 在 config.ini 的 [AI] 段填 ai_model_name、ai_model_image_size
python server.py            # 或双击 start_server.bat
```

> **模型不在仓库里。** 仓库只带推理/控制代码，不带训练好的权重或 TensorRT 引擎 —— 需要自己训练/导出（YOLO 输出格式：`(1, 4+nc, 8400)` 这类带 NMS 的 headerless 输出，细节见 `server/postprocess.py` 顶部注释）。

### 客户端

```bash
cd client
pip install numpy opencv-python turbojpeg
# 可选：pip install bettercam       （备用抓屏后端）

# 编译 Rust 抓屏扩展（需要 Rust + maturin）
cd rust_capture
maturin develop --release
cd ..

# 修改 config.ini：[Network] server_ip = <服务端局域网 IP>
python main.py              # 或双击 start_client.bat
```

> 鼠标后端默认在 `config.ini` 里是 `ghub`（需要自备 `ghub_mouse.dll`，仓库不附带）。没有该 dll 时把 `mouse_mode` 改成 `sendinput` 即可（Windows 原生 API，零额外依赖）。

### 运行热键（默认）

| 热键 | 作用 |
| :--- | :--- |
| F2 | 退出 |
| F3 | 暂停 / 恢复 |
| F4 | 重载 `config.ini`（热字段立即生效） |
| F5 | 切换瞄准键（右键 / 左键） |

---

## ⚙️ 配置说明

`client/config.ini` 共 13 段、约 94 项可调参数，每项都带中文注释。主要段落：

| 段 | 内容 |
| :--- | :--- |
| `[Network]` | 服务端地址/端口、UDP/UDP、超时 |
| `[Detection]` | 检测区域尺寸、`capture_fps`、抓屏后端 |
| `[Mouse]` / `[Aim]` | 灵敏度、FOV、死区、目标锁定、姿态自适应 |
| `[AI]` / `[Hotkeys]` | 置信度阈值、热键 |
| `[Pipeline]` | `control_hz`、`e_core_affinity`、`e_core_mask`、微步、混血跟枪 |
| `[Mouse Mode]` / `[Recoil]` / `[Fine-tune]` / `[Anti-Detect]` / `[Diagnostics]` | 鼠标后端、压枪、微调、诊断 |

服务端配置：`server/config.ini`（`[AI]`、`[Network]`、`[Perf]`、`[Protocol]` 等）。

---

## 🧠 硬件调优（必读）

**这个项目里几乎每个数字都与作者的硬件绑定，不要照抄参数就上自己的机器。**

### 1. 绑核：作者用 E 核，你多半该用 P 核

作者客户端是 **i7-13700HX（8 P 核 + 8 E 核，无超线程）**：

- `e_core_affinity = True`、`e_core_mask = 0x0F00`（CPU 8~11，E 核 Cluster 0）
- 抓屏 / 编码 / 网络线程全部绑到 E 核，**P 核 0~7 留给游戏**
- `rust_capture` 的 `FastCaptureEngine(output_idx, affinity_mask)` 里传的也是 `0x0F00`（见 `rust_cam_adapter.py` 默认参数）

**如果你的 CPU 没有大小核（或核心编号不同），不要用 `0x0F00`。** 可以：

- 改用 **一个或两个 P 核** 给采集/编码/网络线程（这也是作者实测更快的做法：TurboJPEG 编码 P 核 ~1.20ms vs E 核 ~2.96ms）；
- 或把 `e_core_affinity = False` 先跑通，再自己用任务管理器/性能计数器看占用再绑核。

`docs/tuning.md` 有作者踩过的具体数字和做法。

### 2. GPU 锁频（可选）

作者的服务端是 RTX 3050 Laptop 4GB。90Hz 节奏下不锁频时 GPU 降到 ~1086MHz，单帧 6.84ms；锁到 1700MHz 后 5.22ms。服务端启动脚本里用：

```bat
nvidia-smi -lgc 1700,1700
python server.py
nvidia-smi -rgc
```

换成别的显卡/别的驱动版本，这组频率不一定合适（也可能被驱动拒绝），按自己的卡测。

### 3. 帧率与预算

`capture_fps` 要跟服务端单帧耗时匹配：作者 640×640 FP16 推理 ~5~6ms，所以选 90Hz（11.1ms 间隔）留出一倍余量；早期在 144Hz 下跑过，服务端 208fps 的饱和上限只剩 30% 余量，偶发抖动就会堆积。换卡/换模型后重新估。

### 4. 网络

每帧 29~40KB 的 UDP 载荷会被拆成 20~35 个 IP 分片，丢一个分片整帧就废 —— 局域网尽量走有线/5GHz WiFi、别经路由器隔离；不需要为带宽做额外优化（75~105Hz 下只占链路的 2~4%）。

---

## 设计取舍（试过，没采用）

- **解码与推理流水线重叠**：在 90Hz 节奏下实测反而变慢（5.28ms → 6.61ms，p95 5.85 → 10.45ms）——单帧 5.3ms < 11.1ms 间隔，GPU 本来有空闲，线程切换只增加延迟。只有饱和吞吐提升约 14%（208 → 240fps）。
- **把帧率拉到 144Hz**：服务端饱和上限 208fps，余量剩 15~30%，p95 抖动就会排队；客户端 E 核编码 2.96ms/帧 在 144Hz 下也要吃 43% 单核。没有收益，放弃。
- **NVENC H.264 单包**：I 帧约 23.5KB 超过单包预算，链路跑通一次后放弃，回到 JPEG over UDP。
- **两段式 ROI**：骨架保留（`roi_mode`，默认 `off`），未做实战验证。
- **INT8 量化**：没做（缺校准集与精度评估）。

---

## 已知限制

- 仅保证在作者的硬件（i7-13700HX + RTX 5060 Laptop 8G ↔ Ryzen 9 5980HS + RTX 3050 Laptop 4G）上可运行；其它环境需要自己适配。
- 模型、训练数据、TensorRT 引擎不在仓库内。
- `ghub_mouse.dll`、Interception 驱动等第三方闭源组件不在仓库内（默认用 SendInput 即可）。
- 依赖 Windows API（DXGI Desktop Duplication、Win32 输入），非 Windows 平台只能跑部分纯逻辑单测。
- 作者已停止后续开发，不提供技术支持。

## 参考与致谢

- `client/algo_sunone2.py`、`algo_32cd99.py` 是对两个公开开源项目（`SunOner/sunone_aimbot_2`、`32CD99/32CD99-yolo_mouse_DeltaForce`）算法思路的 Python 复刻，用于对照验证。
- 感谢 Rust `windows-rs` / `pyo3`、PyTurboJPEG、TensorRT、torchvision 等开源项目。

## License

[MIT](LICENSE)

> 本项目仅供分布式系统架构、实时图像捕获、计算机视觉推理等技术的学术研究与交流使用。请勿用于任何破坏游戏公平性的环境。使用者违规使用造成的任何后果，开发者不承担任何责任。
