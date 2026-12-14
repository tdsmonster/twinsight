# 架构与延迟预算

## 数据流

```
[客户端] DXGI Desktop Duplication (Rust) → 640×640 BGRA
   → TurboJPEG 编码 (Q65→50 自适应) → UDP datagram
[服务端] UDP recv (recvfrom_into，不解码)
   → nvJPEG GPU 解码 → 归一化 → TensorRT FP16 + CUDA Graph → 按类 NMS → 回包
[客户端] 按 seq 配对 → IFF 过滤/头身合轨/锁定 → 500Hz 控制环 → 鼠标位移
```

## 客户端线程

| 线程 | 职责 |
| :--- | :--- |
| 主循环 | 按 `capture_fps` 节拍取帧、编码、发包；按 `control_hz` 跑控制环（默认 500Hz，4 拍微步） |
| udp_pipeline Sender | `header(seq,len) + JPEG`，记录 `seq → t_send` 环表，不等回包 |
| udp_pipeline Receiver | 事件驱动收包；按 uint32 序号运算丢弃过期/乱序包；计算 `delay = now - t_send` |
| udp_pipeline Control | 500Hz 固定节拍，取最新状态调用控制回调 |
| Capture worker | Rust 线程：DXGI `AcquireNextFrame(DO_NOT_WAIT)`，写 3 槽环形缓冲 |

## 服务端线程

| 线程 | 职责 |
| :--- | :--- |
| TCP | 命令通道：`list_models` / `switch_model` / `model_info` / `set_conf`；`PING` 心跳；旧式裸 BGR 帧 |
| UDP | `recvfrom_into` 收 JPEG（不解码）→ 投递队列（maxsize=1，永远只处理最新帧）→ 立刻回包 |
| Det | 取帧 → 解码 → 推理 → NMS → 更新结果 |

## 延迟预算（作者本地实测）

| 阶段 | 耗时 | 来源 |
| :--- | :--- | :--- |
| nvJPEG 解码 + 预处理（GPU） | ~3.6ms（合成高熵 640 JPEG） | `server/profile_pipeline.py` |
| TensorRT FP16 640 + CUDA Graph | ~3.5ms | 同上 |
| NMS + D2H | ~0.7ms | 同上 |
| 服务端单帧合计（真机日志） | p50 5.2~6.4ms | 90Hz 节奏 + 锁 1700MHz |
| 客户端 TurboJPEG 编码 | ~2.96ms（E 核）/ ~1.20ms（P 核） | 实测 |
| 网络往返（ping） | ~2ms | 实测，60 包 0 丢包 |
| 端到端 RTT（客户端统计） | p50 ~10.4ms | 客户端日志 |

## 关键设计点

- **收包线程零解码**：旧版在 UDP 线程里 `cv2.imdecode`（CPU ~2.4ms/帧），现在只拷贝字节并投递队列（~0.05ms/帧）。
- **单次 D2H**：`TorchOps` 把 boxes/score/cls 打包成 `(M,6)` 做一次 `cpu()`，比 4 次同步省时间；空检测也照常打包同步，保证确定性。
- **queue(maxsize=1)**：检测阻塞时自动丢弃旧帧，只处理最新画面。
- **CUDA Graph**：捕获 TensorRT `execute_async_v3` 的发射序列；未捕获时 mean ~9.9ms，捕获后 ~5.0ms（连续吞吐口径）。
- **两段式 ROI 骨架**（`server/roi.py`，默认关闭）：仅当 `roi_mode != off` 时启用，未做实战验证。
