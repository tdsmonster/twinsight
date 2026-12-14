# 硬件调优笔记

> 这份笔记记录作者在 **一台** 客户端 + **一台** 服务端上做过的实测和取舍。
> 数字只能当参考，同样的参数换到别的机器上效果可能完全不同。

## 作者环境

- **客户端**：i7-13700HX（8 P 核 + 8 E 核，无超线程），RTX 5060 Laptop 8GB，2560×1440@144Hz，Windows。
- **服务端**：Ryzen 9 5980HS，RTX 3050 Laptop 4GB，Windows。
- **网络**：客户端 1Gbps 有线，服务端 WiFi 6（5GHz，1201Mbps 链路）；ping 平均 2ms、0 丢包。

## 1. 线程绑核：为什么是 E 核

客户端把采集 / 编码 / 网络线程绑到 E 核，P 核留给游戏：

```ini
[Pipeline]
e_core_affinity = True
e_core_mask = 0x0F00      ; i7-13700HX：CPU 8~11（E 核 Cluster 0）
```

- `0x0F00` 只对这颗 CPU 的编号有意义。核心数不同的机器请先 `e_core_affinity = False` 或看任务管理器里的逻辑处理器编号。
- **没有大小核的 CPU 别抄这个值**：直接把工作线程绑到一两个 P 核即可（作者的实测里 TurboJPEG 在 P 核上 1.20ms/帧，E 核 2.96ms/帧，P 核反而更快；当初绑 E 核是为了不跟游戏抢 P 核）。
- `rust_capture` 的线程亲和性由 `FastCaptureEngine(output_idx, affinity_mask)` 的第二个参数控制（`rust_cam_adapter.py` 默认 `0x0F00`）。

## 2. GPU 锁频（服务端）

90Hz 节奏下，3050 不锁频会自动降到 ~1086MHz（17.5W），单帧 6.84ms；锁到 1700MHz 后 p50 5.22ms、p95 5.85ms。

```bat
nvidia-smi -lgc 1700,1700
python server.py
nvidia-smi -rgc
```

- 锁频只在服务运行时生效，退出后恢复（脚本里 `-rgc`）。
- 若进程被强杀，`-rgc` 可能跑不到，手动执行一次 `nvidia-smi -rgc`。
- 换卡/换驱动后请自己找合适的频率点（不是所有卡都接受 1700）。

## 3. 帧率怎么选

`capture_fps` 是客户端采集/发送节拍，和服务端单帧耗时直接相关：

| 配置 | 帧间隔 | 服务端单帧 p50 | 余量 |
| :--- | :--- | :--- | :--- |
| 90Hz | 11.1ms | 5.2~6.4ms | ~2× |
| 144Hz | 6.9ms | 同上 | 紧张（饱和上限 208fps） |

作者最终定在 90Hz。144Hz 试过：服务端虽能跑到 ~208fps，但 p95 抖动就会排队，客户端 E 核编码 2.96ms 也要占 43% 单核，收益抵不过代价。

## 4. 客户端 JPEG 编码

- 抓屏色彩用 `BGRA`（`CAPTURE_COLOR`）：整帧 BGRA→BGR 转换在 2560×1440 下要 9.6~30ms/帧，改成只转裁剪后的 640² 后 2.86ms/帧。
- 质量阶梯 Q65→60→55→50，超过 `max_payload=65000` 自动降档；稳定 30 帧后回升。
- 每帧 29~40KB（取决于画质/负载），75~105Hz 下网络占用 18~34Mbps。

## 5. 试过但没用的

- **解码/推理流水线重叠**（双 stream 双缓冲 + 解码线程）：90Hz 节奏下反而更慢（5.28→6.61ms），只有饱和吞吐从 208→240fps。
- **144Hz**：见上。
- **NVENC H.264 单包**：I 帧 ~23.5KB 超预算，放弃。

## 6. 其他小坑

- Windows 默认 UDP 缓冲 64KB，大帧（50~65KB）要 `SO_SNDBUF/SO_RCVBUF` 调大（代码里已做）。
- 禁用 `SIO_UDP_CONNRESET`（Windows 上 UDP 端口不可达会抛 WSAECONNRESET，代码里已做）。
- 客户端 `sys.setswitchinterval(0.0005)`：降低 500Hz 多线程下的 GIL 切换抖动。
- DXGI Desktop Duplication 在静态画面不会出新帧（切到桌面/后台掉帧是正常现象）。
