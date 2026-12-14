# 协议说明（UDP / TCP）

源码：`client/protocol.py`、`server/protocol.py`；帧头与常量在 `client/common.py`。

## 1. 请求（客户端 → 服务端，单个 UDP datagram 或 TCP 一条消息）

**v1（旧，无 seq）**

```
[jpeg_len : uint32 BE] [jpeg bytes ...]
```

**v2（默认，带 seq）**

```
[seq      : uint32 BE] [jpeg_len : uint32 BE] [jpeg bytes ...]
```

- `seq`：客户端自增序号，用于回包配对、丢弃过期回包、计算真实 RTT。
- 服务端先按 v2 严格校验（包长 ≥ 8、`packet[8:10] == FF D8`、`8 + jpeg_len == 包长`），通过才当 v2；否则回退 v1 解析。旧客户端的包不会被误判成 v2。

## 2. 回包（服务端 → 客户端）

**v1**

```
[fps : float32 BE] [count : uint8] [count × 21 字节]
```

**v2**

```
[magic : uint32 BE = 'SUN2'] [seq : uint32 BE] [fps : float32 BE] [count : uint8] [count × 21 字节]
```

每条检测 21 字节：

```
[x:f32][y:f32][w:f32][h:f32][conf:f32][cls:u8]   （全部 big-endian）
```

服务端按请求的版本决定回包版本（v2 请求 → v2 回包，v1 → v1），两端可独立升级。

## 3. 心跳

```
C → S : b'PING:' + 8 任意字节
S → C : b'PONG:' + 同样的 8 字节
```

`PING` 前 4 字节按 uint32 解释为 0x50494E47，不会通过帧头校验，不会和帧冲突。

## 4. TCP 命令通道

TCP 端口与 UDP 相同（默认 9999），JSON 命令：

| action | 说明 |
| :--- | :--- |
| `list_models` | 列出 `models/` 下的模型文件 |
| `switch_model` | 热切换模型 |
| `model_info` | 当前模型信息 |
| `set_conf` | 更新 `ai_conf` 等配置 |

旧式「TCP 裸 BGR 帧」也保留兼容。
