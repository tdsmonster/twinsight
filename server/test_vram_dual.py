
import os, sys, time, gc
import torch
import tensorrt as trt

trt_logger = trt.Logger(trt.Logger.ERROR)

def get_vram_mb():
    # 获取当前进程占用显存与系统总占用
    allocated = torch.cuda.memory_allocated() / (1024 * 1024)
    reserved = torch.cuda.memory_reserved() / (1024 * 1024)
    return allocated, reserved

print("=== 1. Baseline VRAM (Before loading engines) ===")
alloc0, res0 = get_vram_mb()
print(f"Allocated: {alloc0:.1f} MB, Reserved: {res0:.1f} MB")

# 加载 640 引擎
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
path_640 = os.path.join(MODELS, "sjz-v26s-nms-640-fp16.engine")
with open(path_640, "rb") as f, trt.Runtime(trt_logger) as rt:
    eng_640 = rt.deserialize_cuda_engine(f.read())
ctx_640 = eng_640.create_execution_context()
din_640 = torch.zeros((1, 3, 640, 640), dtype=torch.float32, device="cuda")
dout_640 = torch.zeros((1, 11, 8400), dtype=torch.float32, device="cuda")
ctx_640.set_tensor_address(eng_640.get_tensor_name(0), din_640.data_ptr())
ctx_640.set_tensor_address(eng_640.get_tensor_name(1), dout_640.data_ptr())

s_640 = torch.cuda.Stream()
with torch.cuda.stream(s_640):
    for _ in range(5): ctx_640.execute_async_v3(s_640.cuda_stream)
    s_640.synchronize()
    cg_640 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_640, stream=s_640):
        ctx_640.execute_async_v3(s_640.cuda_stream)
    s_640.synchronize()

alloc1, res1 = get_vram_mb()
print(f"\n=== 2. After Loading 640 Engine + CUDA Graph ===")
print(f"Allocated: {alloc1:.1f} MB, Reserved: {res1:.1f} MB (Delta: +{alloc1 - alloc0:.1f} MB)")

# 尝试同时加载 416 引擎
path_416 = os.path.join(MODELS, "SJZ-V8-416-fp16.engine")
with open(path_416, "rb") as f, trt.Runtime(trt_logger) as rt:
    eng_416 = rt.deserialize_cuda_engine(f.read())
ctx_416 = eng_416.create_execution_context()
din_416 = torch.zeros((1, 3, 416, 416), dtype=torch.float32, device="cuda")
dout_416 = torch.zeros((1, 8, 3549), dtype=torch.float32, device="cuda")
ctx_416.set_tensor_address(eng_416.get_tensor_name(0), din_416.data_ptr())
ctx_416.set_tensor_address(eng_416.get_tensor_name(1), dout_416.data_ptr())

s_416 = torch.cuda.Stream()
with torch.cuda.stream(s_416):
    for _ in range(5): ctx_416.execute_async_v3(s_416.cuda_stream)
    s_416.synchronize()
    cg_416 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_416, stream=s_416):
        ctx_416.execute_async_v3(s_416.cuda_stream)
    s_416.synchronize()

alloc2, res2 = get_vram_mb()
print(f"\n=== 3. After Loading 416 Engine + CUDA Graph (Dual Engines in VRAM) ===")
print(f"Allocated: {alloc2:.1f} MB, Reserved: {res2:.1f} MB (Total Added: +{alloc2 - alloc0:.1f} MB)")

# 测试交替推理（模拟 640 全图与 416 ROI 动态来回切换，看有没有瞬间延迟暴增）
print("\n=== 4. Dynamic Switching Test (640 <-> 416 interleaved 50 times) ===")
switch_latencies_640 = []
switch_latencies_416 = []

for i in range(50):
    # 模拟切到 640
    t0 = time.perf_counter()
    with torch.cuda.stream(s_640):
        cg_640.replay()
    s_640.synchronize()
    t1 = time.perf_counter()
    switch_latencies_640.append((t1 - t0) * 1000.0)

    # 模拟切到 416
    t2 = time.perf_counter()
    with torch.cuda.stream(s_416):
        cg_416.replay()
    s_416.synchronize()
    t3 = time.perf_counter()
    switch_latencies_416.append((t3 - t2) * 1000.0)

print(f"640 under interleaved switching: min={min(switch_latencies_640):.2f}ms  max={max(switch_latencies_640):.2f}ms  avg={sum(switch_latencies_640)/len(switch_latencies_640):.2f}ms")
print(f"416 under interleaved switching: min={min(switch_latencies_416):.2f}ms  max={max(switch_latencies_416):.2f}ms  avg={sum(switch_latencies_416)/len(switch_latencies_416):.2f}ms")

# 检查第 1 次切换（冷切那一帧是否有刺峰）
print(f"First switch spikes: 640={switch_latencies_640[0]:.2f}ms, 416={switch_latencies_416[0]:.2f}ms")
