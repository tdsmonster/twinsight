
import time, torch, torchvision

tv_nms = torchvision.ops.nms
b0 = torch.zeros((0, 4), device="cuda")
s0 = torch.zeros((0,), device="cuda")
c0 = torch.zeros((0,), device="cuda")

t_zero_slow = []
for _ in range(200):
    t0 = time.perf_counter()
    k = tv_nms(b0, s0, 0.5)
    packed = torch.cat([b0, s0.unsqueeze(1), c0.unsqueeze(1).float()], dim=1).cpu().numpy()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    t_zero_slow.append((t1 - t0) * 1000.0)

t_zero_fast = []
for _ in range(200):
    t0 = time.perf_counter()
    # 零框快速路径：只要一个同步点保证流水线不漂移
    torch.cuda.synchronize()
    res = []
    t1 = time.perf_counter()
    t_zero_fast.append((t1 - t0) * 1000.0)

def p50(arr): return sorted(arr)[len(arr)//2]
print(f"Zero box slow path: p50={p50(t_zero_slow):.3f}ms")
print(f"Zero box fast path: p50={p50(t_zero_fast):.3f}ms")
print(f"Saved for empty frames: {p50(t_zero_slow) - p50(t_zero_fast):.3f}ms per frame!")
