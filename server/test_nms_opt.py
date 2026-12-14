
import time, torch, torchvision

# 模拟 1 个候选框
b1 = torch.tensor([[100.0, 100.0, 50.0, 100.0]], device="cuda")
s1 = torch.tensor([0.85], device="cuda")
c1 = torch.tensor([0], device="cuda")

# 测原生走 NMS
tv_nms = torchvision.ops.nms

# 预热
for _ in range(50):
    tv_nms(b1, s1, 0.5)
torch.cuda.synchronize()

t_with_nms = []
for _ in range(200):
    t0 = time.perf_counter()
    k = tv_nms(b1, s1, 0.5)
    packed = torch.cat([b1, s1.unsqueeze(1), c1.unsqueeze(1).float()], dim=1).cpu().numpy()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    t_with_nms.append((t1 - t0) * 1000.0)

t_fast_path = []
for _ in range(200):
    t0 = time.perf_counter()
    # 快速路径：单框直出，跳过 nms
    packed = torch.cat([b1, s1.unsqueeze(1), c1.unsqueeze(1).float()], dim=1).cpu().numpy()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    t_fast_path.append((t1 - t0) * 1000.0)

def p50(arr): return sorted(arr)[len(arr)//2]
print(f"With NMS (1 box)    : p50={p50(t_with_nms):.3f}ms")
print(f"Fast Path (1 box)   : p50={p50(t_fast_path):.3f}ms")
print(f"Saved: {p50(t_with_nms) - p50(t_fast_path):.3f}ms per frame!")
