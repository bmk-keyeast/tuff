"""S21b: where the fused FP4 GEMV's time goes: the same op with parts compiled out (kernels' NO_* switches)."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, tt
from native_ops import NativeGemv
NE, NK = 16, 6
dev = open_dev(); L1 = ttnn.L1_MEMORY_CONFIG; res = {}
idx = ttnn.from_torch(torch.tensor([3, 11, 0, 7, 14, 9]).view(1, 1, 1, NK).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
for name, k, n, psx in (("W13", 5120, 4608, False), ("W2", 2304, 5120, True)):
    X = tt(torch.zeros(1, NK if psx else 1, 32, k), dev, mem=L1)
    w = ttnn.allocate_tensor_on_device(ttnn.Shape([NE * (n // 32) * (k // 256), 1152]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    op = NativeGemv(dev, k, n, n4=NK, per_slot_x=psx)
    tiles = max(m for *_, m in op.work) * k // 32
    for d in ((), ("NO_DRAM",), ("NO_DRAM", "NO_MM"), ("NO_DRAM", "NO_LUT"), ("NO_DRAM", "NO_LUT", "NO_MM"), ("NO_DRAM", "NO_LUT", "NO_MM", "NO_PATCH"), ("NO_LUT", "NO_MM")):
        op = NativeGemv(dev, k, n, n4=NK, per_slot_x=psx, defines=d)
        t = time_trace(dev, lambda: op(X, w, idx), iters=50)
        res[f"{name} {'+'.join(d) or 'full'}"] = t * 1e6
        print(f"{name:3s} {'+'.join(d) or 'full':32s} {t * 1e6:6.1f} us  {t * 1.35e9 / tiles:5.0f} cycles/tile", flush=True)
    ttnn.deallocate(w)
save("s21b_fp4_profile.json", res)
ttnn.close_device(dev)
