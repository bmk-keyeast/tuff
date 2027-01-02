"""S49: how many weight pages should a core have in flight? (4 until now.) Random weights: only the time matters. Experts: mean over several random picks, since
the DRAM banks their pages fall on differ."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, time_trace, save
from native_ops import NativeGemv, upload_pages
from layer import tile
dev = open_dev(); torch.manual_seed(0); res = {}; rnd = lambda n, c: torch.randint(0, 100, (n, c), dtype=torch.int32); FL = (1, 2, 3, 4)
us = lambda f: time_trace(dev, f, iters=25) * 1e6
def show(nm, t): res[nm] = t; print(f"{nm:26s}" + "  ".join(f"{k}: {v:6.1f}" for k, v in t.items()), flush=True)
for nm, k, n, kw in (("wq_a + wkv", 5120, 1792, {}), ("wq_b", 1280, 32768, dict(heads=16)), ("wo_a", 4096, 1024, dict(grouped=True, n8=8)), ("wo_b", 8192, 5120, {}), ("engram", 6144, 5120, dict(n8=5))):
    n8 = kw.pop("n8", 1); w = upload_pages(dev, rnd(n8 * k * n // 4096, 1024)); x = tile(torch.randn(1, 8, 32, k) if "grouped" in kw else torch.randn(32, k), dev)
    show(nm, {f: us(lambda o=NativeGemv(dev, k, n, n8=n8, scale=1.0, inflight=f, xs=16, **kw): o(x, w8=w)) for f in FL}); ttnn.deallocate(w)
for nm, k, n, ps in (("W13", 5120, 4608, False), ("W2", 2304, 5120, True)):
    pg = k // 32 * (n // 32) // 8; W4 = ttnn.from_torch(rnd(pg * 384, 1152), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG); W8 = upload_pages(dev, rnd(pg * 2, 1024))
    for T, used in ((1, 6), (4, 18)):
        X = tile(torch.randn(1, 6 * T + 1, 32, k) if ps else torch.randn(32, k), dev); t = {f: 0.0 for f in FL}; picks = [torch.randperm(384)[:used].tolist() for _ in range(4)]
        for p in picks:
            idx = ttnn.from_torch(torch.tensor(p + [0xFFFF] * (6 * T - used) + [0]).view(1, 1, 1, -1).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            for f in FL: t[f] += us(lambda o=NativeGemv(dev, k, n, n4=6 * T, n8=1, scale=1.0, per_slot_x=ps, zero_skipped=ps and T > 1, inflight=f, xs=16): o(X, W4, idx, W8)) / len(picks)
        show(f"{nm}, {used} + 1 experts", t)
    ttnn.deallocate(W4)
save("s49_inflight.json", res); ttnn.close_device(dev)
