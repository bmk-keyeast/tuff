"""S60: a step of the homelab gives the p150a only some rows of each dense matrix, and a few experts. What does such a slice cost? GEMVs of real shapes with a share of their rows (FP8,
random values: timing only) and 1 .. 16 FP4 experts, as traces of ops back to back. Fit: time = fixed + bytes / bandwidth.
    python s60_partial_rows.py"""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, save, time_trace
from native_ops import NativeGemv, pack_fp8, upload_pages, XS
from layer import tile
torch.manual_seed(0); dev = open_dev(64); res = {}; L1 = ttnn.L1_MEMORY_CONFIG
def fit(p):                                                           # least squares of us on bytes, relative errors
    x, y = torch.tensor([a for a, _ in p]).double(), torch.tensor([b for _, b in p]).double(); w = 1 / y; A = torch.stack([torch.ones_like(x), x], 1); s = torch.linalg.lstsq(A * w[:, None], (y * w)[:, None]).solution[:, 0]
    return dict(fixed_us=s[0].item(), GB_s=1e-3 / s[1].item(), worst_rel=(((A @ s) - y).abs() / y).max().item())
for name, k, n, heads in (("wq_b", 1280, 32768, 0), ("wo_b", 8192, 5120, 0), ("shared w13", 5120, 4608, 0), ("shared w2", 2304, 5120, 0), ("wq_a + wkv", 5120, 1792, 0)):
    x = tile(torch.randn(32, k) * 2.0 ** -XS, dev); pts = []; rows = {}
    for share in (1, 2, 4, 8, 16):
        m = max(32, n // share // 32 * 32); w = upload_pages(dev, pack_fp8((torch.randn(m, k) * 0.05).to(torch.float8_e4m3fn))); op = NativeGemv(dev, k, m, n8=1, scale=2.0 ** -4, xs=XS)
        f = lambda: [ttnn.deallocate(op(x, w8=w)) for _ in range(4)]; us = time_trace(dev, f, iters=60) * 1e6 / 4; pts.append((m * k, us)); rows[f"1/{share}"] = dict(rows=m, MB=m * k / 1e6, us=us, GB_s=m * k / us / 1e3); ttnn.deallocate(w)
    res[name] = dict(points=rows, **fit(pts)); print(f"{name:11s} " + "  ".join(f"{s} {v['MB']:.2f} MB {v['us']:.1f} us" for s, v in rows.items()) + "   fit: " + " ".join(f"{a} {b:.3g}" for a, b in res[name].items() if a != "points"), flush=True)
for name, k, n, psx in (("experts w13", 5120, 4608, False), ("experts w2", 2304, 5120, True)):
    pg = k * n // 1024 // 8; w4 = ttnn.from_torch(torch.zeros(pg * 16, 1152, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG); pts = []; rows = {}; N = 16
    x = ttnn.from_torch(torch.randn(1, N, 32, k) * 2.0 ** -XS, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1) if psx else tile(torch.randn(32, k) * 2.0 ** -XS, dev); op = NativeGemv(dev, k, n, n4=N, per_slot_x=psx, xs=XS, inflight=2)
    for used in (1, 2, 3, 4, 6, 8, 12, 16):
        idx = ttnn.from_torch(torch.tensor(list(range(used)) + [0xFFFF] * (N - used)).view(1, 1, 1, N).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
        b = used * pg * 4608; us = time_trace(dev, lambda: ttnn.deallocate(op(x, w4=w4, idx=idx)), iters=60) * 1e6; pts.append((b, us)); rows[used] = dict(MB=b / 1e6, us=us, GB_s=b / us / 1e3)
    res[name] = dict(points=rows, **fit(pts)); print(f"{name:11s} " + "  ".join(f"{s}: {v['us']:.1f}" for s, v in rows.items()) + " us   fit: " + " ".join(f"{a} {b:.3g}" for a, b in res[name].items() if a != "points"), flush=True); ttnn.deallocate(x); ttnn.deallocate(w4)
save("s60_partial_rows.json", res); ttnn.close_device(dev)
