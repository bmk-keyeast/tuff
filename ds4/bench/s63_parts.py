"""S63: a slice of a dense matrix (few output rows) with several cores per output tile. Against S60's way (one core per tile) in time, and against the exact product in value.
    python s63_parts.py"""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, save, time_trace
from native_ops import NativeGemv, pack_fp8, spread, upload_pages, XS
from layer import tile
torch.manual_seed(0); dev = open_dev(64); res = {}
for name, k, n in (("wo_b", 8192, 5120), ("shared w13", 5120, 4608), ("wq_a + wkv", 5120, 1792), ("shared w2", 2304, 5120), ("wq_b", 1280, 32768)):
    X = torch.randn(32, k); X[4:] = 0; x = tile(X * 2.0 ** -XS, dev)
    for share in (2, 4, 8, 16):
        m = max(32, n // share // 32 * 32); q = (torch.randn(m, k) * 0.9).to(torch.float8_e4m3fn); pg = pack_fp8(q); want = (X[:4].bfloat16().float().double() @ q.float().double().t() * 2.0 ** -4); best = None; row = {}
        for P in (1, 2, 3, 4, 6, 8, 12):
            if P > 1 and (m // 32 * P > 110 or P > k // 128): continue
            w = upload_pages(dev, spread(pg, k // 128) if P > 1 else pg); op = NativeGemv(dev, k, m, n8=1, scale=2.0 ** -4, xs=XS, parts=P); y = ttnn.to_torch(op(x, w8=w)).double().view(32, m)
            err = ((y[:4] - want).norm() / want.norm()).item(); us = time_trace(dev, lambda: [ttnn.deallocate(op(x, w8=w)) for _ in range(4)], iters=40) * 1e6 / 4; row[P] = dict(us=us, err=err); assert err < 0.01 and not y[16:].any(), (name, m, P, err); ttnn.deallocate(w)
        P = min(row, key=lambda p: row[p]["us"]); res[f"{name} 1/{share}"] = dict(rows=m, MB=m * k / 1e6, best=P, GB_s=m * k / row[P]["us"] / 1e3, by_parts=row)
        print(f"{name:11s} 1/{share:<2d} {m * k / 1e6:5.2f} MB: " + "  ".join(f"{p}: {v['us']:.1f}" for p, v in row.items()) + f"   best {row[P]['us']:.1f} us with {P}, error {max(v['err'] for v in row.values()):.4f}", flush=True)
save("s63_parts.json", res); ttnn.close_device(dev)
