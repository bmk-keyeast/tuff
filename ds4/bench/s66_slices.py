"""S66: S60 again with what S63 and S65 found: larger multicasts of x, several cores per output tile. This is the table for the homelab's simulation. Values against the exact product.
    python s66_slices.py dense | experts"""
import json, os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, save, time_trace
from native_ops import NativeGemv, pack_fp8, row_parts, spread, upload_pages, XS
from layer import tile
torch.manual_seed(0); dev = open_dev(64); L1 = ttnn.L1_MEMORY_CONFIG; F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "s66_slices.json"); res = json.load(open(F)) if os.path.exists(F) else {}
old = json.load(open(os.path.join(os.path.dirname(F), "s60_partial_rows.json")))
if sys.argv[1] == "dense":
    for name, k, n in (("wq_b", 1280, 32768), ("wo_b", 8192, 5120), ("shared w13", 5120, 4608), ("shared w2", 2304, 5120), ("wq_a + wkv", 5120, 1792)):
        X = torch.randn(32, k); X[4:] = 0; x = tile(X * 2.0 ** -XS, dev); rows = {}
        for share in (1, 2, 4, 8, 16):
            m = max(32, n // share // 32 * 32); q = (torch.randn(m, k) * 0.9).to(torch.float8_e4m3fn); P = row_parts(dev, k, m); pg = pack_fp8(q); w = upload_pages(dev, spread(pg, k // 128) if P > 1 else pg); op = NativeGemv(dev, k, m, n8=1, scale=2.0 ** -4, xs=XS, parts=P)
            want = X[:4].bfloat16().double() @ q.double().t() * 2.0 ** -4; err = ((ttnn.to_torch(op(x, w8=w)).double().view(32, m)[:4] - want).norm() / want.norm()).item(); assert err < 0.01, (name, share, err)
            us = time_trace(dev, lambda: [ttnn.deallocate(op(x, w8=w)) for _ in range(4)], iters=40) * 1e6 / 4; rows[f"1/{share}"] = dict(rows=m, MB=m * k / 1e6, parts=P, us=us, s60_us=old[name]["points"][f"1/{share}"]["us"], err=err); ttnn.deallocate(w)
        res[name] = rows; save("s66_slices.json", res); print(f"{name:11s} " + "  ".join(f"{s} {v['MB']:.2f} MB {v['s60_us']:.1f} -> {v['us']:.1f} (P{v['parts']})" for s, v in rows.items()), flush=True)
else:
    for name, k, n, psx in (("experts w13", 5120, 4608, False), ("experts w2", 2304, 5120, True)):
        pg = k * n // 1024 // 8; N = 16; w4 = ttnn.from_torch(torch.randint(0, 2 ** 31 - 1, (pg * 16, 1152), dtype=torch.int32) & 0x3f3f3f3f, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG); rows = {}
        X = torch.randn(1, N if psx else 1, 32, k) * 2.0 ** -XS; x = ttnn.from_torch(X, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
        for used in (1, 2, 4, 8, 16):
            idx = ttnn.from_torch(torch.tensor(list(range(used)) + [0xFFFF] * (N - used)).view(1, 1, 1, N).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1); ref = None; rows[used] = {}
            for ch in [c for c in (8, 16, 24, 32, 72, 80) if k // 32 % c == 0]:
                op = NativeGemv(dev, k, n, n4=N, per_slot_x=psx, xs=XS, inflight=2, chunk=ch); y = ttnn.to_torch(op(x, w4=w4, idx=idx))[:, :used]; ref = y if ref is None else ref; assert torch.equal(y.nan_to_num(7), ref.nan_to_num(7)), (name, used, ch)
                rows[used][ch] = time_trace(dev, lambda: ttnn.deallocate(op(x, w4=w4, idx=idx)), iters=40) * 1e6
        res[name] = rows; save("s66_slices.json", res); print(f"{name:11s} " + "  ".join(f"{u}: " + "/".join(f"{v:.1f}" for v in r.values()) for u, r in rows.items()) + f" us for chunks {list(rows[1])}", flush=True); ttnn.deallocate(x); ttnn.deallocate(w4)
ttnn.close_device(dev)
