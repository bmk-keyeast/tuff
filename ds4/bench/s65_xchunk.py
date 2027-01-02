"""S65: x's way to the cores: tiles per multicast (each one costs a flag and a wait). Small and full products, one and several cores per output tile.
    python s65_xchunk.py [part of a name ...]      results are added to the file, matrix by matrix"""
import json, os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, save, time_trace
from native_ops import NativeGemv, pack_fp8, spread, upload_pages, XS
from layer import tile
dev = open_dev(64); F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "s65_xchunk.json"); res = json.load(open(F)) if os.path.exists(F) else {}; only = sys.argv[1:]
for name, k, n in (("wo_b", 8192, 5120), ("shared w13", 5120, 4608), ("wq_a + wkv", 5120, 1792), ("shared w2", 2304, 5120), ("wq_b", 1280, 32768)):
    if only and not any(o in name for o in only): continue
    x = tile(torch.randn(32, k) * 2.0 ** -XS, dev); KT = k // 32
    for share in (1, 4, 8):
        m = max(32, n // share // 32 * 32); pg = pack_fp8((torch.randn(m, k) * 0.9).to(torch.float8_e4m3fn)); row = {}
        for P in (1, max([p for p in (2, 3, 4, 6, 8) if m // 32 * p <= 110 and p <= k // 128], default=1)):
            w = upload_pages(dev, spread(pg, k // 128) if P > 1 else pg); ref = None
            for ch in [c for c in (8, 16, 24, 32, 36, 40, 64, 72, 80) if KT % c == 0]:
                op = NativeGemv(dev, k, m, n8=1, scale=2.0 ** -4, xs=XS, parts=P, defines=[("XCH", str(ch))]); y = ttnn.to_torch(op(x, w8=w)); ref = y if ref is None else ref; assert torch.equal(y, ref), (name, P, ch)
                row[f"P{P} ch{ch}"] = time_trace(dev, lambda: [ttnn.deallocate(op(x, w8=w)) for _ in range(4)], iters=20) * 1e6 / 4
            ttnn.deallocate(w)
            if P == 1 and m // 32 * 2 > 110: break
        res[f"{name} 1/{share}"] = row; print(f"{name:11s} 1/{share} " + "  ".join(f"{a}: {b:.1f}" for a, b in row.items()), flush=True); save("s65_xchunk.json", res)
ttnn.close_device(dev)
