"""S64: what the floor of a small product is made of: its steps switched off one at a time (results are then wrong: timing only).
    python s64_floor.py"""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, save, time_trace
from native_ops import NativeGemv, pack_fp8, spread, upload_pages, XS
from layer import tile
dev = open_dev(64); res = {}
for name, k, m, P in (("wo_b 1/16", 8192, 320, 8), ("wo_b 1/16", 8192, 320, 1), ("w13 1/16", 5120, 288, 8), ("w2 1/16", 2304, 320, 8)):
    x = tile(torch.randn(32, k) * 2.0 ** -XS, dev); w = upload_pages(dev, spread(pack_fp8((torch.randn(m, k) * 0.9).to(torch.float8_e4m3fn)), k // 128)); row = {}
    for what, d in (("all", ()), ("no read of x", ("NO_X",)), ("no multicast of x", ("NO_XMCAST",)), ("neither", ("NO_X", "NO_XMCAST"))):
        op = NativeGemv(dev, k, m, n8=1, scale=2.0 ** -4, xs=XS, parts=P, defines=d); row[what] = time_trace(dev, lambda: [ttnn.deallocate(op(x, w8=w)) for _ in range(4)], iters=40) * 1e6 / 4
    res[f"{name}, {P} cores per tile"] = row; print(name, P, {a: round(b, 1) for a, b in row.items()}, flush=True)
save("s64_floor.json", res); ttnn.close_device(dev)
