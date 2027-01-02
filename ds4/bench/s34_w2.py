"""S34: the GEMV with one x per expert (W2). Each core reading its own x cost 28 us of 134; now a slot's first core multicasts it. Bit-exact
against the same product done one expert at a time (shared-x path), for all and for partly used slots."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, tt
from native_ops import NativeGemv
NE, k, n = 16, 2304, 5120; dev = open_dev(); L1 = ttnn.L1_MEMORY_CONFIG; torch.manual_seed(0)
res = {"before (every core reads its own x)": {"W2 6 experts": 134.2, "x not read": 105.9}}
pages = torch.randint(0, 2**30, (NE * (n // 32) * (k // 256), 1152), dtype=torch.int32); pages[:, 1024:] = 0x7C7C7C7C            # random codes, one exponent
w = ttnn.from_torch(pages, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
ix = lambda v: ttnn.from_torch(torch.tensor(v).view(1, 1, 1, -1).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
one = NativeGemv(dev, k, n, n4=1)
CASES = [tuple(map(int, a.split("/"))) for a in sys.argv[1:]] or [(6, 6), (12, 9), (24, 18), (36, 23), (2, 2)]           # slots/used ..
for nk, used in CASES:
    x = torch.randn(1, nk, 32, k); X = tt(x, dev, mem=L1); ids = [(3 * i + 1) % NE for i in range(used)]
    op = NativeGemv(dev, k, n, n4=nk, per_slot_x=True); I = ix(ids + [0xFFFF] * (nk - used))
    for _ in range(3): got = ttnn.to_torch(op(X, w, I)).float()[0, :used, :16]
    want = torch.stack([ttnn.to_torch(one(tt(x[:, i:i + 1], dev, mem=L1), w, ix([ids[i]]))).float()[0, 0, :16] for i in range(used)])
    t = time_trace(dev, lambda: op(X, w, I), iters=60) * 1e6; again = ttnn.to_torch(op(X, w, I)).float()[0, :used, :16]
    ok = torch.equal(got, want) and torch.equal(again, want); res[f"{used} of {nk} slots"] = dict(us=t, identical=ok); print(f"{used:2d} of {nk:2d} slots, {op.nx} x buffers: {t:6.1f} us   identical to one at a time: {ok}", flush=True)
if not sys.argv[1:]: save("s34_w2.json", res); ttnn.close_device(dev)
