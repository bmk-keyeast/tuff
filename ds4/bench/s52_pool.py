"""S52: the pool of experts. 1. Pages that go host -> staging -> slot arrive unchanged, also after an eviction. 2. The routing kernel with the expert -> slot
table gives the slots, experts and weights the plain one gives; a missing expert gets weight 0 and is named."""
import os, sys, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, save
from weights import Checkpoint
from expert_pool import ExpertPool, KINDS, NONE, packed as pack1
from layer import Cfg, tile
from native_ops import GateRoute, XS
packed = lambda ck, L, e: pack1(ck, L, e).split([n for _, n in KINDS.values()])
ck = Checkpoint(); dev = open_dev(64); cfg = Cfg(dev); res = {}
t = time.perf_counter(); pg = {(0, e): packed(ck, 0, e) for e in range(9)}; res["pack_s_per_expert"] = (time.perf_counter() - t) / 9
P = ExpertPool(dev, ck, 1, 8); P.load([(0, e) for e in range(7)]); t = time.perf_counter(); P.load([(0, 7)]); P.touch(0, [0, 1, 2, 4, 5, 6, 7]); P.load([(0, 8)])
assert P.missing(0, range(9)) == [3] and P.evictions == 1
back = {k: ttnn.to_torch(v).view(8, KINDS[k][1], -1) for k, v in P.w.items()}; same = [all(torch.equal(back[k][P.host[0, e]].int(), pg[0, e][i].int()) for i, k in enumerate(KINDS)) for e in range(9) if e != 3]
res["pages_same"] = sum(same); print("experts whose pages came back unchanged:", sum(same), "of", len(same), " pack %.2f s each" % res["pack_s_per_expert"], flush=True)
W, b = ck.get("layers.0.ffn.gate.weight").t() * 2 ** XS, ck.get("layers.0.ffn.gate.bias"); torch.manual_seed(0); ok = n = 0
for T in (1, 5):
    a, m = (GateRoute(dev, W, b, T, 6, 1.5, xs=XS) for _ in range(2)); m.map = P.map[0]; m.live = ttnn.from_torch(torch.zeros(1, 8, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    for r in range(4):
        x = torch.zeros(32, 5120); x[:T] = torch.randn(T, 5120) * (0.2 + r); x = tile(x * 2 ** -XS, dev); ia, wa = a(x); ids, wa = ttnn.to_torch(ia).flatten().int(), ttnn.to_torch(wa).float()
        if r < 2: P.host[0] = NONE; P.host[0, ids[ids != NONE][1:].long()] = torch.arange(3, 2 + int((ids != NONE).sum())).numpy(); P.owner = [None] * 8          # the first expert is missing
        else: P.host[0] = torch.randperm(384).numpy()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(P._row(0), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT), P.map[0]); im, wm = m(x); im, wm = ttnn.to_torch(im).flatten().int(), ttnn.to_torch(wm).float(); nk = 6 * T + 1
        want_s = ids.clone(); want_w = wa.clone()
        for i in range(nk - 1):
            if ids[i] != NONE:
                s = int(P.host[0, ids[i]]); want_s[i] = 0 if s == NONE else s
                if s == NONE: want_w[0, i] = 0
        g = torch.equal(im[:nk], want_s) and torch.equal(im[nk:2 * nk - 1], ids[:-1]) and torch.equal(wm, want_w); ok += g; n += 1
        if not g: print(T, r, im.tolist(), want_s.tolist(), ids.tolist())
res["routes_ok"] = [ok, n]; print("routes through the table as without it:", ok, "of", n, flush=True); save("s52_pool.json", res); ttnn.close_device(dev)
