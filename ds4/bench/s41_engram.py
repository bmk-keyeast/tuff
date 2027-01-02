"""S41: the engram (n-gram memory) part of layers 1 and 14 with its real weights and real looked-up rows, against the reference formula, for 1-8 tokens
in one step (S46: the 157 MB matrix is read once for all of them)."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, RESULTS
from weights import Checkpoint
from layer import Cfg, tile
from engram_ops import Engram
import ref as R
T = os.environ.get("DS4_TMP", "/mnt/data500/dsv41-accept"); small, rows = torch.load(T + "/engram_small.pt"), torch.load(T + "/engram.pt")
ck = Checkpoint(); raw0, get0 = ck.raw, ck.get; ck.raw = lambda n: small[n] if n in small else raw0(n)
rec = torch.load(os.path.join(RESULTS, "ref_L0_2_3_p200.pt"), weights_only=False); torch.manual_seed(0)
dev = open_dev(); cfg = Cfg(dev); res = {}; pad = lambda v: torch.cat([v, torch.zeros(32 - len(v), v.shape[1])])
for L, h in ((1, rec["decode"][0]["h_out"]), (14, rec["decode"][3]["h_in"])):
    w = small[f"layers.{L}.engram.wkv.weight"].float(); s = R.pow2(small[f"layers.{L}.engram.wkv.scale"]); W = w * s.repeat_interleave(32, 0).repeat_interleave(32, 1); worst = 0
    wants, xs, hs = [], [], []
    for k, t in (("english prose", 200), ("korean prose", 100), ("code (python)", 50), ("english prose", 201), ("korean prose", 101), ("code (python)", 51), ("english prose", 30), ("korean prose", 31)):
        x = rows[L][k][t]; h0 = h[0, 0].float() * (1 + 0.25 * len(hs)); kv = W @ x; key, val = kv[:20480].view(4, 5120), kv[20480:]
        q = small[f"layers.{L}.engram.q_weight"].float() * small[f"layers.{L}.engram.k_weight"].float()
        dot = (h0 * q * key).sum(-1) * (h0.square().mean(-1) + 1e-20).rsqrt() * (key.square().mean(-1) + 1e-20).rsqrt() * 5120 ** -0.5
        want = h0 + torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))[:, None] * val
        wants.append(want); xs.append(x); hs.append(h0)
    for T in (1, 2, 3, 4, 5, 8):
        e = Engram(cfg, ck, L, tokens=T); worst = 0
        for o in range(0, 8 - T + 1, max(1, T)):
            h0, want = torch.cat(hs[o:o + T]), torch.cat(wants[o:o + T]); H, X = tile(pad(h0), dev), tile(pad(torch.stack(xs[o:o + T])) / 65536, dev); y = ttnn.to_torch(e(H, X)).float().view(-1, 5120)
            for t in range(T): a = slice(4 * t, 4 * t + 4); worst = max(worst, ((y[a] - want[a]).norm() / want[a].norm()).item())
            assert bool((y[4 * T:] == 0).all())
        us = time_trace(dev, lambda: e(H, X), iters=30) * 1e6; tg = time_trace(dev, lambda: e.op(X, w8=e.w), iters=30) * 1e6
        res[f"layer {L}" + (f" T{T}" if T > 1 else "")] = dict(us=us, gemv_us=tg, worst_rel=worst); print(f"layer {L}, {T} tokens: {us:.1f} us, of which the 157 MB GEMV {tg:.1f} us; worst rel err {worst:.5f}", flush=True); ttnn.deallocate(e.w)
save("s41_engram.json", res); ttnn.close_device(dev)
