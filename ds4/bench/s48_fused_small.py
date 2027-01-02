"""S48: the small ops between the weight products, fused, against fp64 and against the ttnn chains they replace (random inputs, 1-6 tokens)."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from hc_ops import Act, HcWide, L1
from layer import Cfg, tile
dev = open_dev(); cfg = Cfg(dev); torch.manual_seed(0); res = {}; rel = lambda a, b: ((a.double() - b).norm() / b.norm()).item(); I, D = 2304, 5120
us = lambda f: time_trace(dev, f, iters=40) * 1e6
from weights import Checkpoint; from native_ops import GateRoute, Route, XS
ck = Checkpoint(); W, bias = ck.get("layers.3.ffn.gate.weight").float(), ck.get("layers.3.ffn.gate.bias").float(); sh = 2.0 ** -XS
for T in (1, 5):
    x = torch.zeros(32, D); gw = tile(W.t() / sh, dev, mem=ttnn.DRAM_MEMORY_CONFIG); bt = tile(bias[None].expand(32, -1), dev, ttnn.float32); gr, ro = GateRoute(dev, W.t() / sh, bias, T, 6, 1.5, xs=XS), Route(dev, T, 6, 384, 1.5, xs=XS); pc = cfg.gemv(D, 384, 2, 16)
    def old(x):
        s = ttnn.sqrt(ttnn.softplus(ttnn.matmul(x, gw, program_config=pc, memory_config=L1, compute_kernel_config=cfg.ck_hifi, dtype=ttnn.float32), beta=1.0, threshold=20.0)); return ro(s, ttnn.add(s, bt))
    bad = [0, 0]; werr = [0.0, 0.0]; n = 40
    for trial in range(n):
        x[:T] = torch.randn(T, D) * 3e-1 + 0.2 * torch.randn(1, D); x = x.bfloat16().float(); s = torch.nn.functional.softplus(x[:T].double() @ W.t().double()).sqrt(); top = (s + bias.double()).topk(6).indices; X = tile(x * sh, dev)
        for q, f in enumerate((old, gr)):
            i, w = f(X); i, w = ttnn.to_torch(i).flatten()[:-1].long(), ttnn.to_torch(w).double()[0, :-1, :T, 0] / sh
            for t in range(T):
                got = {int(e): float(v) for e, v in zip(i, w[:, t]) if v != 0}; ref = {int(e): float(1.5 * s[t, e] / s[t, top[t]].sum()) for e in top[t]}
                if set(got) != set(ref): bad[q] += 1
                else: werr[q] = max(werr[q], max(abs(got[e] / ref[e] - 1) for e in ref))
    r = dict(old_us=us(lambda: old(X)), new_us=us(lambda: gr(X)), old_wrong=bad[0], new_wrong=bad[1], cases=n * T, old_weight_err=werr[0], new_weight_err=werr[1]); res[f"gate + routing T{T}"] = r; print(f"gate + routing T={T}:", {k: round(v, 5) for k, v in r.items()}, flush=True)
for T in (1, 5):
    nk = 6 * T + 1; h = torch.randn(1, nk, 32, 2 * I) * 4; h[..., T:, :] = 0; h[0, 0, 0, :8] = torch.tensor([30.0, -30, 11, -11, 0, 1e-4, 200, -200]); w = torch.zeros(1, nk, 32, 1); w[:, :, :T] = torch.rand(1, nk, T, 1)
    hd, wd = h.bfloat16().double(), w.bfloat16().double(); want = torch.nn.functional.silu(hd[..., :I].clamp(max=10)) * hd[..., I:].clamp(-10, 10) * wd; ht, wt = tile(h, dev), tile(w, dev); act = Act(dev, 10.0)
    def old(h=ht, w=wt):
        g = ttnn.clamp(ttnn.slice(h, (0, 0, 0, 0), (1, nk, 32, I)), max=10.0); u = ttnn.clamp(ttnn.slice(h, (0, 0, 0, I), (1, nk, 32, 2 * I)), min=-10.0, max=10.0)
        return ttnn.multiply(ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]), w)
    a, b = ttnn.to_torch(old())[:, :, :16], ttnn.to_torch(act(ht, wt))[:, :, :16]; r = dict(old_us=us(old), new_us=us(lambda: act(ht, wt)), old_rel=rel(a, want[:, :, :16]), new_rel=rel(b, want[:, :, :16])); res[f"activation T{T}"] = r; print(f"activation T={T}:", {k: round(v, 5) for k, v in r.items()}, flush=True)
    wide = HcWide(dev, D); C = torch.zeros(1, 3, 32, 32); C[0, 1:, :4 * T, :4 * T] = torch.randn(2, 4 * T, 4 * T); H = torch.randn(32, D); H[4 * T:] = 0; X = torch.randn(1, nk, 32, D); X[:, :, T:] = 0
    c, hh, x = C.bfloat16().double(), H.bfloat16().double(), X.bfloat16().double(); want = c[0, 2] @ hh + c[0, 1] @ x[0].sum(0); ct, hh, xt = tile(C, dev), tile(H, dev), tile(X, dev)
    old = lambda: wide.post(ttnn.reshape(ttnn.sum(xt, dim=1, keepdim=True), (32, D)), hh, ct); new = lambda: wide.post(xt, hh, ct)
    r = dict(old_us=us(old), new_us=us(new), old_rel=rel(ttnn.to_torch(old()), want), new_rel=rel(ttnn.to_torch(new()), want)); res[f"sum + hc_post T{T}"] = r; print(f"sum + hc_post T={T}:", {k: round(v, 5) for k, v in r.items()}, flush=True)
save("s48_fused_small.json", res); ttnn.close_device(dev)
