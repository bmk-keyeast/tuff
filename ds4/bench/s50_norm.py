"""S50: the RMS norms as one op each, against fp64 and against the ttnn chains they replace (1 and 5 tokens; the worst token row counts)."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, time_trace, save
from hc_ops import HcWide, Norm
from layer import Cfg, tile, _Norm
dev = open_dev(); cfg = Cfg(dev); torch.manual_seed(0); res = {}; us = lambda f: time_trace(dev, f, iters=40) * 1e6
def rel(a, b, T): return max(((a[t].double() - b[t]).norm() / b[t].norm()).item() for t in range(T))
nrm = lambda y, w: y * w.double() / (y.square().mean(-1, keepdim=True) + 1e-20).sqrt()
for T in (1, 5):
    H, P = torch.randn(32, 5120) * torch.rand(32, 1) * 20, torch.zeros(32, 32); H[4 * T:] = 0; H[:, 7] *= 30
    for t in range(T): P[t, 4 * t:4 * t + 4] = torch.randn(4)
    w = (1 + 0.3 * torch.randn(5120)).bfloat16().float(); h, p = tile(H, dev), tile(P, dev); want = nrm(P.bfloat16().double() @ H.bfloat16().double(), w); wide, old, new = HcWide(dev, 5120), _Norm(cfg, w, 10), Norm(dev, [w], T, pre=True)
    fo, fn = (lambda: old(wide.pre(h, p), 1e-20)), (lambda: new(h, p)); y = ttnn.to_torch(fn()).float(); assert bool((y[T:] == 0).all())
    r = dict(old_rel=rel(ttnn.to_torch(fo()), want, T), new_rel=rel(y, want, T), old_us=us(fo), new_us=us(fn)); res[f"hc_pre + norm T{T}"] = r; print(f"hc_pre + norm T={T}:", {k: round(v, 5) for k, v in r.items()}, flush=True)
    X = torch.zeros(32, 1792); X[:T] = torch.randn(T, 1792) * 3; wq, wk = (1 + 0.3 * torch.randn(1280)).bfloat16().float(), (1 + 0.3 * torch.randn(512)).bfloat16().float(); x = tile(X, dev); xd = X.bfloat16().double()
    a, b, new = _Norm(cfg, wq, 10), _Norm(cfg, wk, 8), Norm(dev, [wq, wk], T, grid=(8, 7)); fo, fn = (lambda: (a(ttnn.slice(x, (0, 0), (32, 1280)), 1e-20), b(ttnn.slice(x, (0, 1280), (32, 1792)), 1e-20))), (lambda: new(x))
    wt = nrm(xd[:, :1280], wq), nrm(xd[:, 1280:], wk); r = dict(old_rel=max(rel(ttnn.to_torch(u), v, T) for u, v in zip(fo(), wt)), new_rel=max(rel(ttnn.to_torch(u), v, T) for u, v in zip(fn(), wt)), old_us=us(fo), new_us=us(fn))
    res[f"q and kv norm T{T}"] = r; print(f"q and kv norm T={T}:", {k: round(v, 5) for k, v in r.items()}, flush=True)
save("s50_norm.json", res); ttnn.close_device(dev)
