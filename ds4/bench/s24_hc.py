"""S24: the hyper-connection block as fused ops, for 1..8 tokens, against exact fp64 math (layer 0's real weights)."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, tt
from weights import Checkpoint
from hc_ops import HcMix, HcWide
ck = Checkpoint(); dev = open_dev(); res = {}; D = 5120
fn, base, scale = (ck.raw(f"layers.0.hc_attn_{n}").float() for n in ("fn", "base", "scale"))
def exact(h):                                                                  # [T, 4, D] -> pre, post, comb
    x = h.double().flatten(1); m = x @ fn.double().t() * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-20)
    s, b = scale.double(), base.double()
    pre = torch.sigmoid(m[:, :4] * s[0] + b[:4]) + 1e-6; post = 2 * torch.sigmoid(m[:, 4:8] * s[1] + b[4:8])
    c = (m[:, 8:] * s[2] + b[8:]).view(-1, 4, 4).softmax(-1) + 1e-6
    c = c / (c.sum(1, keepdim=True) + 1e-6)
    for _ in range(19):
        c = c / (c.sum(2, keepdim=True) + 1e-6); c = c / (c.sum(1, keepdim=True) + 1e-6)
    return pre, post, c
torch.manual_seed(0)
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_p120_s12_noaq.pt"), weights_only=False)
real = torch.stack([rec["decode"][0]["h_in"][0, 0]] + [rec["steps"][p][0]["h_in"][0, 0] for p in sorted(rec["steps"])]).float()
wide = HcWide(dev, D)
for T in (1, 2, 4, 6, 8):
    h = real[:T] + 0.1 * torch.randn(T, 4, D) * real[:T].std(); h = h.bfloat16().float()
    Hh = torch.zeros(32, D); Hh[:4 * T] = h.view(-1, D); H = tt(Hh, dev, mem=ttnn.L1_MEMORY_CONFIG)
    Xh = torch.zeros(32, D); Xh[:T] = torch.randn(T, D); Xh = Xh.bfloat16().float(); X = tt(Xh, dev, mem=ttnn.L1_MEMORY_CONFIG)
    mix = HcMix(dev, fn, base, scale, tokens=T)
    c = mix(H); ch = ttnn.to_torch(c).double()[0]
    pre, post, comb = exact(h)
    want = torch.zeros(3, 32, 32).double()
    for t in range(T):
        want[0, t, 4 * t:4 * t + 4] = pre[t]; want[1, 4 * t:4 * t + 4, t] = post[t]; want[2, 4 * t:4 * t + 4, 4 * t:4 * t + 4] = comb[t].t()
    e = [(ch[i] - want[i]).abs().max().item() for i in range(3)]
    x = ttnn.to_torch(wide.pre(H, c)).double(); hp = ttnn.to_torch(wide.post(X, H, c)).double()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    r1, r2 = rel(x, want[0] @ Hh.double()), rel(hp, want[2] @ Hh.double() + want[1] @ Xh.double())
    t1, t2, t3 = (time_trace(dev, f, iters=100) * 1e6 for f in (lambda: mix(H), lambda: wide.pre(H, c), lambda: wide.post(X, H, c)))
    res[f"T{T}"] = dict(mix_us=t1, pre_us=t2, post_us=t3, max_err_pre_post_comb=e, rel_pre=r1, rel_post=r2)
    print(f"{T} tokens: mix {t1:5.1f} us  pre {t2:5.1f}  post {t3:5.1f}   max coef err {e[0]:.1e} {e[1]:.1e} {e[2]:.1e}  rel x {r1:.1e}  H' {r2:.1e}", flush=True)
save("s24_hc.json", res); ttnn.close_device(dev)
