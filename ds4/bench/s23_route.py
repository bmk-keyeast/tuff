"""S23: the routing tail (top-6, weights, index list, weight tiles) as one RISC-V kernel on one core, against the ttnn chain."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, time_trace, save, tt
from native_ops import Route
dev = open_dev(); L1 = ttnn.L1_MEMORY_CONFIG; E, K = 384, 6; res = {}
torch.manual_seed(1)
for T in (1, 2, 4, 6, 8):
    op = Route(dev, T, K, E, 1.5); bad = 0; worst = 0.0
    for trial in range(20):
        sc = torch.nn.functional.softplus(torch.randn(32, E) * 2).sqrt(); bias = torch.randn(E) * 0.3
        if trial % 2:                                                     # tokens that share experts
            sc = (sc[:1] + 0.1 * torch.randn(32, E)).abs()
        b = sc + bias
        S, B = tt(sc, dev, ttnn.float32, mem=L1), tt(b, dev, ttnn.float32, mem=L1)
        i, w = op(S, B); i = ttnn.to_torch(i).flatten().long(); w = ttnn.to_torch(w).float()[0, :, :, 0]
        got = torch.zeros(T, E)
        for s in range(T * K):
            if i[s] != 0xFFFF:
                got[:, i[s]] += w[s, :T]
        want = torch.zeros(T, E)
        for t in range(T):
            e = b[t].topk(K).indices; want[t, e] = sc[t, e] / sc[t, e].sum() * 1.5
        bad += int(((got > 0) != (want > 0)).sum()); worst = max(worst, (got - want).abs().max().item())
        assert (w[-1, :T] == 1).all() and (w[:, T:16] * (torch.arange(len(w)) < len(w) - 1)[:, None]).abs().max() == 0
    t = time_trace(dev, lambda: op(S, B), iters=100) * 1e6
    res[f"T{T}"] = dict(us=t, wrong=bad, max_err=worst)
    print(f"{T} tokens: {t:6.1f} us  wrong experts {bad}  max weight error {worst:.2e}", flush=True)
save("s23_route.json", res); ttnn.close_device(dev)
