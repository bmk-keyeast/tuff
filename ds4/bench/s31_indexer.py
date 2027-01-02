"""S31: the indexer (scores over every compressed key, exact top 512) as one op, for growing contexts, against fp64."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, tt
from attn_ops import Indexer
dev = open_dev(); res = {}; L1 = ttnn.L1_MEMORY_CONFIG; N = 131072; torch.manual_seed(0)
keys = torch.randn(N, 128).bfloat16(); Kd = tt(keys.float(), dev); kd = keys.double()
for T in (1, 2, 4):
    op = Indexer(dev, 1, tokens=T)
    q = (torch.randn(T * 32, 128)).bfloat16(); w = torch.zeros(T * 32, 32); hw = (torch.randn(T, 32) * 0.02 + 0.01).bfloat16(); w[::32] = hw.float()
    Q, WT = tt(q.float(), dev, mem=L1), tt(w, dev, mem=L1)
    for n in (300, 4096, 32768, 131072 - T):
        P = ttnn.from_torch(torch.tensor([[n - 1] * 8], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
        got = ttnn.to_torch(op(Q, WT, Kd, P)).long(); wrong, gap = 0, 0.0
        for t in range(T):
            s = ((q[t * 32:(t + 1) * 32].double() @ kd[:n + t].t()).relu() * hw[t].double()[:, None]).sum(0); k = min(512, n + t); g = got[t][got[t] != 0xFFFFFFFF]
            want = set(s.topk(k).indices.tolist()); have = set(g.tolist()); assert len(have) == len(g) == k, (len(g), len(have), k)
            bad = have - want; wrong += len(bad)
            if bad: gap = max(gap, ((s.topk(k).values[-1] - s[list(bad)].min()) / s.topk(k).values[-1]).item())
        us = time_trace(dev, lambda: op(Q, WT, Kd, P), iters=60) * 1e6
        res[f"T{T} n{n}"] = dict(us=us, wrong=wrong, worst_gap=gap); print(f"{T} tokens, {n:6d} keys: {us:6.1f} us   rows that fp64 would not pick: {wrong} of {512 * T} (worst {gap:.1e} below the cut)", flush=True)
save("s31_indexer.json", res); ttnn.close_device(dev)
