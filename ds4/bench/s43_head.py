"""S43 / S45: the fused output head (engine/head_ops.py) with the real head over 1257 real final hidden states: does it name the token the full bf16
head names, how sure is that, and what does it cost? (S43, with ttnn's bfp4 matmul, a separate pick and 32 candidates: 1456 / 1565 us.)"""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
from layer import Cfg, tile
from head_ops import Head, pack_bfp4
T_ = os.environ.get("DS4_TMP", "/mnt/data500/dsv41-accept"); hid, am = torch.load(T_ + "/hidden.pt"), torch.load(T_ + "/hidden_argmax.pt")
W = Checkpoint().raw("head.weight").clone(); dev = open_dev(); cfg = Cfg(dev); h = Head(cfg, W, tokens=8); N, K = len(am), h.K; same, wrong, ms, lost = 0, [], [], 0
for i in range(0, N, 8):
    n = min(8, N - i); x = torch.zeros(32, 5120); x[:n] = hid[i:i + n]; ids, lg, cut = h(tile(x, dev)); ids, lg, cut = ttnn.to_torch(ids).long().view(8, K), ttnn.to_torch(lg).float(), ttnn.to_torch(cut).float()[0, ::4]
    for t in range(n):
        l = lg[t * K:t * K + K, t]; k = l.argmax(); same += int(ids[t, k] == am[i + t]); lost += int(am[i + t] not in ids[t]); ms.append(float(h.margin(l[k], cut[t], x[t].norm()))); assert len(set(ids[t].tolist())) == K
        if ids[t, k] != am[i + t]: q = hid[i + t] @ W[[int(am[i + t]), int(ids[t, k])]].float().t(); wrong.append(float(q[0] - q[1]))
ms = torch.tensor(ms); res = dict(tokens=N, K=K, same_as_cpu=same, winner_not_listed=lost, logit_gaps_of_the_others=wrong, margin_sigmas=dict(min=float(ms.min()), p1=float(ms.quantile(.01)), median=float(ms.median())), below_6=int((ms < 6).sum())); print(res, flush=True)
if "parts" in sys.argv:
    h.T = 1; X = tile(x, dev); ids = h.rank(X)[0]; em = lambda: ttnn.embedding(ids, h.rows, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG); r = ttnn.reshape(em(), (K, 5120)); print("embedding", time_trace(dev, em, iters=20) * 1e6, "matmul", time_trace(dev, lambda: ttnn.matmul(r, X, transpose_b=True, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg.ck_hifi, dtype=ttnn.float32), iters=20) * 1e6, "tokens: parts")
for T in (1, 5, 8):
    h.T = T; X = tile(x, dev); h(X); t = time_trace(dev, lambda: h(X), iters=20) * 1e6; t4 = time_trace(dev, lambda: h.rank(X), iters=20) * 1e6
    res[f"T{T}"] = dict(us=t, rank_us=t4); print(f"{T} tokens: {t:.1f} us, of which the ranking {t4:.1f} us ({4040 * 160 * 576 / t4 / 1e3:.0f} GB/s)", flush=True)
if "inflight" in sys.argv:
    for f in (1, 2, 3, 4):
        h.g.inflight = f; r = []
        for T in (1, 5): h.T = T; r.append(time_trace(dev, lambda: h.rank(X), iters=20) * 1e6)
        print(f"tokens: {f} pages in flight: ranking {r[0]:.1f} us (1), {r[1]:.1f} (5)")
save("s45_head.json", res); ttnn.close_device(dev)
