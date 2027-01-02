"""S43: the fused output head (engine/head_ops.py) with the real head over 1257 real final hidden states: does it name the token the full bf16 head
names, and what does it cost?"""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
from layer import Cfg, tile
from head_ops import Head
T_ = os.environ.get("DS4_TMP", "/mnt/data500/dsv41-accept"); hid, am = torch.load(T_ + "/hidden.pt"), torch.load(T_ + "/hidden_argmax.pt"); dev = open_dev(); cfg = Cfg(dev)
W = Checkpoint().raw("head.weight").clone(); h = Head(cfg, W, tokens=8); N = len(am); same, depth, wrong = 0, 0, []
for i in range(0, N, 8):
    n = min(8, N - i); x = torch.zeros(32, 5120); x[:n] = hid[i:i + n]; ids, lg = h(tile(x, dev)); ids, lg = ttnn.to_torch(ids).long().view(8, 32), ttnn.to_torch(lg).float()
    for t in range(n):
        k = lg[t * 32:t * 32 + 32, t].argmax(); same += int(ids[t, k] == am[i + t]); depth = max(depth, int(k))
        if ids[t, k] != am[i + t]: l = hid[i + t] @ W[[int(am[i + t]), int(ids[t, k])]].float().t(); wrong.append(float(l[0] - l[1]))
res = dict(tokens=N, same_as_cpu=same, deepest_winner_rank=depth + 1, logit_gaps_of_the_others=wrong); print(res, flush=True)
for T in (1, 5, 8):
    h.T = T; X = tile(x, dev); h(X); t = time_trace(dev, lambda: h(X), iters=20) * 1e6; t4 = time_trace(dev, lambda: h(X, exact=False), iters=20) * 1e6
    lg = ttnn.matmul(X, h.w4, program_config=h.pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=h.ck, dtype=ttnn.bfloat16); tp = time_trace(dev, lambda: h.pick(lg), iters=20) * 1e6
    res[f"T{T}"] = dict(us=t, draft_us=t4, pick_us=tp); print(f"{T} tokens: {t:.1f} us exact, {t4:.1f} us shortlist only (draft), of which the pick {tp:.1f} us", flush=True); ttnn.deallocate(lg)
save("s43_head.json", res); ttnn.close_device(dev)
