"""S26: one decode step over T consecutive tokens (what verifying T - 1 drafts costs), all native formats and fused ops, layer 0,
checked token by token against the CPU reference of 12 consecutive decode steps; then timed on a captured trace."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile
from native_ops import Prefetch
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_p120_s12_noaq.pt"), weights_only=False)
L, P = rec["layers"][0], rec["prefill"]; torch.set_default_dtype(torch.float32)
M = R.import_reference(); args = R.make_args(M); ck = Checkpoint(); blk = R.load_block(M, args, ck, L, experts=False)
steps = {P: rec["decode"][L]}; steps.update({p: v[L] for p, v in rec["steps"].items()})
dev = open_dev(); cfg = Cfg(dev); res = {}; base = None; pf = None if "noprefetch" in sys.argv else Prefetch(dev)
pcc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()
for T in [int(a) for a in sys.argv[1:] if a.isdigit()] or (1, 2, 3, 4, 6):
    lay = Layer(cfg, ck, L, blk, expert_fmt="fp4", dense_fmt="fp8", tokens=T, load_experts=base is None, prefetch=pf)
    if base is not None: lay.share_experts(base)
    lay.load_state(rec["decode"][L]["state"], P); worst = 1.0; wrong = 0; slots = []
    for p0 in range(P, P + 12 - T + 1, T):
        H, PRE = torch.zeros(32, 5120), torch.zeros(32, 32)
        for t in range(T):
            d = steps[p0 + t]; H[4 * t:4 * t + 4] = d["h_in"][0, 0].float(); PRE[t, 4 * t:4 * t + 4] = d["pre_in"][0, 0].float()
        lay.set_pos(p0); H, PRE = tile(H, dev), tile(PRE, dev)
        out = ttnn.to_torch(lay.forward(H, PRE)[0]).float(); idx = ttnn.to_torch(lay._last_idx).flatten().long(); used = idx[:-1][idx[:-1] != 0xFFFF]; slots.append(len(used))
        for t in range(T):
            worst = min(worst, pcc(out[4 * t:4 * t + 4], steps[p0 + t]["h_out"][0, 0].float()))
        want = set(sum((steps[p0 + t]["experts"].long().tolist() for t in range(T)), [])); wrong += len(want ^ set(used.tolist()))
    lay.set_pos(p0); t = time_trace(dev, lambda: lay.forward(H, PRE), iters=30) * 1e6
    x = lay.rms(lay.hcw.pre(H, PRE), lay.attn_norm); ta = time_trace(dev, lambda: lay.attention(x), iters=30) * 1e6; tm = time_trace(dev, lambda: lay.moe(x), iters=30) * 1e6
    res[f"T{T}"] = dict(us=t, attention_us=ta, moe_us=tm, per_token_us=t / T, worst_pcc=worst, wrong_experts=wrong, experts_read_last=slots[-1], experts_read_mean=sum(slots) / len(slots))
    print(f"T={T}: {t:7.1f} us ({t / T:6.1f}/token)  attention {ta:6.1f}  moe {tm:6.1f}  distinct experts {slots} of {6 * T}   worst PCC {worst:.5f}, wrong experts {wrong}", flush=True)
    if base is None: base = lay
    if pf: [ttnn.deallocate(t) for t in (lay.hc["attn"].fn, lay.hc["ffn"].fn, lay.attn.table)]
    for w in (lay.wqkv, lay.wq_b, lay.wo_a, lay.wo_b): ttnn.deallocate(w.w)
save("s26_multitoken_noprefetch.json" if pf is None else "s26_multitoken.json", res); ttnn.close_device(dev)
