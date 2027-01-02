"""S27: which FP8 weights are worth keeping in SRAM (pages interleaved over the cores' L1), with the native-format engine: each
weight alone, then pairs, then the whole layer. Same kernels, only the page addresses change."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_p120_s12_noaq.pt"), weights_only=False)
L, P = rec["layers"][0], rec["prefill"]; torch.set_default_dtype(torch.float32)
M = R.import_reference(); args = R.make_args(M); ck = Checkpoint(); blk = R.load_block(M, args, ck, L, experts=False)
dev = open_dev(); cfg = Cfg(dev); res = {}; L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
lay = Layer(cfg, ck, L, blk, expert_fmt="fp4", dense_fmt="fp8"); d = rec["decode"][L]; lay.load_state(d["state"], P)
H, PRE = torch.zeros(32, 5120), torch.zeros(32, 32); H[:4] = d["h_in"][0, 0].float(); PRE[0, :4] = d["pre_in"][0, 0].float()
want = d["h_out"][0, 0].float(); H, PRE = tile(H, dev), tile(PRE, dev)
pcc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()
holders = {"wq_a+wkv": (lay.wqkv, "w"), "wq_b": (lay.wq_b, "w"), "wo_a": (lay.wo_a, "w"), "wo_b": (lay.wo_b, "w"), "shared w1+w3": (lay, "sh13"), "shared w2": (lay, "sh2")}
dram = {n: getattr(o, a) for n, (o, a) in holders.items()}
MB = lambda n: dram[n].shape[0] * 4096 / 1e6
base = time_trace(dev, lambda: lay.forward(H, PRE), iters=30) * 1e6; res["all in DRAM"] = dict(us=base, MB=0); print(f"{'all in DRAM':34s}          {base:6.1f} us", flush=True)
for combo in (["wq_a+wkv"], ["wq_b"], ["wo_a"], ["wo_b"], ["shared w1+w3"], ["shared w2"], ["wq_b", "wo_a"], ["wq_b", "shared w1+w3"], ["wo_a", "wo_b"]):
    mb = sum(MB(n) for n in combo); nm = " + ".join(combo); held = []
    try:
        for n in combo:
            o, a = holders[n]; w = ttnn.to_memory_config(dram[n], L1); held.append(w); setattr(o, a, w)
        out = ttnn.to_torch(lay.forward(H, PRE)[0]).float()[:4]
        t = time_trace(dev, lambda: lay.forward(H, PRE), iters=30) * 1e6
        res[nm] = dict(us=t, MB=mb, pcc=pcc(out, want)); print(f"{nm:34s} {mb:6.1f} MB {t:6.1f} us  saves {base - t:5.1f} us = {(base - t) / mb:4.2f} us/MB  PCC {pcc(out, want):.5f}", flush=True)
    except RuntimeError as e:
        res[nm] = dict(MB=mb, error=str(e)[:300]); print(f"{nm:34s} {mb:6.1f} MB does not fit: {[l for l in str(e).splitlines() if 'L1' in l or 'memory' in l][:1]}", flush=True)
    for n in combo: setattr(*holders[n], dram[n])
    for w in held: ttnn.deallocate(w)
save("s27_sram.json", res); ttnn.close_device(dev)
