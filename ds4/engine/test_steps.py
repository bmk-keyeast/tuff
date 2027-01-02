"""Several consecutive decode steps of one layer on the card against the CPU reference.

The card keeps its own KV ring (paged_update_cache) from step to step; the reference (ref.py --steps N) gives each
step's input and output. Positions 120.. cross the ring wrap (128) and the not-yet-full window mask.
    python test_steps.py [ref file] [bfp8|bfp4|fp4] [prefetch]
"""
import sys, os, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile, pad_rows
from native_ops import Prefetch

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_p120_s12.pt")
fmt = {"fp4": "fp4", "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[sys.argv[2] if len(sys.argv) > 2 else "bfp8"]
rec = torch.load(path, weights_only=False)
L = rec["layers"][0]; P = rec["prefill"]
torch.set_default_dtype(torch.float32)
M = R.import_reference(); args = R.make_args(M); ck = Checkpoint()
blk = R.load_block(M, args, ck, L, experts=False)
dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=32768)
cfg = Cfg(dev)
lay = Layer(cfg, ck, L, blk, expert_fmt=fmt, dense_fmt="fp8" if fmt == "fp4" else ttnn.bfloat8_b, prefetch=Prefetch(dev) if "prefetch" in sys.argv else None)
lay.load_state(rec["decode"][L]["state"], P)
steps = {P: rec["decode"][L]}
steps.update({p: v[L] for p, v in rec["steps"].items()})
pcc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
worst = 1.0
for p in sorted(steps):
    d = steps[p]
    assert lay.pos == p
    H = tile(pad_rows(d["h_in"][0, 0]), dev)
    PRE = tile(pad_rows(d["pre_in"][0, 0][None]), dev, ttnn.float32)
    Ho, pre = lay.forward(H, PRE)
    if lay.native:
        lay.set_pos(p + 1)
    got = ttnn.to_torch(Ho).float()[:4]
    want = d["h_out"][0, 0].float()
    c = pcc(got, want); worst = min(worst, c)
    ce = sorted(ttnn.to_torch(lay._last_idx).flatten()[:6].long().tolist())
    re_ = sorted(d["experts"].long().tolist()) if "experts" in d else None
    same = "" if re_ is None else ("experts match" if ce == re_ else f"EXPERTS DIFFER card {ce} ref {re_}")
    print(f"pos {p} (slot {p % 128:3d}): h_out PCC {c:.5f} rel {rel(got, want):.4f}  {same}", flush=True)
print(f"worst PCC over {len(steps)} steps: {worst:.5f}")
ttnn.close_device(dev)
