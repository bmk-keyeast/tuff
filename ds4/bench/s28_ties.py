"""S28: how close the 6th and the 7th expert are, per decode step, on the CPU reference and on the card (layer 0)."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, save
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile
from native_ops import XS
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_p120_s12_noaq.pt"), weights_only=False)
L, P = 0, rec["prefill"]; torch.set_default_dtype(torch.float32)
R_ = R.import_reference(); args = R.make_args(R_); ck = Checkpoint(); blk = R.load_block(R_, args, ck, L, experts=False)
steps = {P: rec["decode"][L]}; steps.update({p: v[L] for p, v in rec["steps"].items()})
bias = ck.get("layers.0.ffn.gate.bias").float(); gw = ck.get("layers.0.ffn.gate.weight").float()
dev = open_dev(); cfg = Cfg(dev); lay = Layer(cfg, ck, L, blk, expert_fmt="fp4", dense_fmt="fp8"); lay.load_state(rec["decode"][L]["state"], P); res = {}
seen = {}; orig = lay.gate_op                                 # the fused op keeps its scores to itself: the gaps are those of the card's gate input, scored exactly on the host
def spy(x):
    v = ttnn.to_torch(x).double()[0] * 2.0 ** XS; seen["b"] = (torch.nn.functional.softplus(gw.double() @ v).sqrt() + bias.double()).float()
    o = orig(x); seen["picked"] = sorted(ttnn.to_torch(o[0]).flatten()[:6].long().tolist()); return o
lay.gate_op = spy
for p in sorted(steps):
    d = steps[p]; H, PRE = torch.zeros(32, 5120), torch.zeros(32, 32); H[:4] = d["h_in"][0, 0].float(); PRE[0, :4] = d["pre_in"][0, 0].float()
    lay.set_pos(p); lay.forward(tile(H, dev), tile(PRE, dev)); b = seen["b"]; want = sorted(d["experts"].long().tolist())
    v, i = b.topk(8); gap = (v[5] - v[6]).item(); ok = seen["picked"] == want
    res[str(p)] = dict(gap_card=gap, sixth=i[5].item(), seventh=i[6].item(), match=ok, op_as_host=sorted(i[:6].tolist()) == seen["picked"])
    print(f"pos {p}: card 6th {i[5].item():3d} {v[5]:.5f}  7th {i[6].item():3d} {v[6]:.5f}  gap {gap:.5f}  {'match' if ok else 'DIFFERS: reference ' + str(want)}", flush=True)
save("s28_ties.json", res); ttnn.close_device(dev)
