"""S35: what one DSpark draft pass costs on the card. Draft layer mtp.0 (real dense weights and gate, top-3 of 128) runs in the engine over its
5 draft tokens; experts are layer 0's pages (timing only). Then main_proj, which feeds newly accepted tokens to the draft layers."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R, layer as Y
from accept import load_mtp
from native_ops import Prefetch, Fp8Dense
Y.K, Y.E = 3, 128; T = 5; torch.set_default_dtype(torch.float32)
class Mtp:                                                            # mtp.0's tensors under the names of layer 0
    def __init__(self, ck): self.ck = ck
    def __getattr__(self, f):
        g = getattr(self.ck, f); q = lambda n: n.replace("layers.0.", "mtp.0.", 1) if isinstance(n, str) else [q(i) for i in n]
        return (lambda n, *a, **k: g(q(n), *a, **k)) if callable(g) else g
M = R.import_reference(act_quant_on=False); args = R.make_args(M); ck = Checkpoint()
rl = R.load_block; R.load_block = lambda *a, **k: rl(*a, **dict(k, experts=False)); blk = load_mtp(M, args, ck, 0)[0]
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_p120_s12_noaq.pt"), weights_only=False); P = rec["prefill"]
steps = {P: rec["decode"][0]}; steps.update({p: v[0] for p, v in rec["steps"].items()})
dev = open_dev(); lay = Y.Layer(Y.Cfg(dev), Mtp(ck), 0, blk, expert_fmt="fp4", dense_fmt="fp8", tokens=T, n_experts=384, prefetch=Prefetch(dev))
lay.load_state(rec["decode"][0]["state"], P); H, PRE = torch.zeros(32, 5120), torch.zeros(32, 32); res = {}
for t in range(T): H[4 * t:4 * t + 4] = steps[P + t]["h_in"][0, 0].float(); PRE[t, 4 * t:4 * t + 4] = steps[P + t]["pre_in"][0, 0].float()
H, PRE = Y.tile(H, dev), Y.tile(PRE, dev); route = lay.route_op
for used in (15, 12, 9, 6):                                          # distinct experts of the 5 x 3 picks: forced (the router still runs)
    fixed = ttnn.from_torch(torch.tensor(list(range(used)) + [0xFFFF] * (15 - used) + [0]).view(1, 1, 1, 16).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=Y.L1)
    lay.route_op = lambda s, b: (fixed, route(s, b)[1])
    lay.forward(H, PRE); res[f"layer, {used} experts"] = t = time_trace(dev, lambda: lay.forward(H, PRE), iters=30) * 1e6; print(f"draft layer, 5 tokens, {used:2d} distinct experts: {t:7.1f} us", flush=True)
mp = Fp8Dense(dev, ck, "mtp.0.main_proj.weight"); x = Y.tile(torch.randn(32, 15360), dev); mp(x)
res["main_proj"] = t = time_trace(dev, lambda: mp(x), iters=50) * 1e6; print(f"main_proj 15360 -> 5120: {t:.1f} us")
save("s35_draft_layer.json", res); ttnn.close_device(dev)
