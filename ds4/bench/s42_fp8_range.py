"""S42: the numeric range of the FP8 GEMV. Layer 0's real dense matrices, with inputs that aim one output at 1 (ordinary) and at 300 (a massive
activation): without the input shift (xs = 0) the large ones are clipped or infinite, with it they are right; ordinary outputs are bit-identical."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, save, tt
from weights import Checkpoint
from native_ops import Fp8Dense, XS
ck = Checkpoint(); dev = open_dev(); res = {}; L1 = ttnn.L1_MEMORY_CONFIG; torch.manual_seed(0); a = "layers.0.attn."; f = "layers.0.ffn.shared_experts."
for nm in ([a + "wq_a.weight", a + "wkv.weight"], a + "wq_b.weight", a + "wo_b.weight", [f + "w1.weight", f + "w3.weight"], f + "w2.weight"):
    W = torch.cat([ck.get(n) for n in nm]) if isinstance(nm, list) else ck.get(nm); r = W.norm(dim=1).argmax(); noise = torch.randn(W.shape[1]) * 0.05; e = {}; ys = {}
    for xs in (0, XS):
        op = Fp8Dense(dev, ck, nm, xs=xs)
        for target in (1.0, 300.0):
            x = torch.zeros(32, W.shape[1]); x[0] = ((W[r] / W[r].square().sum() + noise * 0.02) * target).bfloat16().float(); want = W @ x[0]
            y = ttnn.to_torch(op(tt(x / 2 ** xs, dev, mem=L1))).float()[0]; ys[xs, target] = y; d = y - want
            e[f"xs {xs}, aim {target:g}"] = dict(largest=want.abs().max().item(), rel=(d.norm() / want.norm()).item(), infinite=int((~torch.isfinite(y)).sum()))
        ttnn.deallocate(op.w)
    e["ordinary outputs bit-identical"] = bool(torch.equal(ys[0, 1.0], ys[XS, 1.0])); k = (nm[0] if isinstance(nm, list) else nm).split(".", 2)[2]; res[k] = e
    print(f"{k:28s} " + "  ".join(f"[{n}: rel {v['rel']:.4f}{' INF' if v['infinite'] else ''}]" if isinstance(v, dict) else f"{n}: {v}" for n, v in e.items()), flush=True)
save("s42_fp8_range.json", res); ttnn.close_device(dev)
