"""S7a: how much TT block-float formats lose on the real 1214 weights (host only, tt-metal's own packer).

Layout A: W^T [in, out] as in1 of x @ W^T: a BFP block is 16 outputs of one input (crosses FP4 scale rows).
Layout B: W [out, in] as in0 of W @ x: a BFP block is 16 inputs of one output (inside one FP4 scale block).
SNR in dB of the weight (10 log10 |w|^2 / |w - q(w)|^2), and of a GEMV output on a random activation.
"""
import sys, os, json, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weights import Checkpoint

ck = Checkpoint()
L = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def rt(w, dt):
    return ttnn.to_torch(ttnn.from_torch(w, dtype=dt, layout=ttnn.TILE_LAYOUT)).float()


def snr(ref, q):
    return 10 * torch.log10(ref.pow(2).sum() / (ref - q).pow(2).sum().clamp_min(1e-30)).item()


torch.manual_seed(0)
res = {}
names = [f"layers.{L}.ffn.experts.{e}.w{i}.weight" for e in (0, 7, 100) for i in (1, 2, 3)]
names += [f"layers.{L}.ffn.shared_experts.w1.weight", f"layers.{L}.ffn.shared_experts.w2.weight",
          f"layers.{L}.attn.wq_a.weight", f"layers.{L}.attn.wq_b.weight", f"layers.{L}.attn.wkv.weight",
          f"layers.{L}.attn.wo_a.weight", f"layers.{L}.attn.wo_b.weight", f"layers.{L}.ffn.gate.weight"]
for n in names:
    w = ck.get(n)  # [out, in]
    x = torch.randn(w.shape[1])
    y = w @ x
    row = {}
    for fmt, dt in (("bfp8", ttnn.bfloat8_b), ("bfp4", ttnn.bfloat4_b), ("bf16", ttnn.bfloat16)):
        qa = rt(w.t().contiguous(), dt).t()   # layout A
        qb = rt(w.contiguous(), dt)           # layout B
        row[fmt] = {"A_w": snr(w, qa), "B_w": snr(w, qb), "A_y": snr(y, qa @ x), "B_y": snr(y, qb @ x)}
    short = n.replace(f"layers.{L}.", "")
    print(f"{short:28s} " + "  ".join(f"{f}: A {r['A_w']:5.1f} B {r['B_w']:5.1f} dB" for f, r in row.items()), flush=True)
    res[short] = row
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
json.dump(res, open(os.path.join(os.path.dirname(__file__), "..", "results", f"s7a_format_snr_L{L}.json"), "w"), indent=1)
