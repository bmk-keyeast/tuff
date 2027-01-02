"""Compare the card's decode layer with DeepSeek's reference, stage by stage, on the same inputs.

    python test_layer.py 0 [bfp8|bfp4] [--moe]

The reference block (ref.load_block) is loaded with the caches the CPU run saved (results/ref_L0_2_3_p200.pt) and
each stage's reference is the block's own submodule on the same input as the card's stage.
"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile, pad_rows, HC, D

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
fmt = {"fp4": "fp4", "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[sys.argv[2] if len(sys.argv) > 2 else "bfp8"]
do_moe = "--moe" in sys.argv
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_2_3_p200.pt"), weights_only=False)
d = rec["decode"][L]
P = rec["prefill"]
torch.set_default_dtype(torch.float32)
M = R.import_reference(); args = R.make_args(M); ck = Checkpoint()
blk = R.load_block(M, args, ck, L)
for n, b in blk.named_buffers():
    if n in d["state"]:
        b.copy_(d["state"][n])

pcc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
def report(name, got, ref):
    print(f"{name:14s} PCC {pcc(got, ref):.5f}  rel {rel(got, ref):.4f}", flush=True)

dev = ttnn.open_device(device_id=0, trace_region_size=256 << 20, l1_small_size=32768)
dev.enable_program_cache()
cfg = Cfg(dev)
lay = Layer(cfg, ck, L, blk, expert_fmt=fmt, dense_fmt="fp8" if fmt == "fp4" else ttnn.bfloat8_b, load_experts=do_moe)
lay.load_state(d["state"], P)
T = lambda t, rows=32: ttnn.to_torch(t).float()[:rows]

h_in, pre_in = d["h_in"], d["pre_in"]                          # [1,1,4,5120], [1,1,4]
H = tile(pad_rows(h_in[0, 0]), dev)
PRE = tile(pad_rows(pre_in[0, 0][None]), dev, ttnn.float32)
with torch.inference_mode():
    # 1. hc mixes (attn)
    r_pre, r_post, r_comb = blk.hc_mixes(h_in, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
    a_pre, a_post, a_comb = lay.hc_mix(H, "attn")
    report("hc_attn pre", T(a_pre, 1)[0, :HC], r_pre[0, 0])
    report("hc_attn post", T(a_post, 1)[0, :HC], r_post[0, 0])
    report("hc_attn comb", T(a_comb, 1)[0, :HC * HC], r_comb[0, 0].flatten())
    # 2. hc_pre + norm
    r_x = blk.attn_norm(blk.hc_pre(h_in, pre_in))
    x = lay.rms(lay.hc_pre(H, PRE), lay.attn_norm)
    report("attn input", T(x, 1)[0], r_x[0, 0])
    # 3. attention (same input as the card: the reference's)
    r_att = blk.attn(r_x, P)
    X = lay.attention(tile(pad_rows(r_x[0]), dev))
    report("attention", T(X, 1)[0], r_att[0, 0])
    # 4. hc_post
    r_h = blk.hc_post(r_att, h_in, r_post, r_comb)
    H2 = lay.hc_post(tile(pad_rows(r_att[0]), dev), H, a_post, a_comb)
    report("hc_post attn", T(H2, HC), r_h[0, 0])
    if do_moe:
        r_fpre, r_fpost, r_fcomb = blk.hc_mixes(r_h, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)
        r_x2 = blk.ffn_norm(blk.hc_pre(r_h, r_pre))
        r_y = blk.ffn(r_x2)
        y = lay.moe(tile(pad_rows(r_x2[0]), dev))
        w, ix = blk.ffn.gate(r_x2.view(-1, D))
        print("experts card", sorted(ttnn.to_torch(lay._last_idx).flatten()[:6].int().tolist()),
              "ref", sorted(ix.flatten().tolist()))
        report("moe", T(y, 1)[0], r_y[0, 0])
        # whole layer from the layer's own input
        lay.load_state(d["state"], P)
        Hout, pre_out = lay.forward(H, PRE)
        report("LAYER h_out", T(Hout, HC), d["h_out"][0, 0])
        report("LAYER pre_out", T(pre_out, 1)[0, :HC], d["pre_out"][0, 0])
ttnn.close_device(dev)
