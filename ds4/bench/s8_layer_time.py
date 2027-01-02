"""S8: one real decode layer (layer 0, real weights) timed on the card by trace replay, stage by stage."""
import sys, os, json, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile, pad_rows, HC, D
from common import time_trace, save

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
fname = sys.argv[2] if len(sys.argv) > 2 else "bfp8"
fmt = {"fp4": "fp4", "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[fname]
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_2_3_p200.pt"), weights_only=False)
d = rec["decode"][L]; P = rec["prefill"]
torch.set_default_dtype(torch.float32)
M = R.import_reference(); args = R.make_args(M); ck = Checkpoint()
blk = R.load_block(M, args, ck, L)
dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=32768)
dev.enable_program_cache()
cfg = Cfg(dev)
l1w = tuple(a for a in (sys.argv[sys.argv.index("--l1") + 1].split(",") if "--l1" in sys.argv else ()))
lay = Layer(cfg, ck, L, blk, expert_fmt=fmt, dense_fmt="fp8" if fmt == "fp4" else ttnn.bfloat8_b, l1_weights=l1w)
lay.load_state(d["state"], P)
H = tile(pad_rows(d["h_in"][0, 0]), dev)
PRE = tile(pad_rows(d["pre_in"][0, 0][None]), dev, ttnn.float32)
lay.step_tensors()
x = lay.rms(lay.hc_pre(H, PRE), lay.attn_norm)
pre, post, comb = lay.hc_mix(H, "attn")
X = lay.attention(x)

def fixed_pos(fn):
    def f():
        lay.pos = P
        fn()
    return f

stages = {
    "hc_mix": lambda: lay.hc_mix(H, "attn"),
    "hc_pre+norm": lambda: lay.rms(lay.hc_pre(H, PRE), lay.attn_norm),
    "attention": lambda: lay.attention(x),
    "hc_post": lambda: lay.hc_post(X, H, post, comb),
    "moe(routed+shared)": lambda: lay.moe(x),
    "LAYER": lambda: lay.forward(H, PRE),
}
res = {}
for name, fn in stages.items():
    t = time_trace(dev, fixed_pos(fn), iters=30)
    res[name] = t * 1e6
    print(f"{name:20s} {t*1e6:8.1f} us", flush=True)
save(f"s8_layer{L}_{fname}{'_l1' if l1w else ''}.json", res)
ttnn.close_device(dev)
