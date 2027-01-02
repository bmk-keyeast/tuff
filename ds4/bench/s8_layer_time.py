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
blk = R.load_block(M, args, ck, L, experts=False)
dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=32768)
dev.enable_program_cache()
cfg = Cfg(dev)
l1w = tuple(a for a in (sys.argv[sys.argv.index("--l1") + 1].split(",") if "--l1" in sys.argv else ()))
lay = Layer(cfg, ck, L, blk, expert_fmt=fmt, dense_fmt="fp8" if fmt == "fp4" else ttnn.bfloat8_b, l1_weights=l1w)
lay.load_state(d["state"], P)
H = tile(pad_rows(d["h_in"][0, 0]), dev)
PRE = tile(pad_rows(d["pre_in"][0, 0][None]), dev, ttnn.float32)
if not lay.native:
    lay.step_tensors()
x = lay.rms(lay.hc_pre(H, PRE), lay.attn_norm)
if not lay.native:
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
if lay.native:                                                       # the fused ops (S21-S24)
    PRE = ttnn.typecast(PRE, ttnn.bfloat16)
    coef = lay.hc["attn"](H)
    def routing():
        lg = ttnn.matmul(x, lay.gate_w, program_config=lay.pc["gate"], memory_config=ttnn.L1_MEMORY_CONFIG,
                         compute_kernel_config=cfg.ck_hifi, dtype=ttnn.float32)
        sc = ttnn.sqrt(ttnn.softplus(lg, beta=1.0, threshold=20.0))
        return lay.route_op(sc, ttnn.add(sc, lay.gate_bias_t))
    idx16, wk = routing()
    qkv = lay.wqkv(x); qr = lay.rms(ttnn.slice(qkv, (0, 0), (32, 1280)), lay.q_norm); kvn = lay.rms(ttnn.slice(qkv, (0, 1280), (32, 1792)), lay.kv_norm)
    qh = lay.wq_b(qr); woa = lay.wo_a(lay.attn.out)
    h13 = lay.op13(x, lay.W13, idx16, lay.sh13); a2 = ttnn.slice(h13, (0, 0, 0, 0), (1, 7, 32, 2304)); y2 = lay.op2(a2, lay.W2, idx16, lay.sh2)
    stages.update({"hc_mix": lambda: lay.hc["attn"](H), "hc_pre+norm": lambda: lay.rms(lay.hcw.pre(H, PRE), lay.attn_norm),
                   "hc_post": lambda: lay.hcw.post(X, H, coef), "  gate + routing": routing, "  wq_a + wkv": lambda: lay.wqkv(x), "  wq_b": lambda: lay.wq_b(qr), "  window attention": lambda: lay.attn(qh, kvn, lay.ring, lay.pos_t),
                   "  wo_a": lambda: lay.wo_a(lay.attn.out), "  wo_b": lambda: lay.wo_b(woa),
                   "  W13 (7 experts)": lambda: lay.op13(x, lay.W13, idx16, lay.sh13), "  W2 (7 experts)": lambda: lay.op2(a2, lay.W2, idx16, lay.sh2),
                   "  sum over experts": lambda: ttnn.sum(y2, dim=1, keepdim=True)})
    stages["LAYER"] = stages.pop("LAYER")
res = {}
for name, fn in stages.items():
    t = time_trace(dev, fixed_pos(fn), iters=30)
    res[name] = t * 1e6
    print(f"{name:20s} {t*1e6:8.1f} us", flush=True)
save(f"s8_layer{L}_{fname}{'_l1' if l1w else ''}.json", res)
ttnn.close_device(dev)
