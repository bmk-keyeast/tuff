"""S9a: per-op times inside one real decode layer (layer 0), each op traced on its own.

Wraps every ttnn function the layer calls so that, during one eager pass, each call is recorded with its arguments;
then each recorded call is replayed alone in a trace and timed. Output: ops sorted by time, grouped by stage.
"""
import sys, os, json, functools, collections, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from weights import Checkpoint
import ref as R
import layer as LY
from layer import Cfg, Layer, tile, pad_rows, HC, D
from common import time_trace, save

L = 0
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_2_3_p200.pt"), weights_only=False)
d = rec["decode"][L]; P = rec["prefill"]
torch.set_default_dtype(torch.float32)
M = R.import_reference(); args = R.make_args(M); ck = Checkpoint()
blk = R.load_block(M, args, ck, L)
dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=32768)
dev.enable_program_cache()
cfg = Cfg(dev)
lay = Layer(cfg, ck, L, blk, expert_fmt=ttnn.bfloat8_b)
lay.load_state(d["state"], P)
H = tile(pad_rows(d["h_in"][0, 0]), dev)
PRE = tile(pad_rows(d["pre_in"][0, 0][None]), dev, ttnn.float32)
lay.step_tensors()
X = tile(torch.randn(32, D), dev)
_, post, comb = lay.hc_mix(H, "attn")

calls = []
stage = ["?"]
NAMES = ["matmul", "rms_norm", "reshape", "slice", "typecast", "transpose", "pad", "add", "multiply", "subtract",
         "softmax", "concat", "clamp", "sqrt", "softplus", "topk", "gather", "sum", "max", "gt", "rsub",
         "reciprocal", "to_layout", "sparse_matmul", "embedding", "divide", "rsqrt", "mean", "to_memory_config", "silu"]
orig = {n: getattr(ttnn, n) for n in NAMES}
orig_sk = ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn


def wrap(name, f):
    @functools.wraps(f)
    def g(*a, **k):
        calls.append((stage[0], name, f, a, k))
        return f(*a, **k)
    return g


for n, f in orig.items():
    setattr(ttnn, n, wrap(n, f))
ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn = wrap("mhc_split_sinkhorn", orig_sk)

for st, fn in [("hc_mix", lambda: lay.hc_mix(H, "attn")), ("hc_pre", lambda: lay.hc_pre(H, PRE)),
               ("attention", lambda: lay.attention(lay.rms(lay.hc_pre(H, PRE), lay.attn_norm))),
               ("moe", lambda: lay.moe(lay.rms(lay.hc_pre(H, PRE), lay.attn_norm))),
               ("hc_post", lambda: lay.hc_post(X, H, post, comb))]:
    stage[0] = st
    lay.pos = P
    fn()
for n, f in orig.items():
    setattr(ttnn, n, f)
ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn = orig_sk

rows = []
seen = 0
for st, name, f, a, k in calls:
    if st == "attention" and name in ("rms_norm", "matmul") and seen < 2 and False:
        continue
    def one(f=f, a=a, k=k):
        out = f(*a, **k)
    try:
        us = time_trace(dev, one, iters=20) * 1e6
    except Exception as e:
        us = float("nan")
    shapes = [tuple(x.shape) for x in a if isinstance(x, ttnn.Tensor)]
    rows.append((st, name, us, str(shapes)))
by = collections.defaultdict(float)
for st, name, us, sh in rows:
    by[st] += us if us == us else 0
for st, name, us, sh in sorted(rows, key=lambda r: -r[2] if r[2] == r[2] else 0)[:40]:
    print(f"{st:10s} {name:20s} {us:8.1f} us  {sh}")
print({k: round(v, 1) for k, v in by.items()}, "ops:", collections.Counter(r[0] for r in rows))
save("s9a_op_profile.json", [dict(stage=a, op=b, us=c, shapes=e) for a, b, c, e in rows])
ttnn.close_device(dev)
