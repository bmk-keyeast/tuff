"""S47: every op of the native layer 0, traced alone, in order: where do the ~200 us above the weight-streaming time go?"""
import os, sys, functools, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile
from native_ops import Prefetch
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_p120_s12_noaq.pt"), weights_only=False); P = rec["prefill"]; d = rec["decode"][0]; torch.set_default_dtype(torch.float32)
M = R.import_reference(); ck = Checkpoint(); blk = R.load_block(M, R.make_args(M), ck, 0, experts=False); dev = open_dev(); cfg = Cfg(dev)
lay = Layer(cfg, ck, 0, blk, expert_fmt="fp4", dense_fmt="fp8", prefetch=Prefetch(dev)); lay.load_state(d["state"], P)
H, PRE = torch.zeros(32, 5120), torch.zeros(32, 32); H[:4] = d["h_in"][0, 0].float(); PRE[0, :4] = d["pre_in"][0, 0].float(); H, PRE = tile(H, dev), tile(PRE, dev); lay.forward(H, PRE); lay.set_pos(P)
calls, depth = [], [0]; names = [n for n in dir(ttnn) if callable(getattr(ttnn, n)) and type(getattr(ttnn, n)).__name__ in ("FastOperation", "Operation")] + ["generic_op"]; orig = {}
def wrap(n, f):
    @functools.wraps(f, updated=())
    def g(*a, **k):
        if depth[0]: return f(*a, **k)
        depth[0] = 1
        try: out = f(*a, **k)
        finally: depth[0] = 0
        fr = sys._getframe(1); calls.append((n, fr.f_code.co_qualname, f, a, k)); return out
    return g
for n in dict.fromkeys(names):
    if n not in ("allocate_tensor_on_device", "deallocate", "from_torch", "to_torch"): orig[n] = getattr(ttnn, n); setattr(ttnn, n, wrap(n, orig[n]))
lay.forward(H, PRE)
for n, f in orig.items(): setattr(ttnn, n, f)
rows = []; whole = time_trace(dev, lambda: lay.forward(H, PRE), iters=30) * 1e6
for n, who, f, a, k in calls:
    try: us = time_trace(dev, lambda: f(*a, **k), iters=20) * 1e6
    except Exception as e: us = float("nan"); print("failed", n, who, str(e)[:80])
    sh = [tuple(x.shape) for x in (a[0] if n == "generic_op" else a) if isinstance(x, ttnn.Tensor)]; rows.append(dict(op=n, by=who, us=us, shapes=str(sh))); print(f"op {us:7.1f}  {n:12s} {who:32s} {sh}")
print(f"op sum {sum(r['us'] for r in rows):.1f}, layer {whole:.1f} us, {len(rows)} calls"); save("s47_native_ops.json", dict(ops=rows, layer_us=whole)); ttnn.close_device(dev)
