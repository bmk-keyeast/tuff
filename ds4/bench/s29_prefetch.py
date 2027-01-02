"""S29: SRAM as a prefetch buffer. Ops that leave DRAM idle (HC coefficients, window attention) carry a second kernel on their idle
cores that copies the next dense matrix's first pages into those cores' L1. Parts alone, pairs, then the whole layer."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile
from native_ops import Prefetch
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_p120_s12_noaq.pt"), weights_only=False)
L, P = rec["layers"][0], rec["prefill"]; torch.set_default_dtype(torch.float32)
M = R.import_reference(); args = R.make_args(M); ck = Checkpoint(); blk = R.load_block(M, args, ck, L, experts=False)
dev = open_dev(); cfg = Cfg(dev); res = {}
lay = Layer(cfg, ck, L, blk, expert_fmt="fp4", dense_fmt="fp8"); d = rec["decode"][L]; lay.load_state(d["state"], P)
H, PRE = torch.zeros(32, 5120), torch.zeros(32, 32); H[:4] = d["h_in"][0, 0].float(); PRE[0, :4] = d["pre_in"][0, 0].float()
want = d["h_out"][0, 0].float(); H, PRE = tile(H, dev), tile(PRE, dev)
pcc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()
if True:                                # the host ops' own small tensors out of DRAM: nothing of theirs queues behind the prefetch
    for o, a in ((lay.hc["attn"], "fn"), (lay.hc["ffn"], "fn"), (lay.attn, "table")):
        t = getattr(o, a); print(f"to L1: {a} {t.shape}", flush=True); setattr(o, a, ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG))
real = ttnn.generic_op; pending = []
def generic_op(io, pd):                                       # the next fused op also carries the pending prefetch
    if pending:
        pd.kernels = list(pd.kernels) + [pending.pop()]
    return real(io, pd)
ttnn.generic_op = generic_op
pf = Prefetch(dev, 128)
us = lambda f: time_trace(dev, f, iters=60) * 1e6
x13 = tile(torch.randn(32, 1280), dev); xo = tile(torch.randn(32, 8192), dev)
q, kv = tile(torch.randn(64, 512), dev), tile(torch.randn(32, 512), dev)
hosts = {"HC coefficients": (lambda: lay.hc["attn"](H), 33, lay.wq_b, lambda: lay.wq_b(x13), "wq_b"),
         "window attention": (lambda: lay.attn(q, kv, lay.ring, lay.pos_t), 4, lay.wo_b, lambda: lay.wo_b(xo), "wo_b")}
def carried(host, tgt, busy, lo, hi):
    def f(*a):
        pending.append(pf.kernel(tgt, busy, lo, hi)); return host(*a)
    return f
for hn, (host, busy, tgt, gemv, tn) in hosts.items():
    tgt.op.pre = None; a, b, ab = us(host), us(gemv), us(lambda: (host(), gemv())); good = ttnn.to_torch(gemv()).float()
    print(f"{hn} {a:.1f} us, {tn} {b:.1f} us, one after the other {ab:.1f} us", flush=True); rows = []
    for n in (1, 16, 24, 32, 40, 64):
        mb = pf.plan(tgt, busy, n); c = carried(host, tgt, busy, 0, n); c(); same = torch.equal(ttnn.to_torch(gemv()).float(), good)
        r = dict(pages=n, MB=mb, host=us(c), gemv=us(gemv), both=us(lambda: (c(), gemv())), identical=same); rows.append(r)
        print(f"   {n:3d} pages per idle core, {mb:5.1f} MB: host {r['host']:5.1f}  {tn} {r['gemv']:5.1f}  both {r['both']:6.1f} us  (saves {ab - r['both']:5.1f})  output identical: {same}", flush=True)
    res[hn] = dict(host=a, gemv=b, both=ab, rows=rows); tgt.op.pre = None
# the whole layer. wq_b can also be started one sublayer earlier, in the FFN's HC op (of the layer before: here the same one, replayed)
base = us(lambda: lay.forward(H, PRE)); h0 = ttnn.to_torch(lay.forward(H, PRE)[0]).float()[:4]; hc, hf, at = lay.hc["attn"], lay.hc["ffn"], lay.attn
res["layer"] = dict(before=base); print(f"LAYER without prefetch {base:.1f} us, PCC {pcc(h0, want):.5f}")
for na, nf, no in ((24, 0, 0), (0, 0, 32), (24, 0, 32), (32, 0, 32), (24, 24, 32), (32, 32, 32), (24, 24, 40)):
    lay.wq_b.op.pre = lay.wo_b.op.pre = None; lay.hc["attn"], lay.hc["ffn"], lay.attn = hc, hf, at
    if na + nf: pf.plan(lay.wq_b, 33, na + nf)
    if nf: lay.hc["ffn"] = carried(hf, lay.wq_b, 33, 0, nf)
    if na: lay.hc["attn"] = carried(hc, lay.wq_b, 33, nf, nf + na)
    if no: pf.plan(lay.wo_b, 4, no); lay.attn = carried(at, lay.wo_b, 4, 0, no)
    lay.forward(H, PRE)                                         # fills what the "layer before" would have
    h1 = ttnn.to_torch(lay.forward(H, PRE)[0]).float()[:4]; t = us(lambda: lay.forward(H, PRE))
    res["layer"][f"wq_b {nf}+{na}, wo_b {no}"] = dict(us=t, identical=torch.equal(h0, h1), pcc=pcc(h1, want))
    print(f"LAYER wq_b: {nf:2d} pages in the FFN's HC op + {na:2d} in the attention's, wo_b: {no:2d}   {t:.1f} us (saves {base - t:5.1f})  identical output: {torch.equal(h0, h1)}", flush=True)
save("s29_prefetch.json", res); ttnn.close_device(dev)
