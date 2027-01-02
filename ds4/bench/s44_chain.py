"""S44: layers 2 (KV and index source) and 3 (reads both) as a chain on the card, each with its own experts, in one trace, over four consecutive
positions, against the reference blocks without activation quantization. Only the experts the routes can reach are uploaded as real ones; if the card
picks another one, the run says so. Inputs of the later positions are mixtures of real hidden states."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R, layer as LY
from layer import Cfg, Layer, tile
from native_ops import Prefetch, pack_fp4, pack_fp8, fp8_common_scale, upload_pages
from source_ops import Source
torch.set_default_dtype(torch.float32); torch.set_num_threads(16); rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_2_3_p200.pt"), weights_only=False)
P = rec["prefill"]; M = R.import_reference(act_quant_on=False); args = R.make_args(M); ck = Checkpoint(); D = rec["decode"]; STEPS = 4; Ls = (2, 3); blk, reach, chosen = {}, {2: set(), 3: set()}, {}
def moe(L):                                                       # the reference MoE with experts read on demand
    g = lambda n: ck.get(f"layers.{L}.ffn.{n}"); W, bias = g("gate.weight"), g("gate.bias"); mem = {}
    def ex(e, x):
        if e not in mem: mem[e] = [g((f"experts.{e}." if e < 384 else "shared_experts.") + w + ".weight") for w in ("w1", "w2", "w3")]
        w1, w2, w3 = mem[e]; return w2 @ (torch.nn.functional.silu((w1 @ x).clamp(max=10.0)) * (w3 @ x).clamp(-10.0, 10.0))
    def f(x, *_a, **_k):
        v = x.reshape(-1); s = torch.nn.functional.softplus(W @ v).sqrt(); top = (s + bias).topk(12).indices; i = top[:6]; reach[L].update(top.tolist()); chosen[L] = set(i.tolist()); w = s[i] / s[i].sum() * 1.5
        return (sum(w[k] * ex(int(e), v) for k, e in enumerate(i)) + ex(384, v)).view_as(x)
    return f
for L in Ls:
    b = blk[L] = R.load_block(M, args, ck, L, experts=False); b.ffn.forward = moe(L)
    for n, v in D[L]["state"].items():
        t = b
        for a in n.split("."): t = getattr(t, a)
        t[:1] = v
h2, h3 = D[2]["h_in"][0, 0].float(), D[3]["h_in"][0, 0].float(); ins = [h2, 0.5 * (h2 + h3), h3, 0.8 * h2 + 0.3 * h3]; pre0 = D[2]["pre_in"][0, 0].float(); want = []
with torch.inference_mode():
    for s in range(STEPS):
        h, pre = ins[s][None, None], pre0[None, None]; row = []
        for L in Ls: h, pre = blk[L](h, P + s, pre, None); row.append((h[0, 0].float().clone(), set(chosen[L])))
        want.append(row)
print("experts within reach of the routes:", {L: len(v) for L, v in reach.items()}, flush=True)
dev = open_dev(); cfg = Cfg(dev); pf = Prefetch(dev); lay = {}
def experts(l, L):                                                # 384 slots, real pages only where a route can go
    for nm, ws in (("W13", ("w1", "w3")), ("W2", ("w2",))):
        pages = None
        for e in sorted(reach[L]):
            c, s = (torch.cat(t) for t in zip(*(ck.fp4_parts(f"layers.{L}.ffn.experts.{e}.{w}.weight") for w in ws))); p = pack_fp4(c, s, unit0=e * (c.shape[0] // 32))
            if pages is None: pages = torch.zeros(384 * len(p), p.shape[1], dtype=p.dtype)
            pages[e * len(p):(e + 1) * len(p)] = p
        setattr(l, nm, upload_pages(dev, pages))
    sh = f"layers.{L}.ffn.shared_experts."; (a, ca, _), (b, cb, _) = fp8_common_scale(ck, [sh + "w1.weight", sh + "w3.weight"]), fp8_common_scale(ck, sh + "w2.weight")
    l.sh13, l.sh2, l.scales = upload_pages(dev, pack_fp8(a)), upload_pages(dev, pack_fp8(b)), (ca, cb); l.make_moe_ops()
st = D[2]["state"]; C = ttnn.from_torch(st["attn.compress_kv_cache"][0].bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG); K = tile(st["attn.indexer.k_cache"][0], dev, mem=ttnn.DRAM_MEMORY_CONFIG)
for L in Ls:
    l = lay[L] = Layer(cfg, ck, L, blk[L], expert_fmt="fp4", dense_fmt="fp8", load_experts=False, prefetch=pf); experts(l, L)
far = dict(cache=C); lay[2].far = lay[3].far = far; lay[2].next, lay[3].next = lay[3], lay[2]
src = lay[2].source = Source(cfg, ck, 2, blk[2].attn.freqs_cis, 2, True, C, K)
for L in (3, 2): lay[L].load_state(D[L]["state"], P)
H = tile(torch.zeros(32, 5120), dev); PRE = torch.zeros(32, 32); PRE[0, :4] = pre0; PRE = tile(PRE, dev); picks = {}
def chain():
    h, pre = H, PRE; outs = []
    for L in Ls: h, pre = lay[L].forward(h, pre); outs.append(h); picks[L] = lay[L]._last_idx
    return outs
def put(s):
    x = torch.zeros(32, 5120); x[:4] = ins[s]; ttnn.copy_host_to_device_tensor(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), H)
    for l in lay.values(): l.set_pos(P + s)
def reset():                                                      # state before position P
    for L in Ls:
        t = lay[L].attn.new_ring(D[L]["state"]["attn.window_kv_cache"][0].float(), P); ttnn.copy(t, lay[L].ring)
    ttnn.copy(tile(torch.zeros(32, 1024), dev, ttnn.float32), src.state)
rel = lambda a, b: ((a - b).norm() / b.norm()).item(); res = {}
chain(); put(0); reset(); tid = ttnn.begin_trace_capture(dev, cq_id=0); outs = chain(); ttnn.end_trace_capture(dev, tid, cq_id=0); reset(); lay[2].prime()
for s in range(STEPS):
    put(s); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    for L, o, (w, ch) in zip(Ls, outs, want[s]):
        g = ttnn.to_torch(o).float()[:4]; ids = set(ttnn.to_torch(picks[L]).flatten()[:6].long().tolist()); e = dict(rel=rel(g, w), pcc=torch.corrcoef(torch.stack([g.flatten(), w.flatten()]))[0, 1].item(), experts_same=ids == ch, outside_reach=len(ids - reach[L]))
        res[f"pos {P + s} layer {L}"] = e; print(f"position {P + s}, layer {L}: rel err {e['rel']:.4f}, PCC {e['pcc']:.6f}, experts same: {e['experts_same']}" + (f" (card {sorted(ids)}, reference {sorted(ch)})" if ids != ch else ""), flush=True)
rw = ttnn.to_torch(C).float()[(P + 1) // 2]; res["cache_row_rel"] = rel(rw, blk[2].attn.compress_kv_cache[0, (P + 1) // 2].float()); print(f"row {(P + 1) // 2} that the card appended to the compressed cache: rel err {res['cache_row_rel']:.4f}")
import time; n = 50; t = time.perf_counter(); [ttnn.execute_trace(dev, tid, cq_id=0, blocking=False) for _ in range(n)]; ttnn.synchronize_device(dev); res["chain_us"] = (time.perf_counter() - t) / n * 1e6; print(f"both layers in one trace: {res['chain_us']:.1f} us")
save("s44_chain.json", res); ttnn.close_device(dev)
