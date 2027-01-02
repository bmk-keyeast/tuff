"""S37: the source-layer part of the compressed attention (compressor, index keys, cache append, index query, top 512) with layer 2's real
weights, over two consecutive positions (one leaves a group open, one completes it), against the reference modules."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R
from layer import Cfg, tile
from source_ops import Source
torch.set_default_dtype(torch.float32); torch.manual_seed(0); torch.set_num_threads(8)
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_2_3_p200.pt"), weights_only=False)
M = R.import_reference(act_quant_on=False); args = R.make_args(M); ck = Checkpoint(); blk = R.load_block(M, args, ck, 2, experts=False); at = blk.attn
d, P, N = rec["decode"][2], 3900, 2048; st = d["state"]; mix = torch.softmax(torch.randn(N, 100) * 2, -1)       # 2048 plausible rows out of the 100 real ones
keys = (mix @ st["attn.indexer.k_cache"][0, :100]).bfloat16().float() * 2; cache = st["attn.compress_kv_cache"][0].bfloat16().float()
at.indexer.freqs_cis = at.freqs_cis; at.indexer.k_cache[0] = keys; at.compress_kv_cache[0] = cache; M.shared_attn.index_k = at.indexer.k_cache
xs, want = [], []
with torch.inference_mode():
    x0 = blk.attn_norm(blk.hc_pre(d["h_in"], d["pre_in"])); x1 = blk.attn_norm(blk.hc_pre(rec["decode"][3]["h_in"], rec["decode"][3]["pre_in"]))
    for p, x in ((P, x0), (P + 1, x1), (P + 2, 0.5 * (x0 + x1)), (P + 3, x0)):
        lat = at.compressor(x, p); qr = at.q_norm(at.wq_a(x)); i = at.indexer(x, qr, lat, p, 0)[0, 0]; q = at.indexer.wq_b(qr).unflatten(-1, (32, 128)); M.apply_rotary_emb(q[..., -64:], at.freqs_cis[p:p + 1])
        sc = ((q[0, 0] @ at.indexer.k_cache[0, :(p + 1) // 2].t()).relu() * at.indexer.weights_proj(x)[0, 0].float()[:, None]).sum(0)
        if lat is not None:
            M.apply_rotary_emb(lat[..., -64:], at.freqs_cis[p - 1].unsqueeze(0)); at.compress_kv_cache[0, p // 2] = lat[0, 0]
        xs.append((p, x[0].float(), qr[0].float())); want.append((i, sc, at.indexer.k_cache[0, p // 2].clone(), at.compress_kv_cache[0, p // 2].clone()))
dev = open_dev(); cfg = Cfg(dev); res = {}; L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
C = ttnn.from_torch(cache.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR); Kd = tile(keys, dev, mem=DR)
src = Source(cfg, ck, 2, at.freqs_cis, 2, True, C, Kd); pos = ttnn.from_torch(torch.zeros(1, 8, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
rel = lambda a, b: ((a - b).norm() / b.norm()).item(); pad = lambda v: torch.cat([v, torch.zeros(31, v.shape[1])])
for (p, x, qr), (wi, sc, wk, wc) in zip(xs, want):
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 8), p, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), pos)
    X, Q = tile(pad(x) / 65536, dev), tile(pad(qr) / 65536, dev); got = set(ttnn.to_torch(src(X, Q, pos)).flatten().long().tolist()); w = set(wi.tolist()); r = p // 2
    cut = sc[wi.long()].min(); far = [float((cut - sc[j]) / (sc.max() - sc.min())) for j in got - w]; e = dict(rows_differ=len(w - got), worst_below_cut=max(far, default=0.0), picked=len(got)); k, c = ttnn.to_torch(Kd).float(), ttnn.to_torch(C).float()
    if p % 2: e.update(key_rel=rel(k[r], wk), kv_rel=rel(c[r], wc)); keys[r] = k[r]; cache[r] = c[r]
    others = torch.arange(N) != r; e["other_rows_untouched"] = bool(torch.equal(k[others], keys[others]) and torch.equal(c[others], cache[others]))
    res[f"pos {p}"] = e; print(f"position {p}: {e}", flush=True)
t = time_trace(dev, lambda: src(X, Q, pos), iters=60) * 1e6; only = time_trace(dev, lambda: src.idx(Q0, W0, Kd, pos), iters=60) * 1e6 if (Q0 := src.mm(src.wq(Q), src.R[0])) is not None and (W0 := src.mm(X, src.wp, cfg.gemv(5120, 32, 1, 16))) is not None else 0
src.owns = False; t2 = time_trace(dev, lambda: src(X, Q, pos), iters=60) * 1e6
res.update(kv_and_index_source_us=t, index_source_us=t2, indexer_op_us=only); print(f"KV + index source {t:.1f} us, index source only {t2:.1f} us, of which the indexer op {only:.1f} us (1950 keys)")
if "profile" in sys.argv:
    T = lambda n, f: print(f"  {n:28s} {time_trace(dev, f, iters=60) * 1e6:6.1f} us", flush=True)
    T("rope matrices", lambda: src._op("src_rope.cpp", [2], [pos, src.table, src.R[0]], 256 + 4096, [pos, src.table, *src.R])); T("wq_b", lambda: src.wq(Q)); q = src.wq(Q); T("q @ R", lambda: src.mm(q, src.R[0])); T("weights_proj, ttnn default", lambda: src.mm(X, src.wp))
    T("weights_proj, 5120 split", lambda: src.mm(X, src.wp, cfg.gemv(5120, 32, 1, 16))); T("compressor GEMV", lambda: src.mm(X, src.wc, src.pc, ttnn.float32))
save("s37_source_layer.json", res); ttnn.close_device(dev)
