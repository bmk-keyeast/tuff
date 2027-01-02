"""S55: the source-layer part of the compressed attention for several tokens per step (SourceT), layer 2's real weights, as speculative decoding uses it: a step of T tokens of
which the next one keeps some. Rejected tokens are junk; what stays must be what the reference gets one token at a time. Also its time for T = 1 and 4.
    python s55_multi_source.py"""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R
from layer import Cfg, tile
from source_ops import SourceT
torch.set_default_dtype(torch.float32); torch.manual_seed(0); torch.set_num_threads(8)
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_2_3_p200.pt"), weights_only=False)
M = R.import_reference(act_quant_on=False); args = R.make_args(M); ck = Checkpoint(); blk = R.load_block(M, args, ck, 2, experts=False); at = blk.attn
d, P, N, n = rec["decode"][2], 3900, 2048, 12; st = d["state"]; mix = torch.softmax(torch.randn(N, 100) * 2, -1)
keys = (mix @ st["attn.indexer.k_cache"][0, :100]).bfloat16().float() * 2; cache = st["attn.compress_kv_cache"][0].bfloat16().float()
at.indexer.freqs_cis = at.freqs_cis; at.indexer.k_cache[0] = keys; at.compress_kv_cache[0] = cache; M.shared_attn.index_k = at.indexer.k_cache
with torch.inference_mode():
    x0 = blk.attn_norm(blk.hc_pre(d["h_in"], d["pre_in"])); x1 = blk.attn_norm(blk.hc_pre(rec["decode"][3]["h_in"], rec["decode"][3]["pre_in"])); xs = [a * x0 + b * x1 for a, b in torch.rand(n + 4, 2).tolist()]; want = []
    for i in range(n):
        p, x = P + i, xs[i]; lat = at.compressor(x, p); qr = at.q_norm(at.wq_a(x)); ix = at.indexer(x, qr, lat, p, 0)[0, 0]; q = at.indexer.wq_b(qr).unflatten(-1, (32, 128)); M.apply_rotary_emb(q[..., -64:], at.freqs_cis[p].unsqueeze(0))
        sc = ((q[0, 0] @ at.indexer.k_cache[0, :(p + 1) // 2].t()).relu() * at.indexer.weights_proj(x)[0, 0].float()[:, None]).sum(0)
        if lat is not None: M.apply_rotary_emb(lat[..., -64:], at.freqs_cis[p - 1].unsqueeze(0)); at.compress_kv_cache[0, p // 2] = lat[0, 0]
        want.append((ix.long(), sc))
    wk, wc = at.indexer.k_cache[0].clone(), at.compress_kv_cache[0].clone(); qrs = [at.q_norm(at.wq_a(x))[0].float() for x in xs]; xs = [x[0].float() for x in xs]
dev = open_dev(); cfg = Cfg(dev); res = {}; DR = ttnn.DRAM_MEMORY_CONFIG; rel = lambda a, b: ((a - b).norm() / b.norm()).item()
pos = ttnn.from_torch(torch.zeros(1, 8, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
for T, keep in ((1, [1] * n), (4, [3, 4, 1, 2, 2])):
    C = ttnn.from_torch(cache.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR); Kd = tile(keys, dev, mem=DR); src = SourceT(cfg, ck, 2, at.freqs_cis, 2, True, C, Kd, tokens=T)
    i, a, worst, diff = 0, 1, 0.0, 0
    for k in keep:
        X, Q = torch.zeros(32, 5120), torch.zeros(32, 1280)
        for t in range(T):                                                # the tokens that will be kept, then junk
            X[t], Q[t] = (xs[i + t][0], qrs[i + t][0]) if t < k else (xs[n + t % 4][0] * 1.3, qrs[n + t % 4][0])
        w = torch.zeros(1, 8, dtype=torch.int32); w[0, 0], w[0, 1] = P + i, a; ttnn.copy_host_to_device_tensor(ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), pos)
        ttnn.copy(src.next, src.state); got = ttnn.to_torch(src(tile(X / 65536, dev), tile(Q / 65536, dev), pos)).view(T, -1)
        for t in range(k):
            g, (wi, sc) = set(got[t].long().tolist()), want[i + t]; cut = sc[wi].min(); far = [float((cut - sc[j]) / (sc.max() - sc.min())) for j in g - set(wi.tolist())]; diff = max(diff, len(far)); worst = max([worst, *far]); assert len(g) == 512
        i += k; a = k
    rows = torch.arange(P // 2, (P + i) // 2); gk, gc = ttnn.to_torch(Kd).float(), ttnn.to_torch(C).float(); before = torch.arange(P // 2); us = time_trace(dev, lambda: src(tile_x, tile_q, pos), iters=60) * 1e6 if (tile_x := tile(X / 65536, dev)) is not None and (tile_q := tile(Q / 65536, dev)) is not None else 0
    e = res[f"T{T}"] = dict(tokens=i, rows_differ_most=diff, worst_below_cut=worst, key_rel=max(rel(gk[r], wk[r]) for r in rows), kv_rel=max(rel(gc[r], wc[r]) for r in rows), rows_before_untouched=bool(torch.equal(gk[before], keys[before]) and torch.equal(gc[before], cache[before])), us=us)
    print(f"T={T}, kept {keep}: {e}", flush=True)
save("s55_multi_source.json", res); ttnn.close_device(dev)
