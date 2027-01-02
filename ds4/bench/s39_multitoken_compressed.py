"""S39: a compressed-attention layer (3) over T tokens in one step, timing only: 512 compressed rows per token, and as many distinct experts as T
consecutive tokens really need (S33's mean over the routes of the real model). Layer 0's packed experts stand in."""
import json, os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, RESULTS
from weights import Checkpoint
import ref as R, layer as LY
from layer import Cfg, Layer, tile
from native_ops import Prefetch
rec = torch.load(os.path.join(RESULTS, "ref_L0_2_3_p200.pt"), weights_only=False); P = rec["prefill"]; d, src = rec["decode"][3], rec["decode"][2]["state"]
torch.set_default_dtype(torch.float32); M = R.import_reference(act_quant_on=False); args = R.make_args(M); ck = Checkpoint(); L1 = ttnn.L1_MEMORY_CONFIG; blk = R.load_block(M, args, ck, 3, experts=False)
need = json.load(open(os.path.join(RESULTS, "s33_expert_cache.json"))); dev = open_dev(); cfg = Cfg(dev); pf = Prefetch(dev); res = {}; base = None
rm = lambda t, dt, mem: ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)
cache = rm(src["attn.compress_kv_cache"][0].bfloat16(), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
for T in (1, 2, 3, 4, 5):                                             # 6 tokens would need 120 cores for the attention op (110 exist)
    lay = Layer(cfg, ck, 3, blk, expert_fmt="fp4", dense_fmt="fp8", tokens=T, load_experts=False, prefetch=pf)
    if base is None:
        base = Layer.__new__(Layer); base._get, base.k = None, LY.K; base.dev, base.expert_fmt, base.n_experts, base.L, base._ck, base.T = dev, "fp4", LY.E, 0, ck, 1; base.upload_experts()
    lay.share_experts(base); lay.far = dict(cache=cache, idx=rm(torch.stack([torch.arange(512) * 3 + t for t in range(T)]).to(torch.uint32), ttnn.uint32, L1)); lay.load_state(d["state"], P)
    H, PRE = torch.zeros(32, 5120), torch.zeros(32, 32)
    for t in range(T): H[4 * t:4 * t + 4] = d["h_in"][0, 0].float(); PRE[t, 4 * t:4 * t + 4] = d["pre_in"][0, 0].float()
    H, PRE = tile(H, dev), tile(PRE, dev); used = 6 if T == 1 else round(need[f"T{T}"]["consecutive"]); route = lay.gate_op
    fixed = ttnn.from_torch(torch.tensor(list(range(used)) + [0xFFFF] * (6 * T - used) + [0]).view(1, 1, 1, -1).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
    lay.gate_op = lambda x: (fixed, route(x)[1])
    lay.forward(H, PRE); t = time_trace(dev, lambda: lay.forward(H, PRE), iters=30) * 1e6; res[f"T{T}"] = dict(us=t, experts=used)
    print(f"T={T}: {t:7.1f} us ({t / T:6.1f}/token), {used} distinct experts", flush=True)
    for w in (lay.wqkv, lay.wq_b, lay.wo_a, lay.wo_b): ttnn.deallocate(w.w)
    [ttnn.deallocate(t) for t in (lay.hc["attn"].fn, lay.hc["ffn"].fn, lay.attn.table, lay.far["idx"])]
save("s39_multitoken_compressed.json", res); ttnn.close_device(dev)
