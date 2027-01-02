"""S32: a compressed-attention layer (3: reads layer 2's compressed KV). Its attention with real weights against the reference module on
the CPU, then the time of the whole layer. The experts are layer 0's (same formats and sizes, already packed): timing only."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
import ref as R
from layer import Cfg, Layer, tile
from native_ops import Prefetch
import layer as LY
rec = torch.load(os.path.join(os.path.dirname(__file__), "..", "results", "ref_L0_2_3_p200.pt"), weights_only=False); P = rec["prefill"]
torch.set_default_dtype(torch.float32); M = R.import_reference(act_quant_on=False); args = R.make_args(M); ck = Checkpoint(); L1 = ttnn.L1_MEMORY_CONFIG
b3 = R.load_block(M, args, ck, 3, experts=False); d, src = rec["decode"][3], rec["decode"][2]["state"]
ccache = src["attn.compress_kv_cache"]; n = (P + 1) // 2
b3.attn.window_kv_cache[:1] = d["state"]["attn.window_kv_cache"]; M.shared_attn.compress_kv = ccache; M.shared_attn.topk_idxs = torch.arange(n).view(1, 1, -1).int() + 128
with torch.inference_mode():
    x = b3.attn_norm(b3.hc_pre(d["h_in"], d["pre_in"])); want = b3.attn(x, P)[0, 0].float()
dev = open_dev(); cfg = Cfg(dev); pf = Prefetch(dev); res = {}
rm = lambda t, dt, mem: ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)
lay = Layer(cfg, ck, 3, b3, expert_fmt="fp4", dense_fmt="fp8", load_experts=False, prefetch=pf)
idx = torch.full((1, 512), 0xFFFFFFFF, dtype=torch.int64); idx[0, :n] = torch.arange(n)
lay.far = dict(cache=rm(ccache[0].bfloat16(), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG), idx=rm(idx.to(torch.uint32), ttnn.uint32, L1))
lay.load_state(d["state"], P)
X = torch.zeros(32, 5120); X[0] = x[0, 0].float() * lay.sh; X = tile(X, dev)
lay.hc["attn"](tile(torch.zeros(32, 5120), dev), lay.carry("attn"))           # the second half of wq_b's prefetch
got = ttnn.to_torch(lay.attention(X)).float()[0]
rel = ((got - want).norm() / want.norm()).item(); pc = torch.corrcoef(torch.stack([got, want]))[0, 1].item()
print(f"layer 3 attention, position {P}, {n} compressed rows: rel err {rel:.4f}, PCC {pc:.6f}", flush=True)
ta = time_trace(dev, lambda: lay.attention(X), iters=50) * 1e6
# whole layer
base = Layer.__new__(Layer); base._get, base.k = None, LY.K; base.dev, base.expert_fmt, base.n_experts, base.L, base._ck, base.T = dev, "fp4", LY.E, 0, ck, 1; base.upload_experts()
lay.share_experts(base); H, PRE = torch.zeros(32, 5120), torch.zeros(32, 32); H[:4] = d["h_in"][0, 0].float(); PRE[0, :4] = d["pre_in"][0, 0].float(); H, PRE = tile(H, dev), tile(PRE, dev)
full = torch.arange(512).view(1, -1) * 3; lay.far["idx"] = rm(full.to(torch.uint32), ttnn.uint32, L1)          # 512 real reads
tl = time_trace(dev, lambda: lay.forward(H, PRE), iters=50) * 1e6
print(f"attention {ta:.1f} us, whole layer with 512 compressed rows {tl:.1f} us"); res = dict(rel=rel, pcc=pc, attention_us=ta, layer_us=tl, rows=n)
save("s32_compressed_layer.json", res); ttnn.close_device(dev)
