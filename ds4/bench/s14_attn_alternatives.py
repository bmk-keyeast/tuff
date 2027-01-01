"""S14: fused replacements for the window-attention core, the KV ring write, rope and the HC small matmuls.
Each candidate is checked against torch and timed on the card by trace replay, next to the engine's current ops.

A  core   current: q@K^T, *scale, concat sink column, softmax, concat zero V rows, P@V          (6 ops)
          fused:   ttnn.transformer.scaled_dot_product_attention_decode (MQA, attention_sink, V = K)
C  write  current: slice / concat ring update (eager position)         fused: paged_update_cache (device index)
R  rope   current: x*C + (x@J)*S (4 ops)                              fused: rotary_embedding_llama (decode mode)
M  small  [32,32] @ [32,5120] matmul: auto config vs 1D-mcast configs
"""
import math, torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
G = dev.compute_with_storage_grid_size()
L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
NH, HD, W = 64, 512, 128
hifi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=False)
pcc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
tt = lambda t, dt=ttnn.bfloat16, mem=L1: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
res = {}
torch.manual_seed(0)

# ---- A: attention core ---------------------------------------------------------------------------------------------
q = torch.randn(NH, HD)
kc = torch.randn(W, HD)
sink = torch.randn(NH) * 0.5
sc = HD ** -0.5
lg = torch.cat([(q @ kc.t()) * sc, sink[:, None]], 1)
ref_o = torch.softmax(lg, -1)[:, :W] @ kc
Q, KC = tt(q), tt(kc)
sinkm = torch.full((NH, 32), -1e30); sinkm[:, 0] = sink
SINK, ZV = tt(sinkm), tt(torch.zeros(32, HD))


def core0():
    l = ttnn.matmul(Q, KC, transpose_b=True, memory_config=L1, compute_kernel_config=hifi)
    l = ttnn.multiply(l, sc)
    l = ttnn.concat([l, SINK], dim=1)
    p = ttnn.softmax(l, dim=-1, memory_config=L1)
    v = ttnn.concat([KC, ZV], dim=0)
    return ttnn.matmul(p, v, memory_config=L1, compute_kernel_config=hifi)


o = ttnn.to_torch(core0()).float()
us = time_trace(dev, core0, iters=30) * 1e6
print(f"A current core (6 ops):          {us:6.1f} us  pcc {pcc(o, ref_o):.5f} rel {rel(o, ref_o):.4f}", flush=True)
res["A_current"] = us

K160 = tt(torch.cat([kc, torch.zeros(32, HD)]))
mask = torch.zeros(NH, W + 32); mask[:, W] = sink; mask[:, W + 1:] = -1e30
MASK = tt(mask)
def core2():
    l = ttnn.matmul(Q, K160, transpose_b=True, memory_config=L1, compute_kernel_config=hifi)
    p = ttnn.scale_mask_softmax(l, sc, MASK, memory_config=L1, compute_kernel_config=hifi)
    return ttnn.matmul(p, K160, memory_config=L1, compute_kernel_config=hifi)
try:
    o = ttnn.to_torch(core2()).float()
    us = time_trace(dev, core2, iters=30) * 1e6
    print(f"A 3-op core (K160 + scale_mask_softmax): {us:6.1f} us  pcc {pcc(o, ref_o):.5f} rel {rel(o, ref_o):.4f}", flush=True)
    res["A_3op"] = us
except Exception as e:
    print("A 3-op FAILED", str(e).splitlines()[0][:200])
Q4 = tt(q.view(1, 1, NH, HD), mem=DR)                                # [1, b, nh, dh]
K4 = tt(kc.view(1, 1, W, HD), mem=DR)                                # [b, nkv, s, dh]
POS = ttnn.from_torch(torch.tensor([W - 1], dtype=torch.int32), dtype=ttnn.int32, device=dev)
for sink_shape in ((NH, 1), (1, NH), (NH, 32), (1, 1, NH, 1)):
    if len(sink_shape) == 2 and sink_shape[1] == 32:
        st = sinkm.clone(); st[:, 1:] = 0; st = st.view(NH, 32)
    else:
        st = sink.view(*sink_shape)
    SNK = ttnn.from_torch(st.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    for gx, gy in ((8, 1), (8, 4), (G.x, G.y)):
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), q_chunk_size=32, k_chunk_size=32,
                                    exp_approx_mode=False)
        f = lambda SNK=SNK, pc=pc: ttnn.transformer.scaled_dot_product_attention_decode(
            Q4, K4, K4, is_causal=True, cur_pos_tensor=POS, attention_sink=SNK, scale=sc, program_config=pc,
            compute_kernel_config=hifi, memory_config=L1)
        try:
            o = ttnn.to_torch(f()).float().reshape(-1, HD)[:NH]
            us = time_trace(dev, f, iters=30) * 1e6
            print(f"A sdpa_decode sink{sink_shape} grid {gx}x{gy}: {us:6.1f} us  pcc {pcc(o, ref_o):.5f} "
                  f"rel {rel(o, ref_o):.4f}", flush=True)
            res[f"A_sdpa_{sink_shape}_{gx}x{gy}"] = dict(us=us, rel=rel(o, ref_o))
        except Exception as e:
            print(f"A sdpa_decode sink{sink_shape} grid {gx}x{gy} FAILED {str(e).splitlines()[0][:160]}")
            break

# ---- C: KV ring write ------------------------------------------------------------------------------------------------
kv = torch.randn(32, HD)
KV = tt(kv)
slot = 57
def write0():
    kv1 = ttnn.slice(KV, (0, 0), (1, HD))
    return ttnn.concat([ttnn.slice(KC, (0, 0), (slot, HD)), kv1, ttnn.slice(KC, (slot + 1, 0), (W, HD))], dim=0)
print(f"C current ring write (4 ops):    {time_trace(dev, write0, iters=30) * 1e6:6.1f} us", flush=True)
CACHE = tt(kc.view(1, 1, W, HD), mem=DR)
IDX = ttnn.from_torch(torch.tensor([slot + W * 3], dtype=torch.int32), dtype=ttnn.int32, device=dev)
core1 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
shm = ttnn.create_sharded_memory_config((32, HD), core1, ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True)
KVS = ttnn.to_memory_config(tt(kv.view(1, 1, 32, HD)), shm)        # [1, B=1, 1(32), dh] height-sharded on 1 core
IDX1 = ttnn.from_torch(torch.tensor([slot], dtype=torch.int32), dtype=ttnn.int32, device=dev)
PT = ttnn.from_torch(torch.zeros(1, 1, dtype=torch.int32), dtype=ttnn.int32, device=dev)
for name, kw in (("idx tensor", dict(update_idxs_tensor=IDX1)),
                 ("idx tensor + modulo + page table", dict(update_idxs_tensor=IDX, cache_position_modulo=W, page_table=PT))):
    try:
        f = lambda kw=kw: ttnn.experimental.paged_update_cache(CACHE, KVS, **kw)
        f()
        got = ttnn.to_torch(CACHE).float()[0, 0]
        want = kc.clone(); want[slot] = kv[0]
        print(f"C paged_update_cache ({name}) correct: {torch.allclose(got, want.bfloat16().float())}  "
              f"{time_trace(dev, f, iters=30) * 1e6:6.1f} us", flush=True)
    except Exception as e:
        print(f"C paged_update_cache ({name}) FAILED", str(e).splitlines()[0][:200])
print(f"C to_memory_config to the 1-core shard: {time_trace(dev, lambda: ttnn.to_memory_config(KV, shm), iters=30) * 1e6:.1f} us")
# L1 interleaved cache variant (the attention reads it from L1)
CACHEL = tt(kc.view(1, 1, W, HD))
try:
    f = lambda: ttnn.experimental.paged_update_cache(CACHEL, KVS, update_idxs_tensor=IDX1)
    f(); print(f"C paged_update_cache L1 cache: {time_trace(dev, f, iters=30) * 1e6:6.1f} us")
except Exception as e:
    print("C L1 cache FAILED", str(e).splitlines()[0][:200])

import sys; save('s14_attn_alternatives.json', res); ttnn.close_device(dev); sys.exit()
# ---- R: rope on [64, 512] (rotary part = last 64 dims, adjacent pairs) ------------------------------------------------
pos = 200
fr = 1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64)) * pos
cos = torch.ones(HD); sin = torch.zeros(HD)
cos[HD - 64:] = torch.cos(fr).repeat_interleave(2); sin[HD - 64:] = torch.sin(fr).repeat_interleave(2)
x = torch.randn(NH, HD)
xr = x.clone(); a, b = x[:, HD - 64::2], x[:, HD - 63::2]
xr[:, HD - 64::2] = a * torch.cos(fr) - b * torch.sin(fr); xr[:, HD - 63::2] = a * torch.sin(fr) + b * torch.cos(fr)
J = torch.zeros(HD, HD)
for i in range(HD - 64, HD, 2):
    J[i + 1, i] = -1.0; J[i, i + 1] = 1.0
X, CC, SS, JJ = tt(x), tt(cos.expand(NH, HD).contiguous()), tt(sin.expand(NH, HD).contiguous()), tt(J)
r0 = lambda: ttnn.add(ttnn.multiply(X, CC), ttnn.multiply(ttnn.matmul(X, JJ, compute_kernel_config=hifi), SS))
o = ttnn.to_torch(r0()).float()
print(f"R current rope (4 ops):          {time_trace(dev, r0, iters=30) * 1e6:6.1f} us  rel {rel(o, xr):.4f}", flush=True)
tm = torch.zeros(32, 32)
for i in range(0, 32, 2):
    tm[i, i + 1] = 1.0; tm[i + 1, i] = -1.0
try:
    X4 = tt(x.view(1, 1, NH, HD))
    C4 = tt(cos.view(1, 1, 1, HD).expand(1, 1, 32, HD).contiguous()); S4 = tt(sin.view(1, 1, 1, HD).expand(1, 1, 32, HD).contiguous())
    TM = tt(tm.view(1, 1, 32, 32))
    for mode in (True, False):
        try:
            f = lambda mode=mode: ttnn.experimental.rotary_embedding_llama(X4, C4 if mode else tt(cos.expand(NH, HD).reshape(1, 1, NH, HD).contiguous()),
                                                                           S4 if mode else tt(sin.expand(NH, HD).reshape(1, 1, NH, HD).contiguous()), TM,
                                                                           is_decode_mode=mode)
            o = ttnn.to_torch(f()).float().reshape(-1, HD)[:NH]
            print(f"R rotary_embedding_llama decode={mode}: {time_trace(dev, f, iters=30) * 1e6:6.1f} us  rel {rel(o, xr):.4f}",
                  flush=True)
        except Exception as e:
            print(f"R rotary_embedding_llama decode={mode} FAILED", str(e).splitlines()[0][:200])
except Exception as e:
    print("R setup FAILED", str(e).splitlines()[0][:200])

# ---- M: [32,32] @ [32,5120] ------------------------------------------------------------------------------------------
P, H = tt(torch.randn(32, 32)), tt(torch.randn(32, 5120))
print(f"M auto config:                   {time_trace(dev, lambda: ttnn.matmul(P, H, memory_config=L1, compute_kernel_config=hifi), iters=30) * 1e6:6.1f} us")
for pcn in (2, 4, 5, 8, 16):
    nc = 160 // pcn; gx = min(G.x, nc); gy = -(-nc // gx)
    sw = max(d for d in range(1, 9) if pcn % d == 0)
    for fp32 in (True, False):
        ck = hifi if fp32 else ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                                       math_approx_mode=False, fp32_dest_acc_en=False)
        cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                                                                in0_block_w=1, out_subblock_h=1, out_subblock_w=min(sw, 4 if fp32 else 8),
                                                                per_core_M=1, per_core_N=pcn, fuse_batch=True,
                                                                fused_activation=None, mcast_in0=True)
        f = lambda: ttnn.matmul(P, H, program_config=cfg, memory_config=L1, compute_kernel_config=ck)
        try:
            print(f"M 1D pcn={pcn:2d} cores={nc:3d} fp32acc={fp32}: {time_trace(dev, f, iters=30) * 1e6:6.1f} us", flush=True)
        except Exception as e:
            print(f"M pcn={pcn} FAILED", str(e).splitlines()[0][:120])
save("s14_attn_alternatives.json", res)
ttnn.close_device(dev)
