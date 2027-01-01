"""S9b: faster replacements for the slow ops S9a found, each checked against torch."""
import math, torch, ttnn
from common import open_dev, time_trace, save, tt

dev = open_dev()
G = dev.compute_with_storage_grid_size()
L1 = ttnn.L1_MEMORY_CONFIG
ckf = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                             fp32_dest_acc_en=True, packer_l1_acc=False)
ckl = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                             fp32_dest_acc_en=False, packer_l1_acc=True)
pcc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
res = {}


def per(fn, n=4):
    def chain():
        for o in [fn() for _ in range(n)]:
            if isinstance(o, (list, tuple)):
                for x in o:
                    ttnn.deallocate(x)
            else:
                ttnn.deallocate(o)
    return time_trace(dev, chain, iters=20) / n * 1e6


def sparse_pc(k, n, pcn, bw):
    nc = (n // 32) // pcn
    gx = max(dd for dd in range(1, G.x + 1) if nc % dd == 0)
    sw = max(dd for dd in range(1, 9) if pcn % dd == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, nc // gx), in0_block_w=bw, out_subblock_h=1,
        out_subblock_w=sw, per_core_M=1, per_core_N=pcn, fuse_batch=False, fused_activation=None, mcast_in0=True)


# ---- A. HC mixes: rms(flat) @ fn^T, flat = 4 streams x 5120 --------------------------------------------------
torch.manual_seed(0)
h = torch.randn(4, 5120) * 3
fn = torch.randn(24, 20480) * 0.01
flat = h.reshape(1, -1)
ref = (flat / flat.pow(2).mean().add(1e-20).sqrt()) @ fn.t()
H = tt(torch.cat([h, torch.zeros(28, 5120)]), dev, mem=L1)
for nb in (20, 40, 80):
    kb = 20480 // nb
    W3 = tt(fn.t().reshape(nb, kb, 24).unsqueeze(0), dev, dtype=ttnn.float32, mem=ttnn.DRAM_MEMORY_CONFIG)
    W3b = tt(fn.t().reshape(nb, kb, 24).unsqueeze(0), dev, dtype=ttnn.bfloat16, mem=ttnn.DRAM_MEMORY_CONFIG)
    for wname, W in (("f32", W3), ("bf16", W3b)):
        def mixes(W=W, nb=nb, kb=kb):
            x = ttnn.reshape(ttnn.slice(H, (0, 0), (4, 5120)), (1, nb, 1, kb))
            x = ttnn.typecast(x, ttnn.float32)
            part = ttnn.matmul(x, W, memory_config=L1, compute_kernel_config=ckf)        # [1, nb, 1, 24]
            m = ttnn.sum(part, dim=1, keepdim=True)                                      # [1, 1, 1, 24]
            ss = ttnn.sum(ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True), dim=1, keepdim=True)
            r = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / 20480), 1e-20))
            return ttnn.multiply(m, r)
        try:
            got = ttnn.to_torch(mixes()).float().reshape(-1)[:24]
            us = per(mixes)
            print(f"A hc_mixes K-split nb={nb} {wname}: {us:6.1f} us  pcc {pcc(got, ref):.6f} rel {rel(got, ref):.5f}", flush=True)
            res[f"A_nb{nb}_{wname}"] = dict(us=us, rel=rel(got, ref))
        except Exception as e:
            print(f"A nb={nb} {wname} FAILED {str(e).splitlines()[0][:150]}")

# ---- B. wo_a: 8 groups, o_g [1, 4096] @ W_g [4096, 1024] ---------------------------------------------------------
og = torch.randn(1, 8, 32, 4096) * 0.1; og[:, :, 1:] = 0
wa = torch.randn(1, 8, 4096, 1024) * 0.02
OG = tt(og, dev, mem=L1)
WA = tt(wa, dev, dtype=ttnn.bfloat8_b, mem=ttnn.DRAM_MEMORY_CONFIG)
war = ttnn.to_torch(WA).float()
refb = torch.einsum("gk,gkn->gn", og[0, :, 0], war[0])
idx = ttnn.from_torch(torch.arange(8).view(1, 1, 1, 8).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
sp = ttnn.from_torch(torch.ones(1, 1, 1, 8), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
for pcn, bw in ((1, 8), (2, 8), (2, 16), (4, 8), (4, 16), (8, 8)):
    pc = sparse_pc(4096, 1024, pcn, bw)
    f = lambda pc=pc: ttnn.sparse_matmul(OG, WA, sparsity=sp, indices=idx, program_config=pc, is_input_a_sparse=True,
                                         is_input_b_sparse=True, memory_config=L1, compute_kernel_config=ckl)
    try:
        got = ttnn.to_torch(f()).float().reshape(8, 32, 1024)[:, 0]
        us = per(f)
        print(f"B wo_a sparse_matmul pcn={pcn} bw={bw}: {us:6.1f} us  pcc {pcc(got, refb):.5f}  {8*4096*1024*1.0625/us/1e3:.0f} GB/s", flush=True)
        res[f"B_pcn{pcn}_bw{bw}"] = us
    except Exception as e:
        print(f"B pcn={pcn} bw={bw} FAILED {str(e).splitlines()[0][:150]}")
f = lambda: ttnn.matmul(OG, WA, memory_config=L1, compute_kernel_config=ckl)
print(f"B wo_a batched matmul (current): {per(f):6.1f} us")

# ---- C. rms_norm [32(1 real), 5120] with weight ------------------------------------------------------------------
x = torch.randn(32, 5120); w = torch.rand(5120) + 0.5
X = tt(x, dev, mem=L1); Wn = tt(torch.cat([w[None], torch.zeros(31, 5120)]), dev, mem=L1)
Wrow = tt(w[None].expand(32, 5120).contiguous(), dev, mem=L1)
refc = x[0] / x[0].pow(2).mean().add(1e-20).sqrt() * w
def rms_comp():
    ss = ttnn.mean(ttnn.multiply(X, X), dim=-1, keepdim=True)
    return ttnn.multiply(ttnn.multiply(X, ttnn.rsqrt(ttnn.add(ss, 1e-20))), Wrow)
got = ttnn.to_torch(rms_comp()).float()[0]
print(f"C rms composite: {per(rms_comp):6.1f} us  rel {rel(got, refc):.5f}")
print(f"C rms_norm (current): {per(lambda: ttnn.rms_norm(X, epsilon=1e-20, weight=Wn, memory_config=L1)):6.1f} us")
for nc in (8, 10, 16, 20, 40):
    try:
        cores = ttnn.num_cores_to_corerangeset(nc, G, row_wise=True)
        mem = ttnn.create_sharded_memory_config((32, 5120 // nc), cores, ttnn.ShardStrategy.WIDTH,
                                                use_height_and_width_as_shard_shape=True)
        Xs = ttnn.to_memory_config(X, mem)
        gx = min(nc, G.x); gy = nc // gx
        pc = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                                                          subblock_w=1, block_h=1, block_w=5120 // nc // 32, inplace=False)
        Wsh = tt(w.view(1, 1, 5120 // 32, 32), dev, mem=ttnn.DRAM_MEMORY_CONFIG, layout=ttnn.ROW_MAJOR_LAYOUT)
        f = lambda Xs=Xs, pc=pc, mem=mem, Wsh=Wsh: ttnn.rms_norm(Xs, epsilon=1e-20, weight=Wsh, program_config=pc, memory_config=mem)
        got = ttnn.to_torch(f()).float()[0]
        print(f"C rms_norm width-sharded {nc} cores: {per(f):6.1f} us  rel {rel(got, refc):.5f}", flush=True)
        res[f"C_shard{nc}"] = per(f)
    except Exception as e:
        print(f"C sharded {nc} FAILED {str(e).splitlines()[0][:160]}")
save("s9b_alternatives.json", res)
ttnn.close_device(dev)
