"""S2b: sweep 1D-mcast matmul configs for batch-1 GEMV, pick the fastest per (k, n, dtype).

in0 (x, 32 x k, L1 interleaved) is multicast to all cores; each core owns per_core_N tiles of n and streams its
slice of W [k, per_core_N*32] from interleaved DRAM in blocks of in0_block_w tiles of k.
"""
import math, sys, json, torch, ttnn
from common import open_dev, time_trace, save, tt

dev = open_dev()
G = dev.compute_with_storage_grid_size()
L1 = ttnn.L1_MEMORY_CONFIG
BYTES = {"bf16": 2.0, "bfp8": 1088 / 1024, "bfp4": 576 / 1024}
FMT = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
CK = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                            fp32_dest_acc_en=False, packer_l1_acc=True)


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def cfg(kt, nt, pcn, bw):
    ncores = math.ceil(nt / pcn)
    gx = min(G.x, ncores)
    gy = math.ceil(ncores / gx)
    sub_w = max(d for d in divisors(pcn) if d <= 8)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=1,
        out_subblock_w=sub_w, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None,
        mcast_in0=True), ncores


def sweep(k, n, fmt, top=3):
    kt, nt = k // 32, n // 32
    x = tt(torch.randn(32, k), dev, mem=L1)
    wt = torch.randn(k, n) * 0.02
    w = tt(wt, dev, dtype=FMT[fmt])
    ref = ttnn.to_torch(x).float() @ wt
    out = []
    for pcn in [d for d in range(1, nt + 1) if math.ceil(nt / d) <= G.x * G.y and d <= 16]:
        for bw in [d for d in divisors(kt) if d <= 32]:
            try:
                pc, nc = cfg(kt, nt, pcn, bw)
                op = lambda: ttnn.matmul(x, w, program_config=pc, memory_config=L1, compute_kernel_config=CK)
                y = ttnn.to_torch(op()).float()[:, :n]
                pcc = torch.corrcoef(torch.stack([y.flatten(), ref.flatten()]))[0, 1].item()
                if pcc < 0.98:
                    continue
                def chain():
                    for o in [op() for _ in range(8)]:
                        ttnn.deallocate(o)
                us = time_trace(dev, chain, iters=20) / 8 * 1e6
                out.append((us, pcn, bw, nc, pcc))
            except Exception as e:
                pass
    out.sort()
    ttnn.deallocate(x); ttnn.deallocate(w)
    mb = k * n * BYTES[fmt] / 1e6
    for us, pcn, bw, nc, pcc in out[:top]:
        print(f"{k}x{n} {fmt}: {us:6.1f} us {mb/us*1e-3*1e3:6.1f} GB/s  per_core_N={pcn} in0_block_w={bw} cores={nc} pcc={pcc:.4f}",
              flush=True)
    return [dict(us=u, per_core_N=p, in0_block_w=b, cores=c, GBps=mb / u * 1e3 / 1e3 * 1e3 / 1e3) for u, p, b, c, _ in out[:top]]


shapes = {"expert_w13": (5120, 2304), "expert_w2": (2304, 5120), "wq_a": (5120, 1280), "wkv": (5120, 512),
          "wq_b": (1280, 32768), "wo_b": (8192, 5120), "gate": (5120, 384), "idx_wq_b": (1280, 4096)}
only = sys.argv[1:] or list(shapes)
fmts = ["bfp4", "bfp8"]
res = {}
for name in only:
    for f in fmts:
        res[f"{name}/{f}"] = sweep(*shapes[name], f)
save(f"s2b_gemv_sweep_{'_'.join(only)}.json", res)
ttnn.close_device(dev)
