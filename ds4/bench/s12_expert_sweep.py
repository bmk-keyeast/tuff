"""S12: sweep of sparse_matmul program configs for the routed experts (6 active), W13 [5120 -> 4608] and W2
[2304 -> 5120], bfp8 (and bfp4 with argv[1]). 16 experts in the weight tensor: only the routed ones are read."""
import sys, torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
G = dev.compute_with_storage_grid_size()
fmt_name = sys.argv[1] if len(sys.argv) > 1 else "bfp8"
fmt = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[fmt_name]
bpe = {"bfp8": 1.0625, "bfp4": 0.5625}[fmt_name]
D, I, K, NE = 5120, 2304, 6, 16
L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                            fp32_dest_acc_en=False, packer_l1_acc=True)
torch.manual_seed(0)
W13 = ttnn.from_torch(torch.randn(1, NE, D, 2 * I) * 0.02, dtype=fmt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
W2 = ttnn.from_torch(torch.randn(1, NE, I, D) * 0.02, dtype=fmt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
X = ttnn.from_torch(torch.randn(1, 1, 32, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
A = ttnn.from_torch(torch.randn(1, K, 32, I), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
idx = ttnn.from_torch(torch.tensor([[[[1, 3, 5, 8, 11, 14]]]]).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                      device=dev)
sp = ttnn.from_torch(torch.zeros(1, 1, 1, NE), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)


def pc(n, pcn, bw, gx=None):
    nc = (n // 32) // pcn
    if gx is None:
        gx = max(d for d in range(1, G.x + 1) if nc % d == 0)
    sw = max(d for d in range(1, 9) if pcn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, nc // gx), in0_block_w=bw, out_subblock_h=1, out_subblock_w=sw,
        per_core_M=1, per_core_N=pcn, fuse_batch=False, fused_activation=None, mcast_in0=True)


res = {}
for name, a, w, k, n, asp in (("W13", X, W13, D, 2 * I, False), ("W2", A, W2, I, D, True)):
    kt, nt = k // 32, n // 32
    best = None
    for pcn in [p for p in range(1, 33) if nt % p == 0 and nt // p <= G.x * G.y]:
        for bw in [b for b in (2, 4, 6, 8, 10, 12, 16, 20, 24, 32) if kt % b == 0]:
            cfg = pc(n, pcn, bw)
            f = lambda: ttnn.sparse_matmul(a, w, sparsity=sp, indices=idx, program_config=cfg, is_input_a_sparse=asp,
                                           is_input_b_sparse=True, memory_config=L1, compute_kernel_config=ck)
            try:
                us = time_trace(dev, f, iters=15) * 1e6
            except Exception as e:
                continue
            gbs = K * k * n * bpe / us / 1e3
            res[f"{name}_pcn{pcn}_bw{bw}"] = us
            if best is None or us < best[0]:
                best = (us, pcn, bw)
            print(f"{name} pcn={pcn:2d} cores={nt // pcn:3d} bw={bw:2d}: {us:7.1f} us {gbs:5.0f} GB/s", flush=True)
    print(f"BEST {name}: {best[0]:.1f} us pcn={best[1]} bw={best[2]}  ({K * k * n * bpe / best[0] / 1e3:.0f} GB/s)")
save(f"s12_expert_sweep_{fmt_name}.json", res)
ttnn.close_device(dev)
