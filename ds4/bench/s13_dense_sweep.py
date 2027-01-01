"""S13: 1D-mcast program-config sweep for every dense decode GEMV shape of a layer (bfp8 weights, x [32, k] row 0)."""
import torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
G = dev.compute_with_storage_grid_size()
L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                            fp32_dest_acc_en=False, packer_l1_acc=True)
SHAPES = {"wq_a": (5120, 1280), "wq_b": (1280, 32768), "wkv": (5120, 512), "wo_b": (8192, 5120),
          "sh13": (5120, 4608), "sh2": (2304, 5120)}
res = {}
for name, (k, n) in SHAPES.items():
    W = ttnn.from_torch(torch.randn(k, n) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
    X = ttnn.from_torch(torch.randn(32, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
    kt, nt = k // 32, n // 32
    best = None
    for pcn in [p for p in range(1, 65) if nt % p == 0 and nt // p <= G.x * G.y and nt // p >= 8]:
        nc = nt // pcn
        gx = min(G.x, nc); gy = -(-nc // gx)
        sw = max(d for d in range(1, 9) if pcn % d == 0)
        for bw in [b for b in (2, 4, 8, 16) if kt % b == 0]:
            cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=1, out_subblock_w=sw,
                per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
            f = lambda: ttnn.matmul(X, W, program_config=cfg, memory_config=L1, compute_kernel_config=ck)
            try:
                us = time_trace(dev, f, iters=15) * 1e6
            except Exception:
                continue
            if best is None or us < best[0]:
                best = (us, pcn, bw, nc)
    gbs = k * n * 1.0625 / best[0] / 1e3
    res[name] = dict(us=best[0], pcn=best[1], bw=best[2], cores=best[3])
    print(f"{name:5s} {k:5d}x{n:5d}: best {best[0]:6.1f} us  pcn={best[1]} bw={best[2]} cores={best[3]}  {gbs:.0f} GB/s",
          flush=True)
    ttnn.deallocate(W)
save("s13_dense_sweep.json", res)
ttnn.close_device(dev)
