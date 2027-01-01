"""S15 (S6): weights resident in on-chip SRAM (L1) vs DRAM for the decode GEMVs, plus how much L1 is usable.

Each shape: best 1D-mcast config with the weight in DRAM (interleaved) vs in L1 (interleaved over every core's L1
bank), bfp8 (gate also bf16). Capacity: allocate 1 MiB L1 tensors until the allocator refuses.
"""
import torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
G = dev.compute_with_storage_grid_size()
L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                            fp32_dest_acc_en=False, packer_l1_acc=True)
res = {}
try:
    print(f"L1 per core: {dev.l1_size_per_core() / 2**20:.2f} MiB, worker cores {G.x * G.y}")
except Exception:
    pass

# ---- capacity ---------------------------------------------------------------------------------------------------------
held = []
try:
    while True:
        held.append(ttnn.from_torch(torch.zeros(512, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                    memory_config=L1))
        if len(held) > 400:
            break
except Exception:
    pass
cap = len(held)
print(f"usable L1 (1 MiB interleaved tensors until refusal): {cap} MiB", flush=True)
res["usable_L1_MiB"] = cap
for t in held:
    ttnn.deallocate(t)
held = []

SHAPES = {"wkv 5120x512": (5120, 512, ttnn.bfloat8_b), "gate 5120x384 bf16": (5120, 384, ttnn.bfloat16),
          "gate 5120x384 bfp8": (5120, 384, ttnn.bfloat8_b), "wq_a 5120x1280": (5120, 1280, ttnn.bfloat8_b),
          "sh2 2304x5120": (2304, 5120, ttnn.bfloat8_b), "sh13 5120x4608": (5120, 4608, ttnn.bfloat8_b),
          "wq_b 1280x32768": (1280, 32768, ttnn.bfloat8_b)}
for name, (k, n, dt) in SHAPES.items():
    w = torch.randn(k, n) * 0.02
    X = ttnn.from_torch(torch.randn(32, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
    ref = None
    out = {}
    for where, mem in (("DRAM", DR), ("L1", L1)):
        try:
            W = ttnn.from_torch(w, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
        except Exception as e:
            print(f"{name}: {where} allocation failed"); continue
        kt, nt = k // 32, n // 32
        best = None
        for pcn in [p for p in range(1, 65) if nt % p == 0 and nt // p <= G.x * G.y]:
            nc = nt // pcn; gx = min(G.x, nc); gy = -(-nc // gx)
            sw = max(d for d in range(1, 9) if pcn % d == 0)
            for bw in [b for b in (1, 2, 4, 8, 16) if kt % b == 0]:
                cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=1,
                    out_subblock_w=sw, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None,
                    mcast_in0=True)
                f = lambda: ttnn.matmul(X, W, program_config=cfg, memory_config=L1, compute_kernel_config=ck)
                try:
                    us = time_trace(dev, f, iters=10) * 1e6
                except Exception:
                    continue
                if best is None or us < best[0]:
                    best = (us, pcn, bw)
        out[where] = best[0]
        bytes_ = k * n * (2 if dt == ttnn.bfloat16 else 1.0625)
        print(f"{name:22s} {where:4s}: {best[0]:6.1f} us  ({bytes_ / best[0] / 1e3:5.0f} GB/s)  pcn={best[1]} bw={best[2]}  "
              f"{bytes_ / 2**20:.1f} MiB", flush=True)
        ttnn.deallocate(W)
    res[name] = out
save("s15_l1_weights.json", res)
ttnn.close_device(dev)
