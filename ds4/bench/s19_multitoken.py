"""S19: cost of verifying k tokens at once (MTP / speculative decode) on the card.

Batch-1 decode already pads every activation to a 32-row tile, so k <= 32 tokens ride in the same tile: dense GEMVs
read the same weights once. What grows is the routed-expert union (each token brings its own 6). Measured here:
routed W13 + W2 sparse_matmul time vs the number of distinct experts, and a dense GEMV with 1 vs 4 real rows.
"""
import torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
G = dev.compute_with_storage_grid_size()
L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                            fp32_dest_acc_en=False, packer_l1_acc=True)
D, I, NE = 5120, 2304, 32
torch.manual_seed(0)
W13 = ttnn.from_torch(torch.randn(1, NE, D, 2 * I) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
W2 = ttnn.from_torch(torch.randn(1, NE, I, D) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
X = ttnn.from_torch(torch.randn(1, 1, 32, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)


def pc(n, pcn, bw):
    nc = (n // 32) // pcn
    gx = max(d for d in range(1, G.x + 1) if nc % d == 0)
    sw = max(d for d in range(1, 9) if pcn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, nc // gx), in0_block_w=bw, out_subblock_h=1, out_subblock_w=sw,
        per_core_M=1, per_core_N=pcn, fuse_batch=False, fused_activation=None, mcast_in0=True)


p13, p2 = pc(2 * I, 4, 4), pc(D, 8, 4)
res = {}
for n in (7, 13, 19, 25):
    idx = ttnn.from_torch(torch.randperm(NE)[:n].view(1, 1, 1, n).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    sp = ttnn.from_torch(torch.zeros(1, 1, 1, NE), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    A = ttnn.from_torch(torch.randn(1, n, 32, I), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
    f13 = lambda: ttnn.sparse_matmul(X, W13, sparsity=sp, indices=idx, program_config=p13, is_input_a_sparse=False,
                                     is_input_b_sparse=True, memory_config=L1, compute_kernel_config=ck)
    f2 = lambda: ttnn.sparse_matmul(A, W2, sparsity=sp, indices=idx, program_config=p2, is_input_a_sparse=True,
                                    is_input_b_sparse=True, memory_config=L1, compute_kernel_config=ck)
    t13, t2 = time_trace(dev, f13, iters=10) * 1e6, time_trace(dev, f2, iters=10) * 1e6
    res[n] = dict(w13=t13, w2=t2)
    print(f"{n:2d} experts: W13 {t13:6.1f} us  W2 {t2:6.1f} us  total {t13 + t2:6.1f} us  ({(t13 + t2) / n:.1f} us/expert)",
          flush=True)
    ttnn.deallocate(A)
# dense GEMV: 1 real row vs 4 real rows in the same tile (the cost is the tile's, rows are free)
W = ttnn.from_torch(torch.randn(8192, 5120) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 3), in0_block_w=4,
                                                        out_subblock_h=1, out_subblock_w=5, per_core_M=1, per_core_N=5,
                                                        fuse_batch=True, fused_activation=None, mcast_in0=True)
for rows in (1, 4, 32):
    x = torch.zeros(32, 8192); x[:rows] = torch.randn(rows, 8192)
    Xd = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
    t = time_trace(dev, lambda: ttnn.matmul(Xd, W, program_config=cfg, memory_config=L1, compute_kernel_config=ck), iters=10) * 1e6
    res[f"wo_b_rows{rows}"] = t
    print(f"wo_b 8192x5120 with {rows:2d} real rows: {t:6.1f} us", flush=True)
save("s19_multitoken.json", res)
ttnn.close_device(dev)
