"""S2c: batch-1 GEMV with a short in0 tile.

A 32x32 in0 tile wastes 31 of 32 rows at batch 1. ttnn accepts smaller in0 tiles (1x32, 2x32, 4x32, 8x32, 16x32);
the FPU then works on fewer rows per tile and the time should drop toward the DRAM bound.
"""
import math, sys, torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
G = dev.compute_with_storage_grid_size()
L1 = ttnn.L1_MEMORY_CONFIG
CK = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                            fp32_dest_acc_en=False, packer_l1_acc=True)
BYTES = {ttnn.bfloat8_b: 1088 / 1024, ttnn.bfloat4_b: 576 / 1024}


def pc1d(kt, nt, pcn, bw, th):
    nc = math.ceil(nt / pcn)
    gx = min(G.x, nc); gy = math.ceil(nc / gx)
    sw = max(d for d in range(1, 9) if pcn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=1, out_subblock_w=sw,
        per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)


res = {}
shapes = [(5120, 2304), (2304, 5120), (5120, 4608)]
for k, n in shapes:
    for dt in (ttnn.bfloat4_b, ttnn.bfloat8_b):
        wt = torch.randn(k, n) * 0.02
        W = ttnn.from_torch(wt, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        wr = ttnn.to_torch(W).float()
        for th in (32, 16, 8, 4, 1):
            x = torch.randn(th, k)
            X = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1,
                                tile=ttnn.Tile((th, 32)))
            best = None
            for pcn in (2, 3, 4, 6, 8):
                for bw in (4, 8, 16):
                    if (k // 32) % bw or math.ceil(n // 32 / pcn) > G.x * G.y:
                        continue
                    try:
                        pc = pc1d(k // 32, n // 32, pcn, bw, th)
                        op = lambda: ttnn.matmul(X, W, program_config=pc, memory_config=L1, compute_kernel_config=CK)
                        y = ttnn.to_torch(op()).float()[:th, :n]
                        pcc = torch.corrcoef(torch.stack([y.flatten(), (x @ wr).flatten()]))[0, 1].item()
                        if pcc < 0.99:
                            continue
                        def chain():
                            for o in [op() for _ in range(8)]:
                                ttnn.deallocate(o)
                        us = time_trace(dev, chain, iters=20) / 8 * 1e6
                        if best is None or us < best[0]:
                            best = (us, pcn, bw, pcc)
                    except Exception as e:
                        err = str(e).splitlines()[0][:150]
            if best:
                us, pcn, bw, pcc = best
                gbps = k * n * BYTES[dt] / us / 1e3
                print(f"{k}x{n} {str(dt).split('.')[-1]:9s} tile {th:2d}x32: {us:6.1f} us {gbps:6.1f} GB/s pcn={pcn} bw={bw} pcc={pcc:.4f}", flush=True)
                res[f"{k}x{n}/{dt}/{th}"] = dict(us=us, GBps=gbps, pcn=pcn, bw=bw)
            else:
                print(f"{k}x{n} {dt} tile {th}x32: no config worked ({err})", flush=True)
            ttnn.deallocate(X)
        ttnn.deallocate(W)
save("s2c_tiny_tile.json", res)
ttnn.close_device(dev)
