"""S3: routed-expert FFN on the card for one decode token, experts picked on device.

x [1,1,32,5120] (row 0 real). W13 [1,E,5120,4608] = w1|w3 fused per expert (interleaved per 32-col tile group so a
core's output block holds matching gate/up columns is NOT needed: we split the halves after the matmul).
W2 [1,E,2304,5120]. The 6 active ids come from a device tensor (UINT16), as ttnn.topk would produce them.

  stage 1  h  = sparse_matmul(x, W13, indices)          -> [1,6,32,4608]   (gather mode: only the 6 are read)
  stage 2  a  = silu(min(g, L)) * clamp(u, -L, L)         -> [1,6,32,2304]
  stage 3  y_e = sparse_matmul(a, W2, indices)            -> [1,6,32,5120]   (a sparse, b sparse)
  stage 4  y  = sum_e w_e * y_e                          -> [1,1,32,5120]

Checked against torch on the same rounded weights, timed by trace replay.
"""
import math, sys, torch, ttnn
from common import open_dev, time_trace, save

torch.manual_seed(0)
dev = open_dev()
G = dev.compute_with_storage_grid_size()
E, D, I, K = 32, 5120, 2304, 6
fmt = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b}[sys.argv[1] if len(sys.argv) > 1 else "bfp4"]
CK = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                            fp32_dest_acc_en=False, packer_l1_acc=True)
L1 = ttnn.L1_MEMORY_CONFIG
DR = ttnn.DRAM_MEMORY_CONFIG


def pc1d(kt, nt, pcn, bw):
    assert nt % pcn == 0
    nc = nt // pcn
    gx = max(d for d in range(1, G.x + 1) if nc % d == 0); gy = nc // gx
    assert gy <= G.y, (nc, gx, gy)
    sw = max(d for d in range(1, 9) if pcn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=1, out_subblock_w=sw,
        per_core_M=1, per_core_N=pcn, fuse_batch=False, fused_activation=None, mcast_in0=True)


w13 = (torch.randn(1, E, D, 2 * I) * 0.02).bfloat16()
w2 = (torch.randn(1, E, I, D) * 0.02).bfloat16()
W13 = ttnn.from_torch(w13, dtype=fmt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
W2 = ttnn.from_torch(w2, dtype=fmt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
# the rounded weights, for the reference
w13r = ttnn.to_torch(W13).float(); w2r = ttnn.to_torch(W2).float()
del w13, w2

x = torch.zeros(1, 1, 32, D); x[0, 0, 0] = torch.randn(D)
X = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
ids = torch.tensor([3, 17, 5, 29, 0, 11])
IDX = ttnn.from_torch(ids.view(1, 1, 1, K).to(torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
sp = torch.zeros(1, 1, 1, E); sp[..., ids] = 1
SP = ttnn.from_torch(sp, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
SPA = ttnn.from_torch(torch.ones(1, 1, 1, K), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
wts = torch.tensor([0.3, 0.25, 0.2, 0.1, 0.1, 0.05]) * 1.5
WT = ttnn.from_torch(wts.view(1, K, 1, 1).expand(1, K, 32, 32).contiguous(), dtype=ttnn.bfloat16,
                     layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
LIM = 10.0

res = {}
best = None
for pcn, bw in [(2, 16), (3, 16), (4, 16), (4, 32), (6, 16), (8, 16), (9, 16), (12, 16)]:
    pc_a = pc1d(D // 32, 2 * I // 32, pcn, bw)
    try:
        f = lambda: ttnn.sparse_matmul(X, W13, sparsity=SP, indices=IDX, program_config=pc_a, is_input_a_sparse=False,
                                       is_input_b_sparse=True, memory_config=L1, compute_kernel_config=CK)
        h = f()
        t = time_trace(dev, lambda: ttnn.deallocate(f()), iters=50)
        print(f"stage1 W13 gather pcn={pcn} bw={bw}: {t*1e6:.1f} us  shape {list(h.shape)}", flush=True)
        if best is None or t < best[0]:
            best = (t, pcn, bw)
        ttnn.deallocate(h)
    except Exception as e:
        print(f"stage1 pcn={pcn} bw={bw} FAILED {str(e).splitlines()[0][:200]}", flush=True)
res["stage1_best"] = best
t1, pcn, bw = best
pc_a = pc1d(D // 32, 2 * I // 32, pcn, bw)
stage1 = lambda: ttnn.sparse_matmul(X, W13, sparsity=SP, indices=IDX, program_config=pc_a, is_input_a_sparse=False,
                                    is_input_b_sparse=True, memory_config=L1, compute_kernel_config=CK)
h = stage1()
print("stage1 out shape", list(h.shape))
h = ttnn.reshape(h, (1, K, 32, 2 * I))
ref_h = torch.stack([x[0, 0] @ w13r[0, i] for i in ids]).unsqueeze(0)
got = ttnn.to_torch(h).float()
pcc = torch.corrcoef(torch.stack([got[:, :, 0].flatten(), ref_h[:, :, 0].flatten()]))[0, 1].item()
print(f"stage1 pcc {pcc:.4f}")
res["stage1_pcc"] = pcc


def act(h):
    g = ttnn.slice(h, (0, 0, 0, 0), (1, K, 32, I), memory_config=L1)
    u = ttnn.slice(h, (0, 0, 0, I), (1, K, 32, 2 * I), memory_config=L1)
    g = ttnn.clamp(g, max=LIM, memory_config=L1)
    u = ttnn.clamp(u, min=-LIM, max=LIM, memory_config=L1)
    a = ttnn.multiply(ttnn.silu(g, memory_config=L1), u, memory_config=L1)
    return a


a = act(h)
ref_a = torch.nn.functional.silu(ref_h[..., :I].clamp(max=LIM)) * ref_h[..., I:].clamp(-LIM, LIM)
t_act = time_trace(dev, lambda: ttnn.deallocate(act(h)), iters=50)
print(f"stage2 act: {t_act*1e6:.1f} us")
res["stage2_us"] = t_act * 1e6

best2 = None
for pcn2, bw2 in [(2, 8), (2, 18), (4, 8), (4, 18), (5, 8), (8, 8), (10, 8), (16, 8)]:
    pc_b = pc1d(I // 32, D // 32, pcn2, bw2)
    for mode in ("indexed", "sparsity"):
        try:
            if mode == "indexed":
                f2 = lambda: ttnn.sparse_matmul(a, W2, sparsity=SP, indices=IDX, program_config=pc_b,
                                                is_input_a_sparse=True, is_input_b_sparse=True, memory_config=L1,
                                                compute_kernel_config=CK)
            else:
                break
            y = f2()
            t = time_trace(dev, lambda: ttnn.deallocate(f2()), iters=50)
            print(f"stage3 W2 {mode} pcn={pcn2} bw={bw2}: {t*1e6:.1f} us shape {list(y.shape)}", flush=True)
            if best2 is None or t < best2[0]:
                best2 = (t, pcn2, bw2)
            ttnn.deallocate(y)
        except Exception as e:
            print(f"stage3 {mode} pcn={pcn2} bw={bw2} FAILED {str(e).splitlines()[0][:200]}", flush=True)
res["stage3_best"] = best2
if best2:
    t3, pcn2, bw2 = best2
    pc_b = pc1d(I // 32, D // 32, pcn2, bw2)
    stage3 = lambda a: ttnn.sparse_matmul(a, W2, sparsity=SP, indices=IDX, program_config=pc_b, is_input_a_sparse=True,
                                          is_input_b_sparse=True, memory_config=L1, compute_kernel_config=CK)
    y = ttnn.reshape(stage3(a), (1, K, 32, D))
    ref_y = torch.stack([ref_a[0, j, 0] @ w2r[0, i] for j, i in enumerate(ids)])
    got = ttnn.to_torch(y).float()[0, :, 0]
    pcc = torch.corrcoef(torch.stack([got.flatten(), ref_y.flatten()]))[0, 1].item()
    print(f"stage3 pcc {pcc:.4f}")
    res["stage3_pcc"] = pcc

    def combine(y):
        return ttnn.sum(ttnn.multiply(y, WT, memory_config=L1), dim=1, keepdim=True, memory_config=L1)
    t4 = time_trace(dev, lambda: ttnn.deallocate(combine(y)), iters=50)
    print(f"stage4 combine: {t4*1e6:.1f} us"); res["stage4_us"] = t4 * 1e6
    out = ttnn.to_torch(combine(y)).float()[0, 0, 0]
    ref = (wts.unsqueeze(1) * ref_y).sum(0)
    pcc = torch.corrcoef(torch.stack([out, ref]))[0, 1].item()
    print(f"moe pcc {pcc:.4f}"); res["moe_pcc"] = pcc

    def full():
        h = ttnn.reshape(stage1(), (1, K, 32, 2 * I))
        a = act(h)
        y = ttnn.reshape(stage3(a), (1, K, 32, D))
        return combine(y)
    tf = time_trace(dev, lambda: ttnn.deallocate(full()), iters=50)
    nbytes = K * (D * 2 * I + I * D) * (576 / 1024 if fmt == ttnn.bfloat4_b else 1088 / 1024)
    print(f"FULL routed MoE (6 experts): {tf*1e6:.1f} us  = {nbytes/tf/1e9:.0f} GB/s effective")
    res["full_us"] = tf * 1e6; res["full_GBps"] = nbytes / tf / 1e9
save(f"s3_moe_{sys.argv[1] if len(sys.argv) > 1 else 'bfp4'}.json", res)
ttnn.close_device(dev)
