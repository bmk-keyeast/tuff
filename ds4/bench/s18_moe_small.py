"""S18: the small ops around the routed experts.

G0 engine gate: slice, reshape [1,40,1,128], typecast, K-split matmul (bf16 W, fp32 acc), sum, reshape
G1 direct 1D-mcast GEMV x[32,5120] @ W[5120,384] bf16, fp32 accumulate and fp32 output, slice row 0
A0 engine activation on h [1,7,32,4608]: 2 slices, 2 clamps, silu, multiply, multiply by route weights (7 ops)
A1 one clamp with tensor bounds, 2 slices, multiply with silu fused as a pre-activation, multiply by weights
"""
import torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
G = dev.compute_with_storage_grid_size()
hifi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=False)
tt = lambda t, dt=ttnn.bfloat16, mem=L1: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
res = {}
torch.manual_seed(0)
D, E, I, K7, LIM = 5120, 384, 2304, 7, 10.0
x = torch.randn(32, D); x[1:] = 0
wg = (torch.randn(D, E) * 0.02).bfloat16().float()
ref = x[0:1].double() @ wg.double()
X = tt(x)
W3 = tt(wg.reshape(40, D // 40, E).unsqueeze(0), mem=DR)
def g0():
    xf = ttnn.typecast(ttnn.reshape(ttnn.slice(X, (0, 0), (1, D)), (1, 40, 1, D // 40)), ttnn.float32)
    l = ttnn.sum(ttnn.matmul(xf, W3, memory_config=L1, compute_kernel_config=hifi), dim=1, keepdim=True)
    return ttnn.reshape(l, (1, E))
err = lambda o: (o.double().flatten()[:E] - ref.flatten()).abs().max().item()
o = ttnn.to_torch(g0()).float()
print(f"G0 engine K-split gate:   {time_trace(dev, g0, iters=30) * 1e6:6.1f} us  max abs err {err(o):.2e}", flush=True)
W = tt(wg, mem=DR)
for pcn, bw in ((2, 16),):
    nc = (E // 32) // pcn
    if (E // 32) % pcn:
        continue
    cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(nc, 1),
                                                            in0_block_w=bw, out_subblock_h=1, out_subblock_w=pcn,
                                                            per_core_M=1, per_core_N=pcn, fuse_batch=True,
                                                            fused_activation=None, mcast_in0=True)
    g1 = lambda cfg=cfg: ttnn.slice(ttnn.matmul(X, W, program_config=cfg, memory_config=L1, compute_kernel_config=hifi,
                                                dtype=ttnn.float32), (0, 0), (1, E))
    o = ttnn.to_torch(g1()).float()
    print(f"G1 direct GEMV pcn={pcn} bw={bw}: {time_trace(dev, g1, iters=30) * 1e6:6.1f} us  max abs err {err(o):.2e}",
          flush=True)

h = torch.randn(1, K7, 32, 2 * I) * 6
wk = torch.rand(1, K7, 1, 1)
g_, u_ = h[..., :I], h[..., I:]
refa = torch.nn.functional.silu(g_.clamp(max=LIM)) * u_.clamp(-LIM, LIM) * wk
Hh = tt(h)
WK = ttnn.to_layout(ttnn.from_torch(wk, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev), ttnn.TILE_LAYOUT)
def a0():
    gt = ttnn.clamp(ttnn.slice(Hh, (0, 0, 0, 0), (1, K7, 32, I)), max=LIM)
    up = ttnn.clamp(ttnn.slice(Hh, (0, 0, 0, I), (1, K7, 32, 2 * I)), min=-LIM, max=LIM)
    return ttnn.multiply(ttnn.multiply(ttnn.silu(gt), up), WK)
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
o = ttnn.to_torch(a0()).float()
print(f"A0 engine activation (7 ops): {time_trace(dev, a0, iters=30) * 1e6:6.1f} us  rel {rel(o, refa):.4f}", flush=True)
lo = torch.cat([torch.full((I,), -1e30), torch.full((I,), -LIM)]).view(1, 1, 1, 2 * I).expand(1, 1, 32, 2 * I).contiguous()
hi = torch.full((1, 1, 32, 2 * I), LIM)
LO, HI = tt(lo), tt(hi)
def a1():
    c = ttnn.clamp(Hh, min=LO, max=HI)
    gt = ttnn.slice(c, (0, 0, 0, 0), (1, K7, 32, I)); up = ttnn.slice(c, (0, 0, 0, I), (1, K7, 32, 2 * I))
    a = ttnn.multiply(gt, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
    return ttnn.multiply(a, WK)
try:
    o = ttnn.to_torch(a1()).float()
    print(f"A1 tensor clamp + fused silu (5 ops): {time_trace(dev, a1, iters=30) * 1e6:6.1f} us  rel {rel(o, refa):.4f}", flush=True)
except Exception as e:
    print("A1 FAILED", str(e).splitlines()[0][:200])
def a2():
    gt = ttnn.clamp(ttnn.slice(Hh, (0, 0, 0, 0), (1, K7, 32, I)), max=LIM)
    up = ttnn.clamp(ttnn.slice(Hh, (0, 0, 0, I), (1, K7, 32, 2 * I)), min=-LIM, max=LIM)
    return ttnn.multiply(ttnn.multiply(gt, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]), WK)
try:
    o = ttnn.to_torch(a2()).float()
    print(f"A2 fused silu only (6 ops): {time_trace(dev, a2, iters=30) * 1e6:6.1f} us  rel {rel(o, refa):.4f}", flush=True)
except Exception as e:
    print("A2 FAILED", str(e).splitlines()[0][:200])
save("s18_moe_small.json", res)
ttnn.close_device(dev)
