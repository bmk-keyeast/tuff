"""S11: ttnn.experimental.deepseek_prefill.unified_routed_expert_moe (one fused program, V4 ClampedSiluGlu) used for
batch-1 decode, against the engine's sparse_matmul path (S3/S8). Timing on the card by trace replay.

Decode use: x is one token row (ROW_MAJOR bf16, DRAM); 384 local experts; counts[e] = 1 for the 6 routed experts and
0 for the rest; expert k's region is rows [32k, 32k+32) of the output; x_row_index = 0 for every row, so every
region reads the token row. Weights: 8 distinct random experts, expert e uses weights e % 8 (the op only needs a
list of 384 tensors; repeats cost no memory and change nothing in the kernel's reads).
"""
import sys, os, torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
G = dev.compute_with_storage_grid_size()
D, I, E, K, LIM = 5120, 2304, 384, 6, 10.0
fmt_name = sys.argv[1] if len(sys.argv) > 1 else "bfp8"
fmt = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[fmt_name]
DR = ttnn.DRAM_MEMORY_CONFIG
torch.manual_seed(0)
ND = 8
wg = [torch.randn(D, I) * 0.02 for _ in range(ND)]
wu = [torch.randn(D, I) * 0.02 for _ in range(ND)]
wd = [torch.randn(I, D) * 0.02 for _ in range(ND)]
T = lambda w: ttnn.from_torch(w, dtype=fmt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
Wg, Wu, Wd = [T(w) for w in wg], [T(w) for w in wu], [T(w) for w in wd]
# what the card holds (after block-float rounding), for the reference
rg = [ttnn.to_torch(w).float() for w in Wg]; ru = [ttnn.to_torch(w).float() for w in Wu]; rd = [ttnn.to_torch(w).float() for w in Wd]
gate_projs = [Wg[e % ND] for e in range(E)]; up_projs = [Wu[e % ND] for e in range(E)]; down_projs = [Wd[e % ND] for e in range(E)]

x = torch.randn(1, D)
sel = [5, 44, 116, 238, 242, 374]
u32 = lambda t: ttnn.from_torch(t.to(torch.int32).view(1, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                 memory_config=DR)
counts = torch.zeros(E, dtype=torch.int32); offs = torch.zeros(E, dtype=torch.int32)
for k, e in enumerate(sel):
    counts[e] = 1; offs[e] = 32 * k
CNT, OFF, GIDX = u32(counts), u32(offs), u32(torch.arange(E))
XR = ttnn.from_torch(torch.cat([x, torch.zeros(31, D)]), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                     memory_config=DR)
XIDX = u32(torch.zeros(32 * K))
ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                                            fp32_dest_acc_en=False, packer_l1_acc=True)
res = {}


def fused():
    return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        XR, OFF, CNT, GIDX, gate_projs, up_projs, down_projs, 32, compute_kernel_config=ck,
        activation=ttnn.RoutedExpertActivation.ClampedSiluGlu, x_row_index=XIDX, output_row_major=True)


def ref_expert(e):
    g = x @ rg[e % ND]; u = x @ ru[e % ND]
    a = torch.nn.functional.silu(g.clamp(max=LIM)) * u.clamp(-LIM, LIM)
    return a @ rd[e % ND]


out = ttnn.to_torch(fused()).float()
print("output", tuple(out.shape))
for k, e in enumerate(sel):
    r = ref_expert(e)[0]; g = out[32 * k]
    pcc = torch.corrcoef(torch.stack([g, r]))[0, 1].item()
    print(f"  expert {e:3d} (region {k}): pcc {pcc:.5f}  rel {((g - r).norm() / r.norm()).item():.4f}")
us = time_trace(dev, fused, iters=20) * 1e6
gb = K * 3 * D * I * (1.0625 if fmt == ttnn.bfloat8_b else 0.5625) / us / 1e3
print(f"fused unified_routed_expert_moe {fmt_name}, 6 of 384 active: {us:7.1f} us  ({gb:.0f} GB/s)", flush=True)
res["fused_6of384"] = us
# fixed cost of the op itself: no expert active
CNT0 = u32(torch.zeros(E))
def fused0():
    return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        XR, OFF, CNT0, GIDX, gate_projs, up_projs, down_projs, 32, compute_kernel_config=ck,
        activation=ttnn.RoutedExpertActivation.ClampedSiluGlu, x_row_index=XIDX, output_row_major=True)
us0 = time_trace(dev, fused0, iters=20) * 1e6
print(f"fused, 0 of 384 active (loop + launch floor): {us0:7.1f} us", flush=True)
res["fused_0of384"] = us0
# one expert active
c1 = torch.zeros(E, dtype=torch.int32); c1[44] = 1
CNT1 = u32(c1)
def fused1():
    return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        XR, OFF, CNT1, GIDX, gate_projs, up_projs, down_projs, 32, compute_kernel_config=ck,
        activation=ttnn.RoutedExpertActivation.ClampedSiluGlu, x_row_index=XIDX, output_row_major=True)
us1 = time_trace(dev, fused1, iters=20) * 1e6
print(f"fused, 1 of 384 active: {us1:7.1f} us", flush=True)
res["fused_1of384"] = us1
save(f"s11_fused_moe_{fmt_name}.json", res)
ttnn.close_device(dev)
