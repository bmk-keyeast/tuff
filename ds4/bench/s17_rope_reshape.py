"""S17: rope as one matmul with a per-position rotation matrix, and tile reshapes through ROW_MAJOR.

R0 engine rope: x*C + (x@J)*S (4 ops)          R1: x @ R_p, R_p = diag(C) + J diag(S) built once per token
Q0 engine: slice row 0 of [32, 32768] + tile reshape to [64, 512]     Q1: slice, untilize, reshape, tilize
O0 engine: [64, 512] -> [1, 8, 1, 4096] tile reshape + pad to 32 rows O1: through ROW_MAJOR
"""
import torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
L1 = ttnn.L1_MEMORY_CONFIG
NH, HD = 64, 512
hifi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=False)
tt = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
res = {}
torch.manual_seed(0)
pos = 200
fr = 1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64)) * pos
cos = torch.ones(HD); sin = torch.zeros(HD)
cos[HD - 64:] = torch.cos(fr).repeat_interleave(2); sin[HD - 64:] = torch.sin(fr).repeat_interleave(2)
J = torch.zeros(HD, HD)
for i in range(HD - 64, HD, 2):
    J[i + 1, i] = -1.0; J[i, i + 1] = 1.0
x = torch.randn(NH, HD)
ref = x * cos + (x @ J) * sin
X, C, S, JJ = tt(x), tt(cos.expand(NH, HD).contiguous()), tt(sin.expand(NH, HD).contiguous()), tt(J)
r0 = lambda: ttnn.add(ttnn.multiply(X, C), ttnn.multiply(ttnn.matmul(X, JJ, compute_kernel_config=hifi), S))
o = ttnn.to_torch(r0()).float()
print(f"R0 engine rope (4 ops):   {time_trace(dev, r0, iters=30) * 1e6:6.1f} us  rel {rel(o, ref):.4f}", flush=True)
# R_p on the card from the position's cos/sin row: R = diag(C) + J diag(S)  ->  R = I*C_col + J * S_row
I = tt(torch.eye(HD))
Ccol, Srow = tt(cos.view(HD, 1).expand(HD, HD).contiguous()), tt(sin.view(1, HD).expand(HD, HD).contiguous())
def build():
    return ttnn.add(ttnn.multiply(I, Ccol), ttnn.multiply(JJ, Srow))
Rp = build()
print(f"   R_p build (once per token, all layers): {time_trace(dev, build, iters=30) * 1e6:6.1f} us", flush=True)
r1 = lambda: ttnn.matmul(X, Rp, memory_config=L1, compute_kernel_config=hifi)
o = ttnn.to_torch(r1()).float()
print(f"R1 rope = x @ R_p (1 op): {time_trace(dev, r1, iters=30) * 1e6:6.1f} us  rel {rel(o, ref):.4f}", flush=True)
G = dev.compute_with_storage_grid_size()
for pcn in (1, 2, 4):
    nc = 16 // pcn
    for pm in (1, 2):
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(nc, 2 // pm),
                                                              in0_block_w=4, out_subblock_h=1, out_subblock_w=pcn,
                                                              per_core_M=pm, per_core_N=pcn, transpose_mcast=False,
                                                              fused_activation=None)
        f = lambda cfg=cfg: ttnn.matmul(X, Rp, program_config=cfg, memory_config=L1, compute_kernel_config=hifi)
        try:
            o = ttnn.to_torch(f()).float()
            print(f"R1 2D pc cores {nc}x{2 // pm} pcn={pcn}: {time_trace(dev, f, iters=30) * 1e6:6.1f} us rel {rel(o, ref):.4f}",
                  flush=True)
        except Exception as e:
            print("R1 pc FAILED", str(e).splitlines()[0][:120])

# ---- reshapes ---------------------------------------------------------------------------------------------------------
qf = torch.randn(32, NH * HD)
QF = tt(qf)
q0 = lambda: ttnn.reshape(ttnn.slice(QF, (0, 0), (1, NH * HD)), (NH, HD))
print(f"Q0 slice + tile reshape:  {time_trace(dev, q0, iters=30) * 1e6:6.1f} us", flush=True)
def q1():
    r = ttnn.to_layout(ttnn.slice(QF, (0, 0), (1, NH * HD)), ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.to_layout(ttnn.reshape(r, (NH, HD)), ttnn.TILE_LAYOUT)
print(f"Q1 via ROW_MAJOR:         {time_trace(dev, q1, iters=30) * 1e6:6.1f} us  ok "
      f"{torch.equal(ttnn.to_torch(q1()), ttnn.to_torch(q0()))}", flush=True)
def q2():
    r = ttnn.to_layout(QF, ttnn.ROW_MAJOR_LAYOUT)
    r = ttnn.slice(r, (0, 0), (1, NH * HD))
    return ttnn.to_layout(ttnn.reshape(r, (NH, HD)), ttnn.TILE_LAYOUT)
print(f"Q2 untilize, slice, reshape, tilize: {time_trace(dev, q2, iters=30) * 1e6:6.1f} us", flush=True)
O = tt(torch.randn(NH, HD))
o0 = lambda: ttnn.pad(ttnn.reshape(O, (1, 8, 1, 4096)), [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0)
print(f"O0 tile reshape + pad:    {time_trace(dev, o0, iters=30) * 1e6:6.1f} us", flush=True)
def o1():
    r = ttnn.reshape(ttnn.to_layout(O, ttnn.ROW_MAJOR_LAYOUT), (1, 8, 1, 4096))
    return ttnn.to_layout(ttnn.pad(r, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0), ttnn.TILE_LAYOUT)
print(f"O1 via ROW_MAJOR:         {time_trace(dev, o1, iters=30) * 1e6:6.1f} us  ok "
      f"{torch.equal(ttnn.to_torch(o1()), ttnn.to_torch(o0()))}", flush=True)
def o2():   # tilize pads to 32 rows by itself
    r = ttnn.reshape(ttnn.to_layout(O, ttnn.ROW_MAJOR_LAYOUT), (1, 8, 1, 4096))
    return ttnn.to_layout(r, ttnn.TILE_LAYOUT)
print(f"O2 via ROW_MAJOR, tilize pads: {time_trace(dev, o2, iters=30) * 1e6:6.1f} us", flush=True)
save("s17_rope_reshape.json", res)
ttnn.close_device(dev)
