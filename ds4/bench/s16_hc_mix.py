"""S16: HC mixes (rms(flat H) @ fn^T, flat = 4 streams x 5120) without flattening H.

M0  engine: slice + reshape to [1, 40, 1, 512] + typecast + K-split matmul + sums (S9b)
M1  H [32, 5120] (rows 0..3 = streams) stays as it is:
      M  = H @ W96            W96[k, 24 s + j] = fn[j, s*5120 + k]        -> [32, 96]
      Z  = ONES @ ((M * MASK) @ S)   MASK keeps row s's block s; S folds the 4 blocks; ONES sums rows -> row 0
      ss = ONES @ ((H * H) @ ONESK)  ONESK = 1/20480 everywhere             -> row 0 = mean(flat^2)
      mixes = Z * rsqrt(ss + eps)
"""
import torch, ttnn
from common import open_dev, time_trace, save

dev = open_dev()
L1 = ttnn.L1_MEMORY_CONFIG
HC, D = 4, 5120
hifi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=False)
tt = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
torch.manual_seed(0)
h = torch.randn(HC, D) * 3
fn = torch.randn(24, HC * D) * 0.01
flat = h.reshape(1, -1)
ref = ((flat / flat.pow(2).mean().add(1e-20).sqrt()) @ fn.t())[0]
H = tt(torch.cat([h, torch.zeros(32 - HC, D)]))
res = {}

# M0
NB = 40
FN3 = ttnn.from_torch(fn.t().reshape(NB, HC * D // NB, 24).unsqueeze(0), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                      device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
def m0():
    x = ttnn.reshape(ttnn.slice(H, (0, 0), (HC, D)), (1, NB, 1, HC * D // NB))
    x = ttnn.typecast(x, ttnn.float32)
    m = ttnn.sum(ttnn.matmul(x, FN3, memory_config=L1, compute_kernel_config=hifi), dim=1, keepdim=True)
    ss = ttnn.sum(ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True), dim=1, keepdim=True)
    return ttnn.reshape(ttnn.multiply(m, ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / (HC * D)), 1e-20))), (1, 24))
o = ttnn.to_torch(m0()).float().flatten()[:24]
us = time_trace(dev, m0, iters=30) * 1e6
print(f"M0 engine (K-split):      {us:6.1f} us  rel {rel(o, ref):.5f}", flush=True)
res["M0"] = us

def m0a():   # no typecast: bf16 x straight into the fp32-weight matmul; squares written as fp32
    x = ttnn.reshape(ttnn.slice(H, (0, 0), (HC, D)), (1, NB, 1, HC * D // NB))
    m = ttnn.sum(ttnn.matmul(x, FN3, memory_config=L1, compute_kernel_config=hifi, dtype=ttnn.float32), dim=1, keepdim=True)
    ss = ttnn.sum(ttnn.sum(ttnn.multiply(x, x, dtype=ttnn.float32), dim=-1, keepdim=True), dim=1, keepdim=True)
    return ttnn.reshape(ttnn.multiply(m, ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / (HC * D)), 1e-20))), (1, 24))
def m0b():  # + one sum over both dims, scale folded into the rsqrt argument via the square's multiply
    x = ttnn.reshape(ttnn.slice(H, (0, 0), (HC, D)), (1, NB, 1, HC * D // NB))
    m = ttnn.sum(ttnn.matmul(x, FN3, memory_config=L1, compute_kernel_config=hifi, dtype=ttnn.float32), dim=1, keepdim=True)
    ss = ttnn.sum(ttnn.multiply(x, x, dtype=ttnn.float32), dim=[1, 3], keepdim=True, scalar=1.0 / (HC * D))
    return ttnn.reshape(ttnn.multiply(m, ttnn.rsqrt(ttnn.add(ss, 1e-20))), (1, 24))
def m0c():  # + the K-split partials reduced by the same sum as the squares: matmul against [FN3 | 1/20480 col]? no:
    # squares via x @ x^T per split (a [1, NB, 1, 1] dot) then one sum over dim 1 for [m | ss] concatenated
    x = ttnn.reshape(ttnn.slice(H, (0, 0), (HC, D)), (1, NB, 1, HC * D // NB))
    part = ttnn.matmul(x, FN3, memory_config=L1, compute_kernel_config=hifi, dtype=ttnn.float32)   # [1, NB, 1, 24]
    sq = ttnn.matmul(x, x, transpose_b=True, memory_config=L1, compute_kernel_config=hifi, dtype=ttnn.float32)  # [1,NB,1,1]
    both = ttnn.sum(ttnn.concat([part, sq], dim=-1), dim=1, keepdim=True)                          # [1, 1, 1, 25]
    m = ttnn.slice(both, (0, 0, 0, 0), (1, 1, 1, 24)); ss = ttnn.slice(both, (0, 0, 0, 24), (1, 1, 1, 25))
    return ttnn.reshape(ttnn.multiply(m, ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / (HC * D)), 1e-20))), (1, 24))
for nm, f in (("M0a no typecast", m0a), ("M0b + one sum", m0b), ("M0c dot squares", m0c)):
    try:
        o = ttnn.to_torch(f()).float().flatten()[:24]
        us = time_trace(dev, f, iters=30) * 1e6
        print(f"{nm:24s} {us:6.1f} us  rel {rel(o, ref):.5f}", flush=True); res[nm] = us
    except Exception as e:
        print(nm, "FAILED", str(e).splitlines()[0][:200])
import sys; save("s16_hc_mix.json", res); ttnn.close_device(dev); sys.exit()
# M1
w96 = torch.zeros(D, 96)
for s in range(HC):
    w96[:, 24 * s:24 * s + 24] = fn[:, s * D:(s + 1) * D].t()
mask = torch.zeros(32, 96)
for s in range(HC):
    mask[s, 24 * s:24 * s + 24] = 1
S = torch.zeros(96, 32)
for s in range(HC):
    S[24 * s + torch.arange(24), torch.arange(24)] = 1
ones = torch.zeros(32, 32); ones[0, :] = 1
for wdt in (ttnn.float32, ttnn.bfloat16):
    W96 = ttnn.from_torch(w96, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    MASK, SS, ONES = tt(mask, ttnn.float32), tt(S, ttnn.float32), tt(ones, ttnn.float32)
    ONESK = ttnn.from_torch(torch.full((D, 32), 1.0 / (HC * D)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
    G = dev.compute_with_storage_grid_size()
    def m1(split=None):
        mm = lambda a, b: ttnn.matmul(a, b, memory_config=L1, compute_kernel_config=hifi)
        M = mm(H, W96)                                              # [32, 96]
        Z = mm(ONES, mm(ttnn.multiply(M, MASK), SS))                # row 0 = raw mixes
        sq = mm(ONES, mm(ttnn.multiply(H, H), ONESK))               # row 0 = mean(flat^2)
        mix = ttnn.multiply(Z, ttnn.rsqrt(ttnn.add(sq, 1e-20)))
        return ttnn.slice(mix, (0, 0), (1, 24))
    o = ttnn.to_torch(m1()).float().flatten()[:24]
    us = time_trace(dev, m1, iters=30) * 1e6
    print(f"M1 matmul-only W {wdt}: {us:6.1f} us  rel {rel(o, ref):.5f}", flush=True)
    res[f"M1_{wdt}"] = us
    # M1b: the two K=5120 matmuls fused: [H | H*H] @ [[W96, 0], [0, ONESK]] needs a concat; instead stack the RHS
    # column-wise and the LHS row-wise: [H ; H*H] ([64, 5120]) @ [W96 | ONESK] ([5120, 128]) -> rows 0..31 x cols 0..95
    # give M, rows 32..63 x cols 96..127 give the squares.
    WB = ttnn.from_torch(torch.cat([w96, torch.full((D, 32), 1.0 / (HC * D))], 1), dtype=wdt, layout=ttnn.TILE_LAYOUT,
                         device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    def m1b():
        mm = lambda a, b: ttnn.matmul(a, b, memory_config=L1, compute_kernel_config=hifi)
        B = mm(ttnn.concat([H, ttnn.multiply(H, H)], dim=0), WB)    # [64, 128]
        M = ttnn.slice(B, (0, 0), (32, 96)); Q = ttnn.slice(B, (32, 96), (64, 128))
        Z = mm(ONES, mm(ttnn.multiply(M, MASK), SS))
        sq = mm(ONES, Q)
        return ttnn.slice(ttnn.multiply(Z, ttnn.rsqrt(ttnn.add(sq, 1e-20))), (0, 0), (1, 24))
    o = ttnn.to_torch(m1b()).float().flatten()[:24]
    us = time_trace(dev, m1b, iters=30) * 1e6
    print(f"M1b one K=5120 matmul W {wdt}: {us:6.1f} us  rel {rel(o, ref):.5f}", flush=True)
    res[f"M1b_{wdt}"] = us
save("s16_hc_mix.json", res)
ttnn.close_device(dev)
