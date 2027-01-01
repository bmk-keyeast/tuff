"""S1b: where does a matmul's ~60 us floor come from?

Sweep size (k, n) and core count at fixed trace replay, 16 ops per trace (slope not needed: 16 ops amortize the
replay start). Also compare fidelity / fp32 accumulation and a plain eltwise on the same cores.
"""
import math, torch, ttnn
from common import open_dev, time_trace, save, tt

dev = open_dev()
L1 = ttnn.L1_MEMORY_CONFIG
res = {}


def per_op(fn, n=16):
    def chain():
        for o in [fn() for _ in range(n)]:
            ttnn.deallocate(o)
    return time_trace(dev, chain, iters=50) / n * 1e6


def ck(fid=ttnn.MathFidelity.LoFi, fp32=False):
    return ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=True,
                                                  fp32_dest_acc_en=fp32, packer_l1_acc=True)


for (k, n) in [(32, 32), (256, 256), (1024, 1024), (5120, 512), (5120, 2304)]:
    x = tt(torch.randn(32, k), dev, mem=L1)
    w = tt(torch.randn(k, n) * 0.02, dev, dtype=ttnn.bfloat8_b)
    for cores in (None, (1, 1), (8, 1), (11, 10)):
        kw = {} if cores is None else {"core_grid": ttnn.CoreGrid(y=cores[1], x=cores[0])}
        try:
            us = per_op(lambda: ttnn.matmul(x, w, memory_config=L1, compute_kernel_config=ck(), **kw))
        except Exception as e:
            us = float("nan")
            print("fail", k, n, cores, str(e).splitlines()[0][:120])
        print(f"matmul 32x{k} @ {k}x{n} bfp8 cores={cores}: {us:7.1f} us", flush=True)
        res[f"mm_{k}x{n}_{cores}"] = us
    ttnn.deallocate(x); ttnn.deallocate(w)

# fidelity / dest accumulation on the same GEMV
x = tt(torch.randn(32, 5120), dev, mem=L1)
w = tt(torch.randn(5120, 512) * 0.02, dev, dtype=ttnn.bfloat8_b)
for name, c in {"LoFi": ck(), "HiFi2": ck(ttnn.MathFidelity.HiFi2), "HiFi4_fp32": ck(ttnn.MathFidelity.HiFi4, True),
                "none": None}.items():
    us = per_op(lambda: ttnn.matmul(x, w, memory_config=L1, compute_kernel_config=c))
    print(f"gemv 5120x512 {name}: {us:.1f} us")
    res[f"fid_{name}"] = us
# the same math as a linear with a bias-free path
us = per_op(lambda: ttnn.linear(x, w, memory_config=L1, compute_kernel_config=ck()))
print(f"linear 5120x512: {us:.1f} us"); res["linear"] = us
# eltwise unary and reductions for comparison
us = per_op(lambda: ttnn.silu(x, memory_config=L1)); print(f"silu 32x5120: {us:.1f} us"); res["silu"] = us
us = per_op(lambda: ttnn.rms_norm(x, epsilon=1e-6, memory_config=L1)); print(f"rms_norm 32x5120: {us:.1f} us"); res["rms_norm"] = us
us = per_op(lambda: ttnn.sum(x, dim=-1, memory_config=L1)); print(f"sum 32x5120: {us:.1f} us"); res["sum"] = us
save("s1b_matmul_floor.json", res)
ttnn.close_device(dev)
