"""S1: fixed cost per device op ("단계 고정비").

A chain of N tiny ops is timed eager (host dispatches every op) and as a trace replay (the card's command queue
replays pre-recorded programs). Slope over N = cost per op. Ops: a 1-tile add (pure overhead), an L1 32x5120 add,
and a batch-1 GEMV 32x5120 @ 5120x512 bfp8 (smallest realistic dense step).
"""
import sys, torch, ttnn
from common import open_dev, time_eager, time_trace, save, tt

dev = open_dev()
L1 = ttnn.L1_MEMORY_CONFIG
res = {}

a1 = tt(torch.randn(32, 32), dev, mem=L1)
b1 = tt(torch.randn(32, 32), dev, mem=L1)
aw = tt(torch.randn(32, 5120), dev, mem=L1)
bw = tt(torch.randn(32, 5120), dev, mem=L1)
x = tt(torch.randn(32, 5120), dev, mem=L1)
w = tt(torch.randn(5120, 512) * 0.02, dev, dtype=ttnn.bfloat8_b)

cases = {
    "add_1tile": lambda: ttnn.add(a1, b1, memory_config=L1),
    "add_32x5120_L1": lambda: ttnn.add(aw, bw, memory_config=L1),
    "gemv_5120x512_bfp8": lambda: ttnn.matmul(x, w, memory_config=L1),
}

for name, op in cases.items():
    row = {}
    for n in (1, 16, 64):
        def chain(n=n, op=op):
            outs = [op() for _ in range(n)]
            for o in outs:
                ttnn.deallocate(o)
        te = time_eager(dev, chain, iters=20)
        tr = time_trace(dev, chain, iters=100)
        row[n] = {"eager_us": te * 1e6, "trace_us": tr * 1e6}
        print(f"{name:22s} n={n:3d}  eager {te*1e6/n:8.2f} us/op   trace {tr*1e6/n:8.2f} us/op", flush=True)
    # slope between 16 and 64 removes the fixed replay/launch cost
    row["eager_slope_us"] = (row[64]["eager_us"] - row[16]["eager_us"]) / 48
    row["trace_slope_us"] = (row[64]["trace_us"] - row[16]["trace_us"]) / 48
    print(f"{name:22s} slope: eager {row['eager_slope_us']:.2f} us/op, trace {row['trace_slope_us']:.2f} us/op")
    res[name] = row

save("s1_dispatch.json", res)
ttnn.close_device(dev)
