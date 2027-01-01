"""S4a: cost of the relayouts a batch-1 decode layer needs (trace replay, per op)."""
import torch, ttnn
from common import open_dev, time_trace, save, tt

dev = open_dev()
L1 = ttnn.L1_MEMORY_CONFIG
res = {}


def per_op(fn, n=8):
    def chain():
        for o in [fn() for _ in range(n)]:
            ttnn.deallocate(o)
    return time_trace(dev, chain, iters=50) / n * 1e6


cases = [((1, 32768), (64, 512)), ((64, 512), (8, 4096)), ((8, 1024), (1, 8192)), ((4, 5120), (1, 20480)),
         ((1, 20480), (4, 5120)), ((64, 512), (1, 1, 64, 512))]
for src, dst in cases:
    x = torch.randn(*src)
    X = tt(x, dev, mem=L1)
    try:
        y = ttnn.to_torch(ttnn.reshape(X, dst)).float()
        ok = torch.equal(y.reshape(-1), x.bfloat16().float().reshape(-1))
        us = per_op(lambda: ttnn.reshape(X, dst, memory_config=L1))
        print(f"reshape {src} -> {dst}: {us:7.1f} us  exact={ok}", flush=True)
        res[f"reshape {src}->{dst}"] = us
    except Exception as e:
        print(f"reshape {src} -> {dst}: FAILED {str(e).splitlines()[0][:150]}")
# slices and concats of the same sizes
X = tt(torch.randn(64, 512), dev, mem=L1)
us = per_op(lambda: ttnn.slice(X, (0, 448), (64, 512), memory_config=L1)); print(f"slice 64x512[:,448:]: {us:.1f} us"); res["slice_rope"] = us
A = tt(torch.randn(128, 512), dev, mem=L1); B = tt(torch.randn(512, 512), dev, mem=L1)
us = per_op(lambda: ttnn.concat([A, B], dim=0, memory_config=L1)); print(f"concat 128+512 rows: {us:.1f} us"); res["concat_kv"] = us
us = per_op(lambda: ttnn.transpose(A, -2, -1, memory_config=L1)); print(f"transpose 128x512: {us:.1f} us"); res["transpose"] = us
# small matmuls that replace relayouts
T = tt(torch.randn(32, 32), dev, mem=L1); H = tt(torch.randn(32, 5120), dev, mem=L1)
us = per_op(lambda: ttnn.matmul(T, H, memory_config=L1)); print(f"matmul 32x32 @ 32x5120 (hc_pre/post): {us:.1f} us"); res["mm_hc"] = us
Q = tt(torch.randn(64, 512), dev, mem=L1); J = tt(torch.randn(512, 512), dev, mem=L1)
us = per_op(lambda: ttnn.matmul(Q, J, memory_config=L1)); print(f"matmul 64x512 @ 512x512 (rope swap): {us:.1f} us"); res["mm_rope"] = us
K = tt(torch.randn(640, 512), dev, mem=L1)
us = per_op(lambda: ttnn.matmul(Q, K, transpose_b=True, memory_config=L1)); print(f"matmul q@K^T 64x512 @ 512x640: {us:.1f} us"); res["mm_qk"] = us
P = tt(torch.randn(64, 640), dev, mem=L1)
us = per_op(lambda: ttnn.matmul(P, K, memory_config=L1)); print(f"matmul P@V 64x640 @ 640x512: {us:.1f} us"); res["mm_pv"] = us
us = per_op(lambda: ttnn.softmax(P, dim=-1, memory_config=L1)); print(f"softmax 64x640: {us:.1f} us"); res["softmax"] = us
us = per_op(lambda: ttnn.multiply(Q, Q, memory_config=L1)); print(f"mul 64x512: {us:.1f} us"); res["mul"] = us
save("s4a_relayout.json", res)
ttnn.close_device(dev)
