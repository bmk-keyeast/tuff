"""S22: dense weights in their own FP8 (e4m3) instead of bfp8. The checkpoint scales every 32x32 block by a power of two; inside
one matrix those powers differ by at most 2^4, so the whole matrix can share the largest one: smaller blocks move down by
1..4 exponents, which is exact except for the few values that fall into e4m3's subnormals. Real weights, trace replay.
"""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, tt
from weights import Checkpoint
from layer import Cfg
from native_ops import Fp8Dense

ck = Checkpoint(); dev = open_dev(); cfg = Cfg(dev); L1 = ttnn.L1_MEMORY_CONFIG; res = {}
ck_lofi32 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=True)
db = lambda a, b: (10 * torch.log10(b.double().square().sum() / (a.double() - b.double()).square().sum().clamp_min(1e-300))).item()
torch.manual_seed(0)
for name, pcn, bw in (("attn.wq_a", 2, 16), ("attn.wq_b", 16, 2), ("attn.wkv", 2, 16), ("attn.wo_b", 5, 4)):
    full = f"layers.0.{name}.weight"
    W = ck.get(full).t(); k, n = W.shape
    d8 = Fp8Dense(dev, ck, full)
    x = torch.zeros(32, k); x[:4] = torch.randn(4, k); x = x.bfloat16().float(); X = tt(x, dev, mem=L1)
    want = x[:4].double() @ W.double()
    r = {"fp8 common scale SNR dB": d8.snr}
    pc = cfg.gemv(k, n, pcn, bw)

    def report(nm, f, mul):
        y = ttnn.to_torch(f()).double().reshape(-1, n)[:4] * mul
        t = time_trace(dev, f, iters=50) * 1e6
        r[nm] = dict(us=t, rel=((y - want).norm() / want.norm()).item())
        print(f"{name:10s} {nm:20s} {t:6.1f} us  rel err {r[nm]['rel']:.5f}", flush=True)
    for nm, kc in (("bfp8 LoFi (now)", cfg.ck_lofi), ("bfp8 LoFi fp32 dest", ck_lofi32)):
        if kc is ck_lofi32:                                            # fp32 DEST holds 4 tiles
            pc.out_subblock_w = max(d for d in range(1, 5) if pcn % d == 0)
        w = ttnn.from_torch(W.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        f = lambda: ttnn.matmul(X, w, program_config=pc, memory_config=L1, compute_kernel_config=kc, dtype=ttnn.bfloat16)
        report(nm, f, 1.0); ttnn.deallocate(w)
    report("fp8 fused LoFi", lambda: d8(X), 1.0)
    print(f"{name:10s} FP8 with one scale per matrix: SNR {d8.snr:.0f} dB", flush=True)
    ttnn.deallocate(d8.w)
    res[name] = r
# wo_a: 8 groups of 4096 -> 1024; x[g] = group g's input; and wq_a + wkv (same x) in one op
W = ck.get("layers.0.attn.wo_a.weight").view(8, 1024, 4096)
x = torch.zeros(1, 8, 32, 4096); x[0, :, :4] = torch.randn(8, 4, 4096); x = x.bfloat16().float(); X = tt(x, dev, mem=L1)
want = torch.einsum("gtk,gnk->tgn", x[0, :, :4].double(), W.double()).reshape(4, -1)
def report2(nm, d, X, want, rows):
    y = ttnn.to_torch(d(X)).double()
    t = time_trace(dev, lambda: d(X), iters=50) * 1e6
    res[nm] = dict(us=t, rel=((y[:rows] - want).norm() / want.norm()).item(), snr=d.snr, rest=y[rows:].abs().max().item())
    print(f"{nm:24s} {t:6.1f} us  rel err {res[nm]['rel']:.5f}  SNR {d.snr:.0f} dB  other rows max {res[nm]['rest']}", flush=True)
report2("wo_a grouped", Fp8Dense(dev, ck, "layers.0.attn.wo_a.weight", groups=8), X, want, 4)
x = torch.zeros(32, 5120); x[:4] = torch.randn(4, 5120); x = x.bfloat16().float(); X = tt(x, dev, mem=L1)
nm = ["layers.0.attn.wq_a.weight", "layers.0.attn.wkv.weight"]
report2("wq_a + wkv", Fp8Dense(dev, ck, nm), X, x[:4].double() @ torch.cat([ck.get(n) for n in nm]).double().t(), 4)
save("s22_dense_fp8.json", res)
ttnn.close_device(dev)
