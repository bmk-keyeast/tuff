"""S21: 6 routed experts from packed FP4 (fused read + decode + matmul, engine/native_ops.py) against the bfp8 sparse_matmul
path, on real expert weights: time by trace replay, error against the exact product in float64.
    python s21_fp4_gemv.py [experts kept on the card, default 16]
"""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, tt
from weights import Checkpoint
from native_ops import upload_fp4, NativeGemv
from layer import Cfg, _upload_experts

NE = int(sys.argv[1]) if len(sys.argv) > 1 else 16
D, I, NK = 5120, 2304, 6
ck = Checkpoint(); pre = "layers.0.ffn.experts."
dev = open_dev(); cfg = Cfg(dev); L1 = ttnn.L1_MEMORY_CONFIG
torch.manual_seed(0)
ids = torch.randperm(NE)[:NK]
idx = ttnn.from_torch(ids.view(1, 1, 1, NK).int(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
sp = ttnn.from_torch(torch.zeros(1, 1, 1, NE), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
res = {"experts_on_card": NE}
rel = lambda a, b: ((a.double() - b).norm() / b.norm()).item()
for name, k, n, psx, parts, dense, pc in (
        ("W13", D, 2 * I, False, lambda e: tuple(torch.cat(t) for t in zip(ck.fp4_parts(f"{pre}{e}.w1.weight"), ck.fp4_parts(f"{pre}{e}.w3.weight"))),
         lambda e: torch.cat([ck.get(f"{pre}{e}.w1.weight"), ck.get(f"{pre}{e}.w3.weight")]).t(), cfg.sparse(D, 2 * I, 4, 4)),
        ("W2", I, D, True, lambda e: ck.fp4_parts(f"{pre}{e}.w2.weight"), lambda e: ck.get(f"{pre}{e}.w2.weight").t(), cfg.sparse(I, D, 8, 4))):
    x = torch.zeros(1, NK if psx else 1, 32, k); x[:, :, :4] = torch.randn(1, x.shape[1], 4, k)
    x = x.bfloat16().float()
    want = torch.stack([x[0, i if psx else 0, :4].double() @ dense(int(e)).double() for i, e in enumerate(ids)])
    X = tt(x, dev, mem=L1)
    wf = upload_fp4(dev, parts, NE)
    for fid in ("LoFi", "HiFi2", "HiFi3"):                          # HiFi3 adds the low bit of x (the weights are exact in all)
        op = NativeGemv(dev, k, n, n4=NK, per_slot_x=psx, fidelity=getattr(ttnn.MathFidelity, fid))
        y = ttnn.to_torch(op(X, wf, idx)).float()[0, :, :4]
        t = time_trace(dev, lambda: op(X, wf, idx), iters=50) * 1e6
        by = NK * (k // 32) * (n // 32) * 576
        res[f"{name}_fp4_{fid}"] = dict(us=t, rel=rel(y, want), GBps=by / t / 1e3)
        print(f"{name} FP4 fused  {fid:5s}: {t:6.1f} us  {by / t / 1e3:5.0f} GB/s packed  rel err {rel(y, want):.5f}", flush=True)
    ttnn.deallocate(wf)
    wb = _upload_experts(dev, dense, NE, ttnn.bfloat8_b)
    f = lambda: ttnn.sparse_matmul(X, wb, sparsity=sp, indices=idx, program_config=pc, is_input_a_sparse=psx, is_input_b_sparse=True,
                                   memory_config=L1, compute_kernel_config=cfg.ck_lofi)
    y = ttnn.to_torch(f()).float().reshape(NK, 32, n)[:, :4]
    t = time_trace(dev, f, iters=50) * 1e6
    by = NK * (k // 32) * (n // 32) * 1088
    res[f"{name}_bfp8"] = dict(us=t, rel=rel(y, want), GBps=by / t / 1e3)
    print(f"{name} bfp8 sparse_matmul         : {t:6.1f} us  {by / t / 1e3:5.0f} GB/s         rel err {rel(y, want):.5f}", flush=True)
    ttnn.deallocate(wb)
save("s21_fp4_gemv.json", res)
ttnn.close_device(dev)
