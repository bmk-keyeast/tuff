"""S36: the output head (129280 x 5120, bf16 in the checkpoint: 1.32 GB) and the greedy pick, for 1 and 6 tokens; and the draft's markov head
(129280 x 256). Random weights of the real shape and format, checked against the CPU product."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.dirname(__file__))
from common import open_dev, time_trace, save
V = 129280; torch.manual_seed(0); torch.set_num_threads(8); dev = open_dev(); L1 = ttnn.L1_MEMORY_CONFIG; res = {}; F = ttnn.MathFidelity
ck = lambda f, fp32: ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=f, math_approx_mode=True, fp32_dest_acc_en=fp32, packer_l1_acc=True)
def pc(bw, pcn=40): return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=bw, out_subblock_h=1,
    out_subblock_w=4, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
def run(name, fn, want=None, iters=20):
    try:
        y = fn(); e = {} if want is None else dict(rel=float((ttnn.to_torch(y).float()[:6] - want).norm() / want.norm()), argmax_same=int((ttnn.to_torch(y).float()[:6].argmax(-1) == want.argmax(-1)).sum()))
        t = time_trace(dev, fn, iters=iters) * 1e6; res[name] = dict(us=t, **e); print(f"{name:46s} {t:8.1f} us  {e}", flush=True); return y
    except Exception as x: res[name] = dict(error=str(x).strip().splitlines()[0][:160]); print(name, "FAILED", str(x)[:300].replace("\n", " "), flush=True)
W = torch.randn(5120, V).mul_(0.02).bfloat16(); x = torch.zeros(32, 5120); x[:6] = torch.randn(6, 5120); want = x[:6] @ W.float()
X = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1); y = None
for fmt, nm in ((ttnn.bfloat16, "bf16"), (ttnn.bfloat8_b, "bfp8")):
    w = ttnn.from_torch(W, dtype=fmt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for bw, f, fn in ((4, F.HiFi2, "HiFi2"), (4, F.HiFi4, "HiFi4"), (2, F.HiFi2, "HiFi2")) if nm == "bf16" else ((4, F.HiFi2, "HiFi2"),):
        y = run(f"head {nm}, block {bw}, {fn}", lambda: ttnn.matmul(X, w, program_config=pc(bw), memory_config=L1, compute_kernel_config=ck(f, True), dtype=ttnn.bfloat16), want) or y
    ttnn.deallocate(w)
run("argmax of 32 rows (untilize + multicore argmax)", lambda: ttnn.argmax(ttnn.untilize(y, use_multicore=True, memory_config=L1), dim=-1, keepdim=True))
one = ttnn.slice(y, (0, 0), (1, V)); run("argmax of 1 row", lambda: ttnn.argmax(ttnn.untilize(one, use_multicore=True, memory_config=L1), dim=-1, keepdim=True))
Wm = torch.randn(256, V).mul_(0.02).bfloat16(); wm = ttnn.from_torch(Wm, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
xm = torch.zeros(32, 256); xm[:6] = torch.randn(6, 256); XM = ttnn.from_torch(xm, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
run("markov head (256 -> vocabulary)", lambda: ttnn.matmul(XM, wm, program_config=pc(4), memory_config=L1, compute_kernel_config=ck(F.HiFi2, True), dtype=ttnn.bfloat16), xm[:6] @ Wm.float())
save("s36_head.json", res); ttnn.close_device(dev)
