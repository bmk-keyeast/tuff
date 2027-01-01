"""S2: batch-1 GEMV effective DRAM bandwidth on the p150a.

y[32, n] = x[32, k] @ W[k, n] (row 0 real, tile height 32), W in DRAM. Time per op from trace replay; bandwidth =
weight bytes / time. Configs:
  default     ttnn.matmul, interleaved W, auto config
  dram_shard  W width-sharded over the DRAM banks, x width-sharded in L1, MatmulMultiCoreReuseMultiCastDRAMSharded
Shapes are DeepSeek-V4.1's: expert w1/w3 5120->2304, w2 2304->5120, wq_b 1280->32768, wo_b 8192->5120,
wq_a 5120->1280, LM head 5120->129280.
"""
import math, sys, torch, ttnn
from common import open_dev, time_trace, save, tt

dev = open_dev()
NB = dev.dram_grid_size().x
GRID = dev.compute_with_storage_grid_size()
print("dram banks", NB, "grid", GRID)
BYTES = {ttnn.bfloat16: 2.0, ttnn.bfloat8_b: 1088 / 1024, ttnn.bfloat4_b: 576 / 1024}
FMT = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}


def largest_div(n, cap):
    for c in range(min(cap, n), 0, -1):
        if n % c == 0:
            return c
    return 1


def core_grid(c):
    """c cores as a CoreRangeSet filling rows of the compute grid."""
    gx = GRID.x
    rows, rem = divmod(c, gx)
    ranges = []
    if rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, rows - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows), ttnn.CoreCoord(rem - 1, rows)))
    return ttnn.CoreRangeSet(set(ranges))


def dram_sharded(k, n, dtype, workers=1):
    kt, nt = k // 32, n // 32
    n_pad_t = math.ceil(nt / NB) * NB
    w = torch.randn(k, n_pad_t * 32) * 0.02
    wmem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
        ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NB - 1, 0))}),
                       [k, n_pad_t * 32 // NB], ttnn.ShardOrientation.ROW_MAJOR))
    W = ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=wmem)
    cin = largest_div(kt, GRID.x * GRID.y)
    xmem = ttnn.create_sharded_memory_config((32, k // cin), core_grid(cin), ttnn.ShardStrategy.WIDTH,
                                             use_height_and_width_as_shard_shape=True)
    X = ttnn.from_torch(torch.randn(32, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=xmem)
    cout = NB * workers
    per_core_N = math.ceil(n_pad_t / cout)
    omem = ttnn.create_sharded_memory_config((32, per_core_N * 32), core_grid(cout), ttnn.ShardStrategy.WIDTH,
                                             use_height_and_width_as_shard_shape=True)
    pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=kt // cin, per_core_M=1, per_core_N=per_core_N, num_workers_per_dram_bank=workers)
    ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True)
    op = lambda: ttnn.matmul(X, W, program_config=pc, memory_config=omem, compute_kernel_config=ck)
    return op, k * n_pad_t * 32 * BYTES[dtype], (X, W, w)


def default(k, n, dtype):
    w = torch.randn(k, n) * 0.02
    W = tt(w, dev, dtype=dtype)
    X = tt(torch.randn(32, k), dev, mem=ttnn.L1_MEMORY_CONFIG)
    ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True)
    op = lambda: ttnn.matmul(X, W, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=ck)
    return op, k * n * BYTES[dtype], (X, W, w)


def check(op, keep):
    X, W, w = keep
    y = ttnn.to_torch(op()).float()[:, : w.shape[1]]
    x = ttnn.to_torch(X).float()
    ref = x @ w.float()
    return torch.corrcoef(torch.stack([y.flatten(), ref.flatten()]))[0, 1].item()


shapes = {"expert_w13": (5120, 2304), "expert_w2": (2304, 5120), "wq_a": (5120, 1280), "wq_b": (1280, 32768),
          "wo_b": (8192, 5120), "lm_head": (5120, 129280)}
only = sys.argv[1:] or list(shapes)
res = {}
for name in only:
    k, n = shapes[name]
    for fn_name in ("bf16", "bfp8", "bfp4"):
        dt = FMT[fn_name]
        per_bank = math.ceil(n // 32 / NB)
        ws = [d for d in range(1, 14) if per_bank % d == 0 and NB * d <= GRID.x * GRID.y]
        for cfg in ["default"] + [f"dram_shard_w{d}" for d in ws]:
            if cfg != "default" and name == "lm_head" and fn_name == "bf16":
                continue
            try:
                if cfg == "default":
                    op, nbytes, keep = default(k, n, dt)
                else:
                    op, nbytes, keep = dram_sharded(k, n, dt, workers=int(cfg.rsplit("w", 1)[1]))
                pcc = check(op, keep)
                t = time_trace(dev, lambda: ttnn.deallocate(op()), iters=100)
                bw = nbytes / t / 1e9
                print(f"{name:11s} {fn_name:5s} {cfg:13s} {t*1e6:9.1f} us  {bw:7.1f} GB/s  pcc {pcc:.4f}", flush=True)
                res[f"{name}/{fn_name}/{cfg}"] = {"us": t * 1e6, "GBps": bw, "pcc": pcc, "MB": nbytes / 1e6}
                for tsr in keep[:2]:
                    ttnn.deallocate(tsr)
            except Exception as e:
                msg = str(e).splitlines()[0][:160]
                print(f"{name:11s} {fn_name:5s} {cfg:13s} FAILED: {msg}", flush=True)
                res[f"{name}/{fn_name}/{cfg}"] = {"error": msg}
save("s2_gemv_bw.json" if not sys.argv[1:] else f"s2_gemv_bw_{'_'.join(only)}.json", res)
ttnn.close_device(dev)
