"""S38: the output head as shortlist + exact rescoring. A bfp4 (or bfp8) copy of the head picks K candidates per token, the checkpoint's bf16 rows
of those candidates decide. `time`: times on the card (random weights of the real shape). `real`: how deep the true winner can sit in the copy's
ranking, with the real head and the real final hidden states of the acceptance pass (host + card logits)."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, RESULTS
V, D = 129280, 5120; torch.manual_seed(0); torch.set_num_threads(8); L1, DR, F = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.MathFidelity; mode = sys.argv[1]; res = {}
real = mode == "real"
if real:
    from weights import Checkpoint
    W = Checkpoint().raw("head.weight").t().contiguous(); hid = torch.load(os.path.join(os.environ.get("DS4_TMP", "/mnt/data500/dsv41-accept"), "hidden.pt"))
else:
    W = torch.randn(D, V).mul_(0.02).bfloat16(); hid = torch.randn(64, D)
dev = open_dev(); ck = lambda f: ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=f, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=True)
pc = lambda bw: ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=bw, out_subblock_h=1, out_subblock_w=4, per_core_M=1,
    per_core_N=40, fuse_batch=True, fused_activation=None, mcast_in0=True)
tile = lambda t, dt=ttnn.bfloat16, mem=L1: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
head = lambda x, w, bw, f: ttnn.matmul(x, w, program_config=pc(bw), memory_config=L1, compute_kernel_config=ck(f), dtype=ttnn.bfloat16)
hid = torch.cat([hid, torch.zeros(-len(hid) % 32, D)]) if len(hid) % 32 else hid; n = len(hid)
if real:                                                                # exact winner and runner-up in fp32
    Wf = W.float(); ex = torch.cat([hid[i:i + 128] @ Wf for i in range(0, n, 128)]); win = ex.argmax(-1); del Wf
    am = torch.load(os.path.join(os.environ.get("DS4_TMP", "/mnt/data500/dsv41-accept"), "hidden_argmax.pt")); N = len(am); print("CPU winners agree with the acceptance pass:", int((win[:N] == am).sum()), "of", N, flush=True)
for fmt, nm in ((ttnn.bfloat4_b, "bfp4"), (ttnn.bfloat8_b, "bfp8")):
    w = tile(W, fmt, DR)
    if real:
        rank, miss = [], []
        for i in range(0, n, 32):
            lg = ttnn.to_torch(head(tile(hid[i:i + 32]), w, 4, F.HiFi2)).float(); own = lg.gather(1, win[i:i + 32, None]); rank.append((lg > own).sum(-1)); miss.append(lg.amax(-1) - own[:, 0])
        rank = torch.cat(rank)[:N]; miss = torch.cat(miss)[:N]; gap = ex[:N].topk(2, -1).values; gap = gap[:, 0] - gap[:, 1]
        res[nm] = dict(tokens=N, top1_same=float((rank == 0).float().mean()), worst_rank=int(rank.max()), rank_p99=int(rank.float().quantile(0.99)), worst_logit_deficit=float(miss.max()), median_gap_when_wrong=float(gap[rank > 0].median()) if (rank > 0).any() else None)
        print(nm, res[nm], flush=True)
    else:
        X = tile(torch.cat([hid[:6], torch.zeros(26, D)]))
        for bw, f, fn in ((4, F.LoFi, "LoFi"), (8, F.LoFi, "LoFi"), (4, F.HiFi2, "HiFi2")):
            head(X, w, bw, f); t = time_trace(dev, lambda: head(X, w, bw, f), iters=20) * 1e6; res[f"{nm} block {bw} {fn}"] = t; print(f"head {nm}, block {bw}, {fn}: {t:7.1f} us", flush=True)
    ttnn.deallocate(w)
if not real:                                                            # the exact step: 32 candidate rows of the bf16 head, gathered by index, times x
    rows = ttnn.from_torch(W[:, :8192].t().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR)
    for k in (32, 192):
        ids = ttnn.from_torch((torch.arange(k) * 41 % 8192).view(1, -1).int(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
        ex = lambda: ttnn.matmul(ttnn.reshape(ttnn.embedding(ids, rows, layout=ttnn.TILE_LAYOUT, memory_config=L1), (k, D)), X, transpose_b=True, memory_config=L1, compute_kernel_config=ck(F.HiFi4), dtype=ttnn.float32)
        ex(); t = time_trace(dev, ex, iters=20) * 1e6; res[f"exact rescoring of {k} rows"] = t; print(f"exact rescoring of {k} rows: {t:.1f} us", flush=True)
    one = tile(torch.randn(1, V)); tk = lambda: ttnn.topk(one, 32, dim=-1); 
    try: tk(); t = time_trace(dev, tk, iters=10) * 1e6; res["ttnn.topk 32 of 129280, 1 row"] = t; print(f"ttnn.topk(32) of one row: {t:.1f} us")
    except Exception as e: print("topk failed", str(e)[:200])
save(f"s38_head_{mode}.json", res); ttnn.close_device(dev)
