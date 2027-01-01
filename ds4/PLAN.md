# ds4: DeepSeek-V4.1-Flash-1214 on one p150a — on-chip measurement plan and engine draft

Card: Blackhole p150a (FW 19.18.0, KMD 2.14.0, ttnn 0.85.0, SFPI 8.6.0), 8 DRAM banks, compute grid 11×10,
AICLK 1350 MHz under load. Host link trains at **PCIe Gen2 ×16** (≈5 GB/s H2D measured), so every number here is
**on-chip**: weights and activations are uploaded once outside the timed region, and timed regions are **trace
replays** (no host dispatch, no PCIe traffic).

Checkpoint (subset) on `/mnt/data500/dsv41-1214`: shards 2 (embed), 3/5/6 (layers 0/2/3), 23/24 (layers 20/21),
43 (norm, head). Layers 0 (window only), 2 (ratio-2 KV + indexer source), 3 (ratio-2 consumer), 20 (ratio-1 source,
candidate source), 21 (ratio-1 consumer) cover every attention variant.

## Stages (run in order on the chip)

| # | What | Script | Status |
|---|---|---|---|
| S1 | Fixed cost per device op, eager vs trace | `bench/s1_dispatch.py`, `bench/s1b_matmul_floor.py` | done |
| S2 | Batch-1 GEMV DRAM bandwidth per format and program config | `bench/s2_gemv_bw.py`, `s2b_gemv_sweep.py`, `s2c_tiny_tile.py` | done |
| S3 | Routed experts picked on device (`sparse_matmul` gather), full MoE | `bench/s3_moe.py` | done (stage 4 fix pending) |
| S4 | Every dense op of one layer at real shapes, tuned configs | `engine/layer.py` + `bench/s4_layer.py` | next |
| S5 | Attention: window 128 + top-512 compressed, 64 heads × 512, sink | in S4 | |
| S6 | L1 (SRAM) residency for router / indexer / small weights | | |
| S7 | Real weights: format loss (S7a), one layer on card vs CPU reference (S7b) | `bench/s7a_format_snr.py` | S7a done |
| S8 | One full decode layer traced: per-layer time, t/s for p150a-only placements | | |
| S9 | Kernel optimization on what S4–S8 show is slow (op fusion, custom kernels via `ttnn.generic_op`) | | |

## Results so far

**S1 fixed cost per op** (trace replay, slope over 16→64 ops): **5.2 µs** for an eltwise op, 1.7 µs for a 1-tile
matmul. Eager dispatch from Python is 46–63 µs per op. → The homelab model's p150a step cost (E1 10–22–40 µs,
E2 3–8–20 µs) is pessimistic: plain ttnn trace is already at ≈5 µs without a resident kernel.

**S2 batch-1 GEMV** (`x[1×k] @ W[k×n]`, best 1D-mcast config per shape, GB/s = weight bytes / time):

| Shape | bfp8 | bfp4 | bf16 (DRAM-sharded) |
|---|---:|---:|---:|
| 5120×2304 (expert w1/w3) | 31.1 µs, **403 GB/s** | 25.6 µs, 259 GB/s | 68 µs, 345 GB/s |
| 2304×5120 (expert w2) | 29.9 µs, 411 GB/s | 24.8 µs, 268 GB/s | |
| 5120×4608 (w1‖w3 fused) | 58.1 µs, **431 GB/s (84 %)** | 44.8 µs, 296 GB/s | |

- ttnn's **auto config is 3–4× slower** for GEMV (95 µs for 5120×2304) and the DRAM-sharded config is compute-bound
  with 1 worker per bank; an explicit 1D-mcast config with 18–54 cores is what reaches the DRAM.
- bfp4 stops near 290 GB/s (small 576 B tiles); it saves only ~22 % time over bfp8 but holds 2× the experts.
- Short in0 tiles (16×32) change nothing; 8/4/1-row tiles are refused for bfp8 weights on the mcast path.

**S3 routed MoE on device** (6 of E experts, ids in a device tensor, `sparse_matmul` gather mode, bfp4):
W13 279 µs + act 40 µs + W2 151 µs ≈ **470 µs per layer** (≈ the sum of 6 dense GEMVs; PCC 0.9999).

**S7a format loss on real 1214 weights** (weight SNR):

| | bfp8_b | bfp4_b |
|---|---:|---:|
| routed experts (FP4 e2m1 + e8m0/32) | **exact** (either layout) | 19.1–19.6 dB |
| dense FP8 (wq_a, wq_b, wkv, wo_a, wo_b, shared) | 48.6–49.5 dB | 18.0–18.4 dB |
| gate (bf16) | 42.2 dB | 18.5 dB |

→ FP4 experts are **losslessly** representable in bfp8_b: the card can run the original model bit-exactly at 1.06 B
per weight; bfp4_b (0.56 B) is the lossy option. The homelab docs' BFP4 figure (14.5 dB) is better in reality (19 dB).

## S8 / S9 results (layer 0, real weights, trace replay on the card)

| stage | first draft | after S9 round 1 | change |
|---|---:|---:|---|
| hc_mix (×1) | 819 µs | 167 µs | K-split mixes over 40 cores (rms_norm 260 µs + 495 µs GEMV → ~100 µs) |
| hc_pre + norm | 108 µs | 39 µs | width-sharded rms_norm on 10 cores (84 → 10 µs) |
| attention | 920 µs | 579 µs | wo_a as sparse_matmul over 8 groups (443 → 109 µs) |
| hc_post | 45 µs | 45 µs | |
| moe (routed + shared) | 1040 µs | 1034 µs (bfp8) / 893 µs (bfp4) | exact fp32 top-6 added |
| **layer** | **3809 µs** | **2008 µs (bfp8) / 1865 µs (bfp4)** | |

Accuracy vs the CPU reference (layer 0, bfp8 experts): h_out PCC 0.99959 (rel 0.031), pre_out PCC 0.99999, routed experts identical.
Exact routing: bf16 topk collapsed fp32 scores near the cutoff (10.2494/10.2397/… all → 10.25) and picked 2 of 6 wrong experts.
Fix (`Layer.exact_topk`): subtract the row max, bf16 top-16 candidates, then an fp32 pairwise rank among the candidates. 20/20 random tests plus the real token match.

Left in the layer (S9a profile): W13 sparse_matmul 384 µs, W2 195 µs, wq_b and wo_b 123 µs each, ~62 small ops in MoE routing (topk/gather ~40 µs each).

Next, ranked (some ideas from rlewczuk/ttiom.ds41, a single-p150a V4.1 engine; treat as hints, not verified here):
1. Route on the device inside one trace per token: an expert reader that takes a device index tensor (ttiom, tt-metal deepseek_v3_b1). Removes ~80 µs of gather/topk per layer and the host round trips.
2. Give the expert GEMV the multicast x once, at 2 readers per DRAM bank. ttiom reports 6 experts in ~0.51 ms with an MXFP4 → bfp8 decode kernel, against our 0.58 ms for W13 + W2.
3. Fuse the HC stage into single programs (ttiom: hc total ~316 µs/layer, mixes 40 µs, sinkhorn 11 µs). Check mhc_split_sinkhorn: ttiom says it reads fp32 as TF32. Here comb rel err is 0.0008 vs our reference.
4. Compressed layers (ratio 2 and ratio 1): indexer_score_dsa and topk_large_indices with device-side lengths. ttiom's fork adds kv_len_tensor; check whether 0.85 has it.
