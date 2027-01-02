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
| S3 | Routed experts picked on device (`sparse_matmul` gather), full MoE | `bench/s3_moe.py` | done, now `GateRoute` + FP4 experts (S21, S23) |
| S4 | Every dense op of one layer at real shapes, tuned configs | `engine/layer.py` | done (S12, S13, S22) |
| S5 | Attention: window 128 + top-512 compressed, 64 heads × 512, sink | `bench/s25_attention.py`, `s30`, `s31` | done |
| S6 | L1 (SRAM) residency for router / indexer / small weights | `bench/s15_l1_weights.py`, `s27`, `s29` | done: prefetch only |
| S7 | Real weights: format loss (S7a), one layer on card vs CPU reference (S7b) | `bench/s7a_format_snr.py`, `engine/test_steps.py` | done |
| S8 | One full decode layer traced: per-layer time, t/s for p150a-only placements | `bench/s8_layer_time.py`, `s53_model.py` | done |
| S9 | Kernel optimization on what S4–S8 show is slow (op fusion, custom kernels via `ttnn.generic_op`) | S20–S51, S63–S66 | done |
| – | Split over the homelab's GPUs, their speeds, mixed quantization | | open |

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


## S10–S19 results (2027-01-02, second optimization round)

Layer 0 decode (trace replay, bfp8 experts): 2008 → **1608 µs** with DRAM weights, **1522 µs** with `wq_b` resident in
L1. README.md has the charts, the list of rejected alternatives, the red-team review and the ranked ideas.

| Stage | Script | Result |
|---|---|---|
| S10 routing | `bench/s10_routing.py` | exact chain 216 µs → fp32 `topk` + hi/lo bf16 `embedding` 90 µs (0/200 wrong); `generalized_moe_gate` 9.6 µs but 192/200 wrong (bf16); host routing 582 µs/layer |
| S11 fused MoE | `bench/s11_fused_moe.py` | `unified_routed_expert_moe` (ClampedSiluGlu), 6 of 384 experts: 960 µs (235 GB/s), 0 active 19 µs: rejected for decode |
| S12 expert configs | `bench/s12_expert_sweep.py` | W13 pcn 4 / bw 4: 344 µs (438 GB/s); W2 pcn 8 / bw 4: 181 µs (416 GB/s) |
| S13 dense configs | `bench/s13_dense_sweep.py` | wq_b 117, wo_b 110, sh13 71, sh2 42, wq_a 28, wkv 22.5 µs |
| S14 attention | `bench/s14_attn_alternatives.py` | paged ring 82 → 12 µs; sdpa_decode 52.8 µs vs 37 µs (rejected); HiFi4 stable softmax 4× more accurate at the same time; rope_llama refuses head_dim 512 |
| S15 SRAM weights | `bench/s15_l1_weights.py` | usable L1 139 MiB; width-sharded: wq_b 29 µs (1.5 TB/s), wo_b 54, sh13 37; small GEMVs unchanged |
| S16 HC mix | `bench/s16_hc_mix.py` | K-split with fewer ops 114 → 98 µs; matmul-only variants 172–266 µs (rejected); Sinkhorn needs all 20 iterations |
| S17 rope / reshapes | `bench/s17_rope_reshape.py` | rope as x @ R_p 29 → 16 µs; ROW_MAJOR reshapes no gain |
| S18 MoE small ops | `bench/s18_moe_small.py` | gate direct GEMV 113 → 31 µs; silu fused into multiply 49 → 44 µs |
| S19 multi-token | `bench/s19_multitoken.py` | dense GEMV flat for 1–32 rows; +85 µs per extra expert; MTP estimate 1.5–1.9× |
| Validation | `engine/test_steps.py` | 12 steps across the ring wrap, PCC ≥ 0.9988; expert flips 3/12 = same rate as between the two CPU references |
| FP4 storage | (host check) | 0 % of 16×16 faces exact in bfp4; MXFP4 unpack is Quasar-only. ("Capacity lever only" was wrong: see S20–S21) |


## S20–S28 results (2027-01-02, third round: the five ideas measured; native formats)

Layer 0: 1608 → **885 µs**, with the checkpoint's own FP4 / FP8 weights.

| Stage | Script | Result |
|---|---|---|
| S20 FP4 decode | `bench/s20_fp4_decode.py` | bit-exact on one core; copy + LUT + pack 146 cycles/tile, with SFPLOADMACRO 61 (copy + pack alone 44) |
| S21 FP4 experts | `bench/s21_fp4_gemv.py`, `s21b` profile | 6 experts: W13 344 → 217 µs, W2 177 → 141 µs (HiFi3); error 1.08 / 0.87 % → 0.17 % |
| S22 FP8 dense | `bench/s22_dense_fp8.py` | wq_b 115 → 94, wo_b 111 → 105, wo_a 85, wq_a + wkv in one op 38 µs; bfp8 with a fp32 DEST: same time, a third of the error |
| S23 routing | `bench/s23_route.py` | 14.7 µs for 1 token, 54 µs for 6 (shared experts merged), 0 wrong |
| S24 HC | `bench/s24_hc.py` | coefficients 26 µs (1 token) – 72 µs (8), pre 9, post 10; coefficient error = bf16 rounding |
| S25 attention | `bench/s25_attention.py` | 34 µs (1 token) – 47 µs (8), error 1e-3; one trace over 40 positions |
| S26 multi-token | `bench/s26_multitoken.py` | 884 / 1158 / 1379 / 1558 / 1828 / 2009 µs for 1–6 tokens |
| S27 SRAM | `bench/s27_sram.py` | 0.4–0.9 µs saved per MB; 75 MB does not fit: dropped |
| S28 ties | `bench/s28_ties.py` | gap between 6th and 7th expert < 0.001 in 3 of 12 steps |
| S29 SRAM prefetch | `bench/s29_prefetch.py` | wq_b 32 + 32 pages per idle core during the two HC ops, wo_b 32 during attention: layer 881 → 860 µs, bit-identical; 3 µs to launch each prefetch; host ops' small DRAM tensors must move to L1 first |
| S30 compressed attention | `bench/s30_sparse_attention.py` | window + 512 picked rows 62 µs (1 token), 71 (2), 86 (4); error 1e-3 |
| S31 indexer | `bench/s31_indexer.py` | exact top 512 by distributed counting: 26 / 46 / 75 / 177 µs for 300 / 4K / 32K / 131K keys |
| S32 compressed layer | `bench/s32_compressed_layer.py` | layer 3, real weights: attention 0.40 % from the reference; whole layer 908 → 885 µs (layer 0's experts, timing only) |
| S33 expert cache | `bench/s33_expert_cache.py` | host only, routes of 38 layers: LRU of 6 / 12 / 24 / 48 experts per layer hits 40 / 53 / 65 / 77 %; 2–6 consecutive tokens need 9.6–20.2 experts |
| S34 W2's input | `bench/s34_w2.py` | each core read its own x: 28 of 134 µs. One core per expert multicasts it to that expert's cores: 114 µs, bit-exact |
| S35 draft layer | `bench/s35_draft_layer.py` | mtp.0 in the engine, 5 tokens: 912 / 1054 / 1193 / 1332 µs for 6 / 9 / 12 / 15 distinct experts; main_proj 178 µs |
| S36 output head | `bench/s36_head.py` | bf16 (1.32 GB) 2811 µs, bfp8 1589 µs, argmax 62 µs, markov head 175 µs |
| S37 source layers | `bench/s37_source_layer.py` | compressor + keys + query + top 512: 162 µs, without the KV part 77 µs; cache rows 0.4–0.7 % from the reference |
| S38, S43 head shortlist | `bench/s38_head_shortlist.py`, `s43_head.py` | bfp4 copy ranks, bf16 rows of 32 candidates decide: 1456 µs, same token as the full head for 1257 of 1257 real states |
| S39 multi-token, compressed | `bench/s39_multitoken_compressed.py` | 887 / 1120 / 1296 / 1409 / 1607 µs for 1–5 tokens with realistic expert counts |
| S40 speculation | `bench/s40_speculation.py` | estimate from measured parts, after S51: 1.53× with 3 drafts, 1.67× when the confidence decides (code 2.20×, English prose 1.36×, Korean 1.38×) |
| S41 engram | `bench/s41_engram.py` | 520 µs, 0.2–0.3 % from the reference formula with real rows; its first run exposed S42 |
| S42 FP8 range | `bench/s42_fp8_range.py` | outputs above 2^16 × scale overflowed fp32 (16 for wq_a); inputs now carry 2^-16, ordinary outputs bit-identical |
| S44 chain | `bench/s44_chain.py` | layers 2 → 3 with their own experts in one trace, 4 positions: same experts 8 of 8, error 0.004–0.012, appended cache row 0.005; 1989 µs |
| S45 head kernel | `bench/s43_head.py` | the bfp4 copy through the native GEMV, best tokens picked while it streams, 256 candidates: 1456 → 1007 µs, 5 tokens 1565 → 1042; 1257 of 1257 tokens right |
| S46 engram, several tokens | `bench/s41_engram.py` | 522 µs for 1–8 tokens: the matrix is read once |
| S47 op profile | `bench/s47_native_ops.py` | 43 dispatches in a layer; the small ones between the products cost ~200 µs |
| S48 small ops fused | `bench/s48_fused_small.py` | gate + routing 47 → 32 µs, activation 42 → 16, expert sum + hc_post 22 → 12; for 5 tokens 82 → 50, 83 → 31, 39 → 24 |
| S49 pages in flight | `bench/s49_inflight.py` | 2 instead of 4 for the experts: W13 253 → 240 µs, with 18 experts 628 → 586 and W2 328 → 304. Dense matrices keep 4 |
| S50 norms | `bench/s50_norm.py` | one op for hc_pre + norm (23 → 17 µs) and for both q and kv (28 → 16), errors halved or better |
| S51 draft head | `bench/s51_draft_head.py` | five drafts 2475 → 1365 µs with a bfp4 head and a bfp8 Markov matrix; 87 % the same drafts as exact heads, ≤ 0.5 % fewer tokens per step |
| | | After S45–S51: layer 0 837 → 763 µs, 4 tokens 1504 → 1345, compressed layer 887 → 815, chain of S44 1989 → 1849. After S65: 751, 1336, 800 |
| S52 expert pool | `bench/s52_pool.py` | 8 of 8 experts reach their slots unchanged, also after an eviction; routing through the expert → slot table gives the same slots, experts and weights, 8 of 8 |
| S53 whole model | `bench/s53_model.py` | 40 layers, engram, head on one card, 12 tokens of a Korean text, 1201 experts: 12 of 12 next tokens as the reference with activation quantization; 35.6 ms per token on the card, 38.5 with the host's part (the sum of the parts was 35.5). After S65: 35.1 and 37.3, same tokens |
| S54 ties | `bench/s54_ties.py` | every layer on the reference's input: error 0.35 %, at most 0.93 %; other experts in 6 of 480 cases, scores ≤ 0.0006 apart. So the steps in the free run's error are ties, not a fault of a layer |
| Generation | `generate.py` | `대한민국의 수도는` → `서울특별시이다. 대한민국 헌법`, the card alone, greedy, 196 experts replaced on the way; 10–29 s per new token from the hard disk |
| | | The same from an SSD cache of packed experts (`DS4_PACKED`): 0.9–2.4 s per new token. Code text, 8 tokens: 8 of 8 next tokens as `ideal`, 7 of 8 as `aq` |
| S55 source layers, several tokens | `bench/s55_multi_source.py` | 4 tokens per step, 1–4 of them kept, junk in the rejected ones: same quality as one at a time, earlier cache rows untouched; 165 µs for 1 token, 266 for 4. 4 is the limit: the Indexer keeps one DEST register per token |
| S56 whole model, 4 tokens per step | `bench/s56_multi_model.py` | 40 layers, 12 tokens of the Korean text in steps that keep 3, 4, 1, 2, 2: 12 of 12 next tokens as `aq`, 11 of 12 as `ideal`, like one token at a time; 49.8 ms per step for the traces, 55–61 with the host's part. A repeated step gives the same tokens |
| S57 draft layers on the card | `bench/s57_draft.py`, `ref_draft.py` | the three draft layers, `main_proj` and the head in one trace: 4.4–4.6 ms for 5 drafts. Error 0.6–0.7 % (median) against the reference without activation quantization. Right drafts of 3, 55 passes: code 2.04 (reference 2.04), Korean 0.80 (0.89) |
| S58 parts of a step | `bench/s58_step_parts.py` | 4 tokens, 12.9 distinct experts per layer: 40 layers 50.3 ms, head 1.1, host 4–5. Free places of a step used to pick experts of their own: 1 token took 54.0 ms and 11.5 experts per layer. The router now skips them: 43 / 48 / 53 / 57 ms for 1 / 2 / 3 / 4 tokens. Then the host: the check for missing experts as one array operation, one input tensor instead of three: 41.2 / 46.1 / 50.9 / 53.8 ms |
| S59 speed in the engine | `bench/s59_speed_in_engine.py` | S58's step times with the acceptance of 1257 tokens, drafts by confidence: 43.8 tok/s, 1.63× of the 26.8 without drafts (always 3: 42.9). Before S65: 43.5; the estimate from single parts (S40) was 1.67× |
| S60 slices | `bench/s60_partial_rows.py` | what the homelab needs: a share of a dense matrix's rows. Time does not fall with the bytes when the input is wide: 1/16 of wo_b (6 % of the bytes) still takes 37 of 98 µs, because one core makes a whole output tile and most cores idle |
| S61 a program that stays on the card | `bench/s61_stay.py` | multicast of 10 KB to 99 cores and a piece back from each: 2.05 µs (64 B: 1.92), no dispatch. Host → card → 99 cores → host, 10 KB each way, over sockets from Python: 16, 21 and 31 µs (medians of three runs, the host's clock varies; the third after a fix: the kernel left the PCIe routing set, see README red-team 13); copy + trace + read: 53 and 85. No weights are read in this test |
| S62 PCIe and the host's software | `bench/s62_pcie.py` | the card reads host memory in 1.3 µs + bytes at 6.3 GB/s (Gen2 x16, one read at a time). Of a 16–23 µs round trip 14–20 are inside the two socket calls on the host |
| S63 cores that share an output tile | `bench/s63_parts.py` | alone hardly better (wo_b 1/16: 37 → 34 µs); S64 (`s64_floor.py`): the floor is the input's multicast, 13 of 34 µs |
| S65 multicast size | `bench/s65_xchunk.py` | 24–32 tiles of x at once instead of 8: same bits, up to 30 % off small products, nothing lost on whole matrices; now the default |
| S66 slices again | `bench/s66_slices.py` | both together: wo_b 1/4 46 → 33 µs, 1/8 41 → 25, 1/16 37 → 22; w13 1/8 26 → 16; one FP4 expert W13 57 → 50, W2 41 → 38. Whole model after it (S56, S58): same tokens, 41.1 / 45.7 / 50.2 / 53.4 ms for 1–4 tokens (before 41.2 / 46.1 / 50.9 / 53.8) |
| Homelab (*estimate*) | | another session's simulation with S66's table: 42 / 61 tok/s (without / with drafts) with first engines on the other GPUs, 58 / 75 with resident kernels, 74 / 95 with every planned optimization. README: what is assumed |
| Session | `engine/session.py`, `bench/test_session.py` | prefill, drafts, stop tokens, caches kept over turns, sampling without changing the distribution: 9000 random turns against a stand-in model, 0 wrong |
| Server | `server.py`, `bench/test_server.py` | OpenAI-compatible HTTP over the session; HTTP side tested with a stand-in engine, 11 of 11. On the card: two chat turns answered right, 17 of 29 prompt tokens of the second reused |
| Draft acceptance | `accept.py` | DSpark (3 small layers, 5 tokens per pass), 4 texts × 320 tokens: 72 / 71 / 76 / 81 / 84 % for drafts 1–5, 2.63 tokens per step with 3 drafts |

Traps met on the way: FP4 −0 must become +0 (bfp −0 unpacks to −inf); `Force_shared_exp` makes the unpacker skip the exponent
section; the softmax inside the comb coefficients needs its `+eps` (1e-6 entries grow to 1e-2); never edit a kernel source while
another process may still compile it (the mixed versions hang the card: `tt-smi -r 0`); never multicast to the sender alone (the whole PC
froze during the first run of such a kernel): one receiver gets a plain write. On NoC 1 (writer kernels) a multicast rectangle runs from its high corner
to its low one. NoC writes need source and destination equal mod 16. Keep one tile shape per unpacker, or reconfigure it in full. `ttnn.from_torch` hangs on a row-major tensor that is mapped from a file:
clone it. Repeating a step must not hand over the source layers' state again (`again=True`). A small interleaved L1 tensor costs a page on every core, so scratch buffers that exist once per layer fill the SRAM long before their size does.
