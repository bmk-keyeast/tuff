# ds4: DeepSeek-V4.1-Flash-1214 decode on one Tenstorrent Blackhole p150a

Measurements and an engine for the decode step of **DeepSeek-V4.1-Flash-1214** on a single **p150a** card. The weights
stay in the checkpoint's own formats (FP4 experts, FP8 dense, bf16 head) and are multiplied as they are. The full model
(~510 GB) does not fit on one card (32 GB), but the experts a short text uses do: **all 40 layers and the head run on one card, on real tokens**
([The whole model on one card](#the-whole-model-on-one-card)). As one of
several cards it takes slices of a layer: [A slice of the model](#a-slice-of-the-model-the-card-in-a-larger-machine).

All times were measured **on the card by trace replay** (`begin_trace_capture` / `execute_trace`): no PCIe traffic and no
Python dispatch inside the timed region. Numbers marked *estimate* are calculated from measured parts.

![layer time](docs/layer_time.png)

## Headline

| | |
|---|---|
| Window layer (layer 0, real weights) | **0.75 ms** with the original FP4 / FP8 weights (tuned ttnn ops with bfp8 copies: 1.61 ms; first draft: 3.81 ms) |
| Compressed-attention layer (38 of 40), 512 picked rows | **0.80 ms**; layers 2 → 3 chained with their own experts match the reference (error 0.4–0.6 %) |
| Output head, same token as the full bf16 head | **1.01 ms** instead of 2.87 (1257 of 1257 real hidden states agree) |
| **Whole model, one token (measured)**, its experts on the card | **35.1 ms** = 28.5 tokens/s, 37.3 ms = 26.8 tokens/s with the host's part; the sum of the separately measured parts says 34.9 |
| Whole model against DeepSeek's `model.py` | 12 of 12 next tokens the same as the checkpoint as it is meant to run; every layer on its own within 0.35 % (worst 0.93 %) |
| Weights on the card per layer | experts 576 B per tile instead of 1088 (**1.89× more experts per GB**), dense 1024 instead of 1088 |
| Weight exactness | FP4: bit-exact. FP8: 122–161 dB (0–0.04 % of the values, the smallest ones, lose their last bits) |
| Error of a weight product | 0.17 %, down from 0.8–1.9 % with bfp8 copies |
| Against DeepSeek's `model.py` on the CPU, 12 consecutive steps | relative error 0.004–0.008 when the experts agree; 11 of 12 steps pick the same 6 experts, the other is a tie (below) |
| 2 / 3 / 4 / 5 tokens in one step (compressed layer) | 0.99 / 1.15 / 1.25 / 1.42 ms |
| **Speculative decoding in the whole model** | 4 tokens per step in **53.4 ms**, drafts 5.8 ms, both measured with the host's part. With the draft acceptance of 1257 tokens that is **43.8 tokens/s**, 1.63× (*estimate*): code 56.3, English prose 37.5, Korean 37.1 |
| A program that stays on the card | input to 99 cores and a piece back from each in **2.05 µs**, without weights |
| One trace for every position | yes: the position is a device tensor (checked over 40 consecutive positions) |

![model parts](docs/model_parts.png)

![native formats](docs/native_formats.png)

## How it works

Everything below is a `ttnn.generic_op` with the kernels in `kernels/`; no tt-metal rebuild is needed.

### Multiplying FP4 and FP8 directly (`engine/native_ops.py`, `kernels/native_gemv_*`)

- **FP4 (e2m1).** Blackhole cannot unpack it. The codes are unpacked as if they were bfp4 with a forced exponent, which
  gives ±code. One SFPU table lookup turns code 0..7 into 0, 0.5, 1, 1.5, 2, 3, 4, 6.
  - With `SFPLOADMACRO` this costs one instruction per 32 values: 61 cycles per tile with the copy and the pack, of
    which 44 are the copy and the pack (a plain SFPU loop: 146).
  - The packer writes bfp8 into L1. A data-movement core then replaces the tile's 64 exponent bytes by precomputed ones,
    which applies the checkpoint's scales without arithmetic. The tiles keep the checkpoint's orientation, so a bfp8
    exponent group always lies inside one scale group: nothing is rounded.
- **FP8 (e4m3).** The unpacker reads it, but ttnn 0.85 refuses it as a matmul input.
  - It enters the multiplier with a 5-bit exponent while x has an 8-bit one, so every product comes out times exactly
    2^112. One SFPU multiply per output tile removes that, together with the matrix's scale.
  - That factor leaves little room below fp32's limit: an output above 2^16 × the matrix's scale (16 for layer 0's `wq_a`) came out
    clipped or infinite. All inputs of FP8 products therefore carry 2^-16, folded into the norms, the router weights and the previous op's
    scale. Ordinary results are bit-identical, large ones are now right (S42), cost 3 µs per layer.
  - The checkpoint's per-block scales are at most 2^4 apart within a matrix, so one scale per matrix is enough.
- **Why low precision formats are exact here.** In its fastest mode the multiplier uses 5 significant bits of a weight.
  FP4 has 2 and e4m3 has 4, so they fit; bfp8 has 7 and is cut. That is where the bfp8 path's larger error came from.
  HiFi3 (+2 % time) also keeps the last bit of x and cuts the error from 0.44 % to 0.17 %.
- **The format is chosen per slot**, so six FP4 experts and the FP8 shared expert run in one op. A mixed-quantization model
  (EXL-style, different bits per layer or expert) needs only another slot type: any 8-level code works by changing the
  table.

### Feeding the cores

- **The input x** goes to all cores by multicast, 24–32 tiles at a time (8 until S65). Same bits, nothing lost on whole matrices, up to 30 % off small ones: a flag
  and a wait per piece were the floor of a small product.
- **Few output rows** (`parts`, S63): normally one core makes a whole output tile, so a matrix with 10 tile rows would leave 100 cores idle. Then up to 8 cores
  share a tile, each multiplies a part of x, and the first one adds the partial sums in fp32. An option for slices: every matrix of the one-card engine has enough output tiles, so the engine
  does not use it.

### The other fused ops

| Op | Cores | Time | Replaces |
|---|---:|---:|---|
| `GateRoute`: router product, sqrt(softplus), exact fp32 top-6, weights, expert list | 13 | 32 µs (50 for 5 tokens) | 47 µs (82) with the top-6 alone fused |
| `Act`: silu, clamps and expert weights between W13 and W2, one SFPU pass | 110 | 16 µs (31 for 5 tokens) | six ttnn ops, 42 µs (83) |
| `Norm`: RMS norm with the HC mix in front, or q and kv together | 81 / 57 | 17 / 16 µs, error 0.2 % | 23 / 28 µs, error 0.3–0.8 % |
| `HcMix`: hyper-connection mixes, sigmoids, 20 Sinkhorn iterations inside SFPU registers | 33 | 26 µs | 149 µs |
| `HcWide`: `hc_post` with the sum over the experts | 40 | 12 µs (24 for 5 tokens) | 22 µs (39) as two ops |
| `WindowAttention`: rope, KV ring, mask, softmax with sink, inverse rope | 4 per token | 35 µs | ~85 µs |
| the same + 512 rows of the compressed KV cache | 20 per token | 62 µs | |
| `Indexer`: scores over all compressed keys, exact top 512 | 110 | 46 µs (4K keys), 177 µs (131K) | |
| `Source`: compressor, index keys, cache append, index query | | 162 µs (4 layers), 77 µs (4 more) | |
| `Engram`: n-gram memory of layers 1 and 14 | | 522 µs for 1 to 8 tokens alike, 331 of it a 157 MB product | |
| `Head`: 4-bit copy ranks while it streams, exact bf16 rows of the best 256 | 110 | 1007 µs (5 tokens: 1042) | 2873 µs |
| `DraftHead`: five drafts in a row with the Markov correction | 110 | 1365 µs | 2475 µs |

- `WindowAttention` builds the rope rotation and the window mask from a position tensor on the card.
- The KV ring has more slots than the window (160) when a step holds several tokens. A draft then never overwrites a row that an
  earlier token still needs, and a rejected draft is simply written over.

![stages](docs/stages.png)

## The five ideas of the last round, measured

1. **Several tokens per step (speculative decoding): worth it, 1.63× on average (estimate, S59).** The checkpoint's draft head is **DSpark**: 3 small layers
   (128 experts, top-3) that draft 5 tokens in one pass.
   - *Step cost* (measured): a compressed layer takes 1.24 / 1.44 / 1.57 / 1.77× one token's time for 2 / 3 / 4 / 5 tokens.
   - *Acceptance* (measured with the whole model on the CPU, 4 texts × 320 tokens, greedy): the first draft is right 72 % of the time, and
     later ones 71–84 % once all before them were. A step with 3 drafts yields 2.63 tokens (code 3.38, English prose 2.27, Korean 2.16).
   - *Draft cost*: 4.8 ms per pass (three layers of about 1.1 ms, the heads 1.4 ms; all measured), 14 % of a plain step.
   - *How many drafts*: DSpark's confidence head is well calibrated (drafts it calls 0.38 / 0.62 / 0.86 sure are right 33 / 64 / 91 % of the time). Checking
     as many drafts as pay off at that confidence gave 1.67× against 1.53× with a fixed 3 (S40, before the engine could do it), at no cost in the output. (Where the text left the greedy
     path, the outcome is unknown and counts as its confidence, in both numbers.)

   ![multi-token](docs/multitoken.png)
2. **Fused custom kernels: done, −570 µs per layer** (1322 → 751, prefetch, S49 and S65 included). It is the biggest win of these rounds.
3. **SRAM: weak as a store, useful as a prefetch buffer.**
   - *Resident weights* (interleaved pages): 0.4–0.9 µs saved per MB, and 75 MB no longer fits next to the op buffers.
   - *Prefetch* (S29, **in the engine**): while the HC and attention ops run on a few cores, the idle cores copy the next dense matrix's first
     pages into their own L1. Layer 885 → **861 µs**, identical output. It only works once the host op's own small tensors are in L1
     too: otherwise their DRAM reads queue behind the prefetch and everything gained is lost.
   - *Expert cache* (S33, hit rates from the real routes of 38 layers, no kernel built): 6 experts per layer (120 MB) would hit 40 %, 24 would
     hit 65 %. Neighbouring tokens share 2.4 of 6 experts (this README used to say 1–2). 120 MB is the whole SRAM, so it could only help a card that
     holds a single layer.
4. **FP4 direct decode: a capacity *and* a speed win.** The previous README called it a capacity lever only. That was wrong:
   six experts take 330 µs instead of 521.
5. **Device-side positions: done, free.** One trace serves every position.

### Measured and rejected

- **Prefetching the shared expert into SRAM** during the gate (S49 round): the product gains 2 µs, the ops that carry the copy lose 19. Only the 16 cores that
  work on that expert finish earlier.
- **Sharing output tiles between cores alone** (S63): 37 → 34 µs for the smallest slice of wo_b. Only together with larger multicasts is it worth it (22 µs).
- **Draft candidates from the base logits alone**: DSpark's Markov correction is large, 256 candidates hold the right draft in only 56 % of the cases.
- **Sharing the gate's input by multicast**: 45 µs instead of 32. The product then waits for all of x.
- **Host-side routing** (read the logits, top-6 on the CPU, write the ids back): 582 µs per layer, against 16 µs in
  one trace. Even a program that stays on the card needs 12–31 µs for one round trip to a Python host (S61).
- **`generalized_moe_gate`** (9.6 µs, one op): it selects in bf16 and picked a wrong expert set for 192 of 200 hard
  cases. A hybrid would need a `gather` (40 µs), which costs the saving.
- **`unified_routed_expert_moe`** with V4's `ClampedSiluGlu` activation, used for decode: 960 µs for 6 experts
  (235 GB/s; it runs the experts one after another), against ~525 µs for two `sparse_matmul` calls. It is also less
  accurate (bf16 DEST).
- **`scaled_dot_product_attention_decode`** with an attention sink: 52.8 µs, against 37.2 µs for matmul + softmax +
  matmul (but 2.6× more accurate than the old default softmax).
- **`rotary_embedding_llama`**: it refuses head_dim 512 (the limit is 256).
- **HC mixes as matmuls only** (no flattening of H): 172–266 µs, against 98 µs. K=5120 with N=96 uses 3 cores.
- **Fewer Sinkhorn iterations**: 10 iterations save 19 µs, but the comb matrix moves by up to 0.14 because it has
  not converged.
- **Routing through ROW_MAJOR** to avoid tile reshapes: the same or slower.
- **Storing the FP4 experts as bfp4_b**, or as bfp4/bfp8 mixed per face (the deepseek_v3_b1 "compressed" matmul):
  0 % of 16×16 faces are exact in bfp4. A face almost always holds a 4 or 6 next to a 0.5 or 1.5.
  Blackhole's unpacker has no MXFP4 format (a Quasar feature); the fused op below decodes FP4 itself.

![alternatives](docs/alternatives.png)

Measured in this round and dropped:

- **Several senders for the x multicast** (3–12 instead of 1): slower, 127 → 152–163 µs for W2.
- **A sliding window of DRAM reads** with transaction ids instead of batches of 4 pages: no gain (131 → 136 µs).
- **Rotating the pages over the DRAM banks**: no gain beyond noise.
- **Reading the head in bf16**: 2.81 ms for 1.32 GB. A bfp8 copy takes 1.59 ms but names another token in 1 of 1257 cases, a bfp4 copy in 3.4 %.
  The shortlist keeps the bf16 answer: the true winner was never below rank 4 of the bfp4 copy, and 32 candidates are rescored.
- **Every core reading its own x for W2** (the engine until this round): 134 µs for 6 experts. One core per expert now multicasts it: 114 µs.
- **ttnn's own matmul config for `weights_proj`**: 119 µs, 16 with an explicit one.

## Red-team review

1. **The whole model has run on short texts only**: 12 tokens against the reference, positions below 20. The longer contexts are tested per layer (ring wrap,
   512 picked rows out of many, one trace for 40 positions), not through all 40 layers. One card holds the experts of about 12 tokens of a text, so the speed
   above needs about 16 cards to last; transfers between cards, and the host's lookups in the two 100 GB engram tables, are not in it.
2. **Expert flips.** With HiFi3, 1 of 12 steps picks a different 6th expert (329 instead of 38). The two scores are 10.2037 and
   10.2030 on the card. Three of the 12 steps have such a tie (gap below 0.001, `bench/s28_ties.py`). An earlier run with
   *less* precise arithmetic matched 12 of 12, which was luck. The two CPU references, with and without FP8 activations,
   disagree with each other on 3 of 12 steps.
3. **Activations are bf16, not FP8.** `model.py` quantizes GEMM inputs to FP8; the card does not. The reference used here has
   that quantization switched off.
4. **"Lossless" has one footnote**: the FP8 scale change above. Scaling per output column would shrink it further; not done.
5. **The multi-token step was checked on one stretch of 12 tokens.** Its cost depends on how many experts neighbouring tokens
   share: 10–11 distinct ones for 2 tokens, 23–26 for 6.
6. **Weight-streaming floor** (*estimate*): 281 MB per layer at 440 GB/s is ~640 µs. 751 µs is 85 % of that bandwidth, so the next
   gains are in bytes (fewer bits) or tokens per read, not in op count.
7. **The overflow above was in the engine for two rounds.** The 12 test steps contain no large activation, so they could not show it; real engram
   rows did. Twelve good steps are not proof for a whole model.
8. **The acceptance rates come from 1257 tokens of four texts**, late drafts from as few as 9 samples in one text. The speed-up assumes greedy decoding.
9. **The indexer's FP4 activation quantization is not emulated.** 2–3 of 512 picked rows differ from the reference, all within 0.07 % of the score
   range of the cut.
10. **The head's shortlist is proven by test, not by bound**: 1257 of 1257 agree. `margin` says how many standard deviations of the copy's error the best
    token left out would need to win; it was below 6 in 6 of the 1257 cases (lowest 3.9), where a caller that wants certainty should read the full head.
11. **A kernel of this project probably froze the whole PC once**: a multicast whose only receiver was its sender. The header warns about it. The kernel
    that replaced it never does that.
12. **The slices below use random weights** and were traced op after op. The product is checked against the exact result (error 0.2 %), but no program that stays on the card
    has multiplied with real weights yet, and the homelab figures rest on assumed speeds of four other GPUs.
13. **S61's first kernel left the PCIe routing set** after writing to the host, so from the second round on its on-chip multicast could go astray; the test
    did not check the data. The IOMMU logged no fault. Fixed (`noc_async_write_clear_pcie_state`), the data is now checked every round, the times stayed the same.

## The whole model on one card

`engine/card_model.py` holds everything but the routed experts all the time: 40 layers, two engram lookups, the compressed KV caches with their indexers, the
final norm and the head (9 GB). The experts live in a pool of about 1210 slots (`engine/expert_pool.py`). The routing kernel looks up each expert's slot; if
the expert is not there, it says so, the host loads it in place of the one unused for the longest time, and only that layer runs again.

Measured with the first 12 tokens of a Korean text (`bench/s53_model.py`), which use 1201 experts:

| | |
|---|---|
| Next token | 12 of 12 as DeepSeek's `model.py` with its activation quantization (`aq`), 11 of 12 as the same code without it (`ideal`). Those two disagree on that token too |
| Each layer on the reference's input | error 0.35 % (median), 0.93 % at worst where the experts agree |
| Experts that differ there | in 6 of 480 cases, always one of six, always a tie: the two scores are at most 0.0006 apart |
| Free run, error after 40 layers | 0.7–8 %. It grows in steps, where such a tie falls the other way; `aq` differs from `ideal` by 0.9–11 % in the same place |
| Experts that differ in the free run | 54 of 480; between `aq` and `ideal` it is 120 of 480 |
| Time per token on the card | 35.1 ms, 40 layer traces and the head in a row, every expert already there |
| With the host's part (inputs, token, experts picked) | 37.3 ms, 36.3–37.3 over the 12 tokens |

`generate.py` lets the card continue a text by itself (greedy). Prompt `대한민국의 수도는` ("The capital of South Korea is"); the card wrote the rest:

> 대한민국의 수도는 **서울특별시이다. 대한민국 헌법**    ("... is Seoul Special City. The Constitution of South Korea")

That took 1406 expert loads and 196 replacements over 18 steps, 10–29 s for each new token, nearly all of it reading experts from a hard disk. With the packed
experts already on a SATA SSD array (`DS4_PACKED`), the same run needs 0.9–2.4 s per new token.

The first 8 tokens of a code text give the same picture: 8 of 8 next tokens as `ideal`, 7 of 8 as `aq`.

A text whose experts are all there runs at card speed. A new one does not: each token brings 24–240 experts the card has not seen, 19 MB each, at the speed of the disk.

### Several tokens per step

`engine/draft.py` runs DSpark's three draft layers after each step of the model, and the next step checks up to three of their drafts along with its own token.
The draft layers read what enters layers 37–39, as in `model.py`. DSpark's own confidence decides how many drafts are worth the time. Measured on the card,
every expert already there:

| | |
|---|---|
| Step with 1 / 2 / 3 / 4 tokens | 41.1 / 45.7 / 50.2 / 53.4 ms, host included (6.0 / 8.6 / 11.1 / 12.9 distinct experts per layer) |
| Draft pass | 4.3 ms on the card, 5.8 with the host's part |
| 4 tokens per step against the reference | the same 12 of 12 (`aq`) and 11 of 12 (`ideal`) as one token at a time; rejected tokens leave no trace |
| Draft layers against the reference | error 0.6–0.7 %; right drafts of 3: 2.04 on code (reference 2.04), 0.80 on Korean prose (reference 0.89), 55 passes each |
| Generated text | the same as one token at a time (Korean, 9 tokens) |
| Speed of that text | 38.4 tok/s in 4 steps; an earlier run of 23 tokens with always three drafts: 28.6 tok/s. Too short for an average |
| Average (*estimate*: these times with `accept.py`'s rates, 1257 tokens, `bench/s59_speed_in_engine.py`) | 43.8 tok/s against 26.8 without drafts: code 56.3, English markdown 43.2, English prose 37.5, Korean prose 37.1 |

These rates hold for steps that find every expert on the card. A new text does not: see above.

### Server

`server.py` speaks the OpenAI protocol (`/v1/chat/completions`, streamed or not, `/v1/completions`), one request at a time. The caches stay on the card, so the next turn of a chat
pays for the added tokens alone. Context: 2048 tokens. No tools, no images. First real chat, every expert from the hard disk: 16 prompt tokens and a 2-token answer took 476 s and 2053
expert loads, the next question (17 of 29 tokens reused) 196 s.

## A slice of the model: the card in a larger machine

The model does not fit on one card, so the card will share each layer with other GPUs: some rows of the dense matrices, some of the experts. Measured (`bench/s66_slices.py`),
µs, in brackets before S63/S65:

| Dense matrix (FP8) | MB | all rows | 1/2 | 1/4 | 1/8 | 1/16 |
|---|---:|---:|---:|---:|---:|---:|
| wq_b (1280 inputs) | 41.9 | 87.8 | 48.3 | 27.2 | 14.8 | 10.3 |
| wo_b (8192) | 41.9 | 97.7 | 56.2 | 32.9 (46.2) | 25.4 (41.1) | 21.7 (36.7) |
| shared w13 (5120) | 23.6 | 56.2 | 34.2 | 20.5 (29.0) | 16.4 (25.8) | 15.8 (23.6) |
| shared w2 (2304) | 11.8 | 28.5 | 16.0 | 12.0 (14.4) | 10.5 (12.9) | 10.4 (12.1) |
| wq_a + wkv (5120) | 9.2 | 29.8 (32.0) | 19.1 (28.0) | 16.2 (25.2) | 15.7 (23.7) | 15.6 (21.5) |

| Experts of one layer at once (FP4) | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| W13 | 50.1 | 78.7 | 134.6 | 256.5 | 469.7 |
| W2 | 37.5 | 49.0 | 79.0 | 137.7 | 248.6 |

- **Slices below 1/8 hardly pay when the input is wide** (wo_b, shared w13, wq_a + wkv): the time stops falling at 15–22 µs, the cost of bringing x to the cores. wq_b, with 1280 inputs, still gains.
- **Experts are cheaper in groups**: 88 µs for one, 49 each for eight.
- **Talking to the host** (`s61_stay.py`, `s62_pcie.py`): the card's own part of a stage is 2.05 µs. The card reads host memory in 1.3 µs plus the bytes at 6.3 GB/s (Gen2 x16;
  a faster link changes only the second part). A round trip with 10 KB each way took 16, 21 and 31 µs in three runs, most of it in ttnn's socket calls from Python; every core's piece is checked. Copy, trace and read, the way the engine
  works today, took 53 and 85 µs.

**What this means for the homelab** (*estimate*, simulated with the routes of 12 real texts; only the p150a's figures are measured, those of the V100, MI50, 4060 Ti and 2080 Super are assumptions):

| Engine on the other GPUs | without drafts | with DSpark drafts |
|---|---:|---:|
| first version | 42 tok/s (37–45) | 61 (55–66) |
| kernels that stay resident | 58 (54–60) | 75 (71–80) |
| the same with every planned lossless optimization | 74 (71–76) | 95 (89–100) |

Brackets: 10th to 90th percentile over the assumptions. The p150a's best job there is the often used experts, the draft layers and 9–31 % of the large dense matrices. Whether its fixed cost per
stage is 5 or 16 µs moves the result by only 1–3 tok/s, so the next thing to measure is the other GPUs.

## What is left

1. A text longer than about 28 tokens wants more experts than one card and 49 GB of SSD cache hold; the rest comes from a hard disk. The other cards of the lab have to hold them: the engine still has to be split
   over them, and their speeds measured.
2. Local engram tables (two of 101 GB). Until then `server.py` starts only with `--remote-engram`, because the rows it fetches tell something about the text.
3. Mixed quantization below 4 bits for rarely used experts: with a DRAM-bound layer, time follows bytes.
4. Batch several requests: 4 texts need 22.9 distinct experts for 4 tokens, one text only 15.4, so speculation uses each expert read better.
5. What is not weight streaming is now about 110 µs of a layer's 751. Further fusing has little left to win.
6. Compressed attention for 6 tokens at once: needs 120 cores as built, 110 exist.

## Device and software (measured)

- p150a, firmware **19.18.0** (flashed from 18.10), KMD 2.14.0, tt-metal / ttnn **0.85.0**, SFPI 8.6.0.
- PCIe trains at **Gen2 x16** (5 GT/s) on this X99 board, even under load; the root port's maximum is Gen3.
  H2D ~5 GB/s, D2H 0.74 GB/s through ttnn's copies; the card itself reads host memory at 6.3 GB/s, 1.3 µs latency.
- 8 GDDR6 banks, 11×10 worker grid, AICLK 1350 MHz while a device is open.
- The `generalized_moe_gate` / `deepseek_moe_gate` kernels need headers that the 0.85.0 wheel does not ship
  (`device/unified_kernels/*.hpp`). They were copied from the v0.85.0 source tag.

## Reproduce

```sh
source ~/tt-env/bin/activate
export DS4_CACHE=/mnt/data500/ds4-cache                                                   # optional: packed FP4 pages, 7.6 GB per layer
export DS4_PACKED=<dir on a fast disk> DS4_DENSE=<dir>                                    # optional, whole model: packed experts (at most DS4_PACKED_GB, 49) and the dense tensors (10 GB)
python ds4/ref.py --layers 0 --prefill 120 --steps 12 [--no-actquant]           # CPU reference (real weights)
python ds4/engine/test_steps.py ds4/results/ref_L0_p120_s12_noaq.pt fp4         # 12 steps, native formats (bfp8: the ttnn path)
python ds4/bench/s8_layer_time.py 0 fp4                                         # layer time by trace replay
python ds4/bench/s26_multitoken.py                                              # 1-6 tokens per step
python ds4/bench/s32_compressed_layer.py                                        # compressed layer (s37 sources, s41 engram, s43 head)
python ds4/bench/s66_slices.py dense      # or: experts                         # slices for a larger machine (s61 resident program, s62 PCIe)
python ds4/bench/s40_speculation.py                                             # speed-up estimate from the measured parts
python ds4/accept.py --len 320                                                  # draft acceptance, whole model on the CPU
python ds4/ref_text.py "korean prose" 16                                         # CPU reference of all 40 layers for the first tokens of a text
python ds4/bench/s53_model.py "korean prose" 12 40 1210                                 # the whole model on the card against it (FORCE=1: layer by layer)
python ds4/bench/s56_multi_model.py "korean prose" 12 4 1150                     # the same with 4 tokens per step, some of them rejected
python ds4/ref_draft.py 160 "korean prose" && python ds4/bench/s57_draft.py "korean prose" 160 4   # the draft layers against their reference
CHECK=1 COST=41,46,50,53 python ds4/generate.py 10 "대한민국의 수도는"            # the card continues a text, with drafts and without
python ds4/server.py --remote-engram                                            # http://127.0.0.1:8150/v1
python ds4/docs/make_charts.py                                                  # these charts
```

Weights come from `deepseek-ai/DeepSeek-V4.1-Flash-1214`; `weights.py` reads the safetensors shards with mmap (layer L is in shard
L+3). `bench/s*.py` are the stage benchmarks; `results/*.json` hold their outputs. `PLAN.md` has the stage plan and the
detailed logs.
