# ds4: DeepSeek-V4.1-Flash-1214 decode on one Tenstorrent Blackhole p150a

Measurements and a first engine for **DeepSeek-V4.1-Flash-1214** on a single **p150a** card. Only one card is
available so far, so this work measures what one card can show: kernels, formats, weight loading, one real decode
layer end to end, and the fused or alternative ops that ttnn offers. The full model (~510 GB) does not fit on one
card (32 GB), so nothing here claims a whole-model tokens/s.

All times were measured **on the card by trace replay** (`begin_trace_capture` / `execute_trace`): no PCIe traffic and
no Python dispatch inside the timed region. Numbers marked *estimate* are calculated from measured parts.

![layer time](docs/layer_time.png)

## Headline

| | |
|---|---|
| One decode layer (layer 0, window attention, real weights, bfp8 experts) | **1.61 ms** (first draft 3.81 ms); **1.52 ms** with `wq_b` kept in on-chip SRAM |
| Accuracy vs DeepSeek's own `model.py` on CPU, 12 consecutive decode steps across the KV-ring wrap | h_out PCC ≥ 0.9988; rel. error ≈ 0.01 when both sides use full-precision activations |
| Routed experts | exact fp32 top-6 (bf16 top-k picks 2 of 6 wrong on real tokens) |
| Best batch-1 GEMV, weights in DRAM | 431–438 GB/s bfp8 (84–86 % of 512 GB/s) |
| Same GEMV, weights resident in on-chip SRAM, width-sharded | up to **1.5 TB/s** (wq_b 120 µs → 29 µs); usable L1 139 MiB per card |
| Fixed cost per op | ~5 µs eltwise and ~1.7 µs small matmul inside a trace; 46–63 µs eager from Python |

![stages](docs/stages.png)

## Device and software (measured)

- p150a, firmware **19.18.0** (flashed from 18.10), KMD 2.14.0, tt-metal / ttnn **0.85.0**, SFPI 8.6.0.
- PCIe trains at **Gen2 x16** (5 GT/s) on this X99 board, even under load; the root port's maximum is Gen3.
  H2D ~5 GB/s, D2H 0.74 GB/s.
- 8 GDDR6 banks, 11×10 worker grid, AICLK 1350 MHz while a device is open.
- The `generalized_moe_gate` / `deepseek_moe_gate` kernels need headers that the 0.85.0 wheel does not ship
  (`device/unified_kernels/*.hpp`). They were copied from the v0.85.0 source tag.

## The decode layer (`engine/layer.py`)

One window-attention layer (compress ratio 0), as ttnn ops. Every choice below was measured against its
alternatives (S9–S19):

- **Hyper-connections (hc_mult 4).**
  - Mixes: `rms(flat H) @ fn^T` as a K-split over 40 cores, written with fewer ops.
  - Split and Sinkhorn: ttnn's `mhc_split_sinkhorn` (20 iterations, which are needed: see *rejected*).
  - `pre` and `post`: 32×32 matmuls on a fixed 10-core config.
- **Norms.** Width-sharded `rms_norm` (84 → 10 µs).
- **Attention.**
  - GEMVs use swept 1D-mcast configs. `wo_a` runs as a `sparse_matmul` over its 8 groups (443 → 109 µs).
  - Rope is one matmul with a per-position rotation matrix R_p = diag(C) + J·diag(S), built once per token and shared
    by the layers. The softmax scale is folded into q's R_p.
  - The KV window is a 128-slot ring written by `paged_update_cache` with a device-side position. It lives in a
    160-row buffer whose zero rows give the attention sink a zero value, so there is no concat.
  - Softmax is HiFi4 / numerically stable. The default softmax was 4× less accurate at the same speed.
- **MoE.**
  - Gate: direct bf16 GEMV with an fp32 accumulator, then sqrt(softplus) + bias.
  - Routing: **exact fp32 `ttnn.topk`**. Route weights = top values − bias[idx], with bias[idx] read from a static
    hi/lo bf16 `embedding` table instead of a 40 µs `gather`.
  - Experts: 384 routed experts + the **shared expert stacked as expert 384** and run as a 7th routed expert of
    weight 1, through two `sparse_matmul` calls (W13, then W2) at 438 / 416 GB/s.
  - The clamp, silu·up and route-weight step uses silu fused into the multiply.
- **Weights in SRAM (optional).** `Layer(l1_weights=("wq_b",))` keeps a weight width-sharded in L1.

`engine/test_layer.py` compares each stage with the reference submodules. `engine/test_steps.py` runs several
consecutive decode steps on the card, with its own KV ring, against the CPU reference.

## Results by stage

| Stage | What | Result |
|---|---|---|
| S1 | Op fixed cost | 5.2 µs eltwise, 1.7 µs 1-tile matmul (trace); eager 46–63 µs |
| S2 | Batch-1 GEMV | 5120×2304: bfp8 31 µs (403 GB/s), bfp4 26 µs (259 GB/s). DRAM-sharded config is compute-bound (~68 µs for any format). ttnn's auto config is 3–4× slower |
| S3 | Routed MoE (6 experts) | `sparse_matmul` gather mode ≈ sum of dense GEMVs |
| S7 | Formats on real weights | FP4 experts → bfp8_b exact (337 dB); bfp4_b 19 dB; FP8 dense → bfp8 49 dB |
| S8 | One real layer | 3.81 ms → 1.61 ms (this table) |
| S10 | Routing variants | fp32 topk + embedding 90 µs, exact (chain before: 216 µs) |
| S12/S13 | Config sweeps | W13 385 → 344 µs (438 GB/s), W2 195 → 181 µs; dense GEMVs −35 µs/layer |
| S14 | Attention pieces | paged ring 82 → 12 µs; mask-add softmax; small-matmul config 18 → 12 µs |
| S15 | Weights in SRAM | wq_b 120 → 29 µs, wo_b 110 → 54 µs, sh13 71 → 37 µs (width-sharded). Small GEMVs: no change |
| S16–S18 | Op cuts | HC mix 114 → 98 µs, rope 29 → 16 µs, gate 113 → 31 µs, activation 49 → 44 µs |
| S19 | Multi-token verify | dense GEMV cost is flat for 1–32 rows; each extra expert +85 µs |

![alternatives](docs/alternatives.png)

### Measured and rejected

- **Host-side routing** (read the logits, top-6 on the CPU, write the ids back): 582 µs per layer, against 16 µs in
  one trace. PCIe Gen2 and the round trip rule it out.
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
  Blackhole's unpacker has no MXFP4 format; it is a Quasar feature. See *FP4 direct decode* below.

## Red-team review

What could make the numbers above wrong or misleading, and what was checked:

1. **Only window-attention layers are built (layers 0–1 of 40).**
   - 38 layers use compressed attention: a ratio-2 CSA compressor plus an indexer top-512 over the compressed cache,
     or a ratio-1 compressed cache with candidates.
   - These will cost more than 1.6 ms. **No whole-model number may be extrapolated from layer 0.**
2. **One token of validation is not enough.** This was extended to 12 consecutive steps with the card's own KV ring,
   crossing slot 127 → 0. The PCC stayed at 0.9988 or above.
3. **Routed-expert flips.** In 3 of 12 steps the card picked one different expert from the reference.
   - Its top-k is exact for its own inputs (verified on 220 cases), so the flips come from tiny upstream differences
     at near-ties.
   - Evidence: **the two CPU references disagree with each other on 3 of 12 steps.** They differ only in whether
     activations are quantized to FP8 as the checkpoint's `model.py` does.
   - Near-ties between the 6th and 7th expert are common, and the card's flips are of the same size as a precision
     choice inside the official model.
4. **Reference precision.** DeepSeek's `model.py` quantizes GEMM inputs, KV and the attention output to FP8; the card
   keeps bf16.
   - Against a reference without that quantization, the card's error halves (rel. error ≈ 0.01 when the experts
     match).
   - A bit-faithful mode would have to emulate FP8 activations (extra ops per linear). Not done.
5. **Trace replay with fixed inputs** reads the same experts every replay. DRAM has no cache, so this is
   representative.
   - L1-resident weights are reported separately, because they only hold when a card keeps few layers: 139 MiB of
     SRAM against ~168 MiB of dense weights per layer.
   - Resident weights also take space from op buffers: `wq_b` and `wo_b` together did not leave room for the matmul
     circular buffers.
6. **Stage times do not add up to the layer time.** Stages traced alone sum to ~1.67 ms, against 1.61 ms traced
   together: ops overlap a little. The layer number is the one to use.
7. **Weight-streaming floor.** ~402 MB per layer at 438 GB/s is ~0.92 ms (*estimate*). The remaining ~0.7 ms is
   the fixed cost of ~125 ops, so **op count, not bandwidth, is the main lever now**.

## New ideas, ranked (after the red-team pass)

![mtp](docs/mtp_projection.png)

1. **Multi-token verify (MTP / speculative decode)** — *estimate*, **~1.5–1.9× tokens/s per layer**.
   - The checkpoint ships MTP layers. Batch-1 decode already pads activations to a 32-row tile, and S19 measured
     that dense GEMVs cost the same for 1, 4 or 32 rows.
   - Only the expert union grows: +85 µs per expert. Consecutive real tokens share experts, so 2 tokens need 10.3
     routed experts, not 12.
   - At acceptance 0.8 and 3 tokens per step: 938 µs per token per layer, against 1584. The acceptance rate is
     assumed and has not been measured yet.
2. **Fused custom kernels through `ttnn.generic_op`** for the op-heavy parts:
   - the whole HC block (~430 µs per layer now; ttiom reports ~316 µs per layer with single-program HC ops, Sinkhorn 11 µs vs 55 µs here);
   - the routing tail;
   - the attention reshape / pad chain.
   These are the remaining ~0.7 ms of fixed cost.
3. **SRAM residency per deployment.** With N cards and L/N layers per card, keep each layer's largest dense weights
   (wq_b first: 91 µs saved per 42.5 MiB) in L1 up to ~100 MiB.
4. **FP4 direct decode** (store FP4, expand to bfp8 in L1 on the SFPU): **a capacity lever, not a speed lever.**
   - It halves expert bytes, so twice the experts fit per card.
   - ttiom's reported 6-expert time with such a kernel (0.51 ms) is the same as the bfp8 path here (0.525 ms). It is
     worth doing only when a multi-card plan is short of DRAM.
5. **Device-side position tables** (rope R_p and mask from a position index), so that one trace serves every token.
   The engine already takes its KV position from a device tensor.

## Reproduce

```sh
source ~/tt-env/bin/activate
python ds4/ref.py --layers 0 --prefill 120 --steps 12 [--no-actquant]   # CPU reference (real weights)
python ds4/engine/test_layer.py 0 bfp8 --moe                          # stage-by-stage check, 1 step
python ds4/engine/test_steps.py ds4/results/ref_L0_p120_s12.pt        # 12 steps, card keeps its KV ring
python ds4/bench/s8_layer_time.py 0 bfp8 [--l1 wq_b]                  # layer time by trace replay
python ds4/docs/make_charts.py                                        # these charts
```

Weights come from `deepseek-ai/DeepSeek-V4.1-Flash-1214`; `weights.py` reads the safetensors shards with mmap (layer L
is in shard L+3). `bench/s*.py` are the stage benchmarks; `results/*.json` hold their outputs. `PLAN.md` has the
stage plan and the detailed logs.
