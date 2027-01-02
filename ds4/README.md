# ds4: DeepSeek-V4.1-Flash-1214 decode on one Tenstorrent Blackhole p150a

Measurements and an engine for one decode layer of **DeepSeek-V4.1-Flash-1214** on a single **p150a** card. The weights
stay in the checkpoint's own formats (FP4 experts, FP8 dense) and are multiplied as they are. The full model (~510 GB)
does not fit on one card (32 GB), so nothing here claims a whole-model tokens/s.

All times were measured **on the card by trace replay** (`begin_trace_capture` / `execute_trace`): no PCIe traffic and no
Python dispatch inside the timed region. Numbers marked *estimate* are calculated from measured parts.

![layer time](docs/layer_time.png)

## Headline

| | |
|---|---|
| One decode layer (layer 0, window attention, real weights) | **0.88 ms** with the original FP4 / FP8 weights (tuned ttnn ops with bfp8 copies: 1.61 ms; first draft: 3.81 ms) |
| Weights on the card per layer | experts 576 B per tile instead of 1088 (**1.89× more experts per GB**), dense 1024 instead of 1088 |
| Weight exactness | FP4: bit-exact. FP8: 122–161 dB (0–0.04 % of the values, the smallest ones, lose their last bits) |
| Error of a weight product | 0.17 %, down from 0.8–1.9 % with bfp8 copies |
| Against DeepSeek's `model.py` on the CPU, 12 consecutive steps | relative error 0.004–0.008 when the experts agree; 11 of 12 steps pick the same 6 experts, the other is a tie (below) |
| 2 / 4 / 6 tokens in one step | 1.16 / 1.56 / 2.01 ms per layer |
| One trace for every position | yes: the position is a device tensor (checked over 40 consecutive positions) |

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
  - The checkpoint's per-block scales are at most 2^4 apart within a matrix, so one scale per matrix is enough.
- **Why low precision formats are exact here.** In its fastest mode the multiplier uses 5 significant bits of a weight.
  FP4 has 2 and e4m3 has 4, so they fit; bfp8 has 7 and is cut. That is where the bfp8 path's larger error came from.
  HiFi3 (+2 % time) also keeps the last bit of x and cuts the error from 0.44 % to 0.17 %.
- **The format is chosen per slot**, so six FP4 experts and the FP8 shared expert run in one op. A mixed-quantization model
  (EXL-style, different bits per layer or expert) needs only another slot type: any 8-level code works by changing the
  table.

### The other fused ops

| Op | Cores | Time | Replaces |
|---|---:|---:|---|
| `Route`: exact fp32 top-6, weights, expert list | 1 RISC-V | 15 µs | ttnn chain, 90 µs |
| `HcMix`: hyper-connection mixes, sigmoids, 20 Sinkhorn iterations inside SFPU registers | 33 | 26 µs | 149 µs |
| `HcWide`: `hc_pre`, `hc_post` | 40 | 9 / 10 µs | 22 / 34 µs |
| `WindowAttention`: rope, KV ring, mask, softmax with sink, inverse rope | 4 per token | 35 µs | ~85 µs |

- `WindowAttention` builds the rope rotation and the window mask from a position tensor on the card.
- The KV ring has more slots than the window (160) when a step holds several tokens. A draft then never overwrites a row that an
  earlier token still needs, and a rejected draft is simply written over.

![stages](docs/stages.png)

## The five ideas of the last round, measured

1. **Several tokens per step (speculative decoding): the step cost is measured, the acceptance is still running.**
   2 tokens cost 1.31× one token, 4 cost 1.76×, 6 cost 2.27×. Attention does not grow (343 → 352 µs); all of the growth is expert reads.
   - Correction: the checkpoint's draft head is not "one layer per draft token" as written here before. It is **DSpark**: 3 small
     layers (128 experts, top-3) that draft 5 tokens in one pass.

   ![multi-token](docs/multitoken.png)
2. **Fused custom kernels: done, −440 µs per layer** (1322 → 885). It is the biggest win of this round.
3. **SRAM: weak as a store, useful as a prefetch buffer.**
   - *Resident weights* (interleaved pages): 0.4–0.9 µs saved per MB (wq_b: 32 µs for 42 MB), and 75 MB no longer fits next to the
     op buffers.
   - *Prefetch* (S29): while the HC and attention ops run on a few cores, the idle cores copy the next dense matrix's first pages into
     their own L1. Layer 881 → **860 µs**, identical output, ~0.25 MB per core. Pages in the reading core's own L1 save ~1.8 µs per MB.
     It only works once the host op's own small tensors (HC matrix, rope table) are in L1 too: otherwise their DRAM reads
     queue behind the prefetch and everything gained is lost. Measured in `bench/s29_prefetch.py`, not yet wired into `Layer`.
   - *Expert cache* (*estimate*): an expert is 20 MB, so at most ~6 of the ~1500 experts on a card fit. Neighbouring tokens share only 1–2 of 6.
4. **FP4 direct decode: a capacity *and* a speed win.** The previous README called it a capacity lever only. That was wrong:
   six experts take 358 µs instead of 521.
5. **Device-side positions: done, free.** One trace serves every position.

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
  Blackhole's unpacker has no MXFP4 format (a Quasar feature); the fused op below decodes FP4 itself.

![alternatives](docs/alternatives.png)

Measured in this round and dropped:

- **Several senders for the x multicast** (3–12 instead of 1): slower, 127 → 152–163 µs for W2.
- **A sliding window of DRAM reads** with transaction ids instead of batches of 4 pages: no gain (131 → 136 µs).
- **Rotating the pages over the DRAM banks**: no gain beyond noise.

## Red-team review

1. **Only window-attention layers are built (layers 0–1 of 40).** 38 layers use compressed attention and will cost more.
   **No whole-model number may be extrapolated from layer 0.**
2. **Expert flips.** With HiFi3, 1 of 12 steps picks a different 6th expert (329 instead of 38). The two scores are 10.2037 and
   10.2030 on the card. Three of the 12 steps have such a tie (gap below 0.001, `bench/s28_ties.py`). An earlier run with
   *less* precise arithmetic matched 12 of 12, which was luck. The two CPU references, with and without FP8 activations,
   disagree with each other on 3 of 12 steps.
3. **Activations are bf16, not FP8.** `model.py` quantizes GEMM inputs to FP8; the card does not. The reference used here has
   that quantization switched off.
4. **"Lossless" has one footnote**: the FP8 scale change above. Scaling per output column would shrink it further; not done.
5. **The multi-token step was checked on one stretch of 12 tokens.** Its cost depends on how many experts neighbouring tokens
   share: 10–11 distinct ones for 2 tokens, 23–26 for 6.
6. **Weight-streaming floor** (*estimate*): 281 MB per layer at 440 GB/s is ~640 µs. 885 µs is 72 % of that bandwidth, so the next
   gains are in bytes (fewer bits) or tokens per read, not in op count.

## What is left

1. The compressed-attention layers (38 of 40).
2. More tokens per expert read: batch several requests, so that each expert read serves more tokens.
3. Mixed quantization below 4 bits for rarely used experts: with a DRAM-bound layer, time follows bytes.
4. W2 (160 µs, 320 GB/s) is the op furthest from the DRAM limit.

## Device and software (measured)

- p150a, firmware **19.18.0** (flashed from 18.10), KMD 2.14.0, tt-metal / ttnn **0.85.0**, SFPI 8.6.0.
- PCIe trains at **Gen2 x16** (5 GT/s) on this X99 board, even under load; the root port's maximum is Gen3.
  H2D ~5 GB/s, D2H 0.74 GB/s.
- 8 GDDR6 banks, 11×10 worker grid, AICLK 1350 MHz while a device is open.
- The `generalized_moe_gate` / `deepseek_moe_gate` kernels need headers that the 0.85.0 wheel does not ship
  (`device/unified_kernels/*.hpp`). They were copied from the v0.85.0 source tag.

## Reproduce

```sh
source ~/tt-env/bin/activate
export DS4_CACHE=~/.cache/ds4                                                   # optional: packed FP4 pages, 7.6 GB per layer
python ds4/ref.py --layers 0 --prefill 120 --steps 12 [--no-actquant]           # CPU reference (real weights)
python ds4/engine/test_steps.py ds4/results/ref_L0_p120_s12_noaq.pt fp4         # 12 steps, native formats (bfp8: the ttnn path)
python ds4/bench/s8_layer_time.py 0 fp4                                         # layer time by trace replay
python ds4/bench/s26_multitoken.py                                              # 1-6 tokens per step
python ds4/accept.py --len 320                                                  # draft acceptance, whole model on the CPU
python ds4/docs/make_charts.py                                                  # these charts
```

Weights come from `deepseek-ai/DeepSeek-V4.1-Flash-1214`; `weights.py` reads the safetensors shards with mmap (layer L is in shard
L+3). `bench/s*.py` are the stage benchmarks; `results/*.json` hold their outputs. `PLAN.md` has the stage plan and the
detailed logs.
