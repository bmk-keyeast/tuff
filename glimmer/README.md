# Muse Glimmer 1.5 30B on one p150a

A C++ engine for the text model of [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) with
its [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant). Target and drafter both run
entirely on **one** Blackhole p150a. The host looks up embeddings, builds masks and samples.

> **Status:** complete, and its arithmetic is checked on [ttsim](https://github.com/tenstorrent/ttsim), Tenstorrent's
> bit-exact Blackhole simulator, against a reference that equals `transformers`. **It has not run on a card.** The
> simulator knows nothing about speed and cannot replay traces, so every speed here is an estimate and trace replay is
> untested.

## Run

```
cmake -S glimmer -B build && cmake --build build -j          # tt-metal v0.84.0 packages (tt-metalium, tt-nn, -dev)
python glimmer/chat.py --effort low -- build/glimmer --model DIR/Muse-Glimmer-1.5-30B \
       --draft DIR/Muse-Glimmer-1.5-30B-assistant --temp 1 -n 4096
```

`glimmer` itself takes token ids (`--ids "1 2 3"`, or one turn of a conversation per line on stdin) and prints ids.
Other options: `--ctx 8192`, `--top-p`, `--top-k`, `--seed`, `--bits` and `--attn-bits` (4 or 8), `--sim`.
Use the bf16 checkpoints, not the INT4 ones: see [weight formats](#weight-formats).

## Design

The model is dense: every pass reads all of its weights, 14.9 GB in 4 bits, so decode is bound by DRAM bandwidth. One
token at a time would give about 20 to 27 tokens/s. Everything below is there to read the weights fast and to get more
than one token out of each read.

- **Speculation that costs nothing extra to verify.** Tensors come in tiles of 32 rows. The last token plus 15 drafts are
  16 rows, so checking them reads the same weights as computing one token.
- **Weight products** use tt-metal's multi-core DRAM-sharded pipeline: weights spread over all 8 DRAM banks, 3 cores per
  bank reading on both NoCs, sums kept in fp32. q, k, v and the attention gate are one product.
- **Heads without data movement.** In a pass of one tile row a head is a run of tiles, so splitting and joining heads is
  a new view of the same buffer. The 16 query heads that share a KV head are handed to attention as one long query, so
  each K/V chunk is read once and multicast.
- **A KV cache of free slots** ([`slots.h`](slots.h)). Each pass writes its tile row into a free one and the mask picks
  the rows that count. Dropping rejected drafts moves nothing; every 8 passes or fewer a compaction gathers the kept rows.
- **Traces.** Everything that depends on the position is an input tensor, so each stage is captured once, at start-up.
- **The drafter's candidate walk** (16 candidates per position) needs little arithmetic and runs on the host.

## Speed: estimates

[`speed.py`](speed.py) divides the weights each pass reads by read rates others measured on Blackhole: 352 GB/s for the
products inside a full verify pass ([Thatch's Qwen3.8-27B profile](https://github.com/Thatch-cloud/Tenstorrent.Blackhole-Qwen3.8-27B/blob/main/docs/verifier-overhead-2026-09-19.md))
and 468 GB/s for a single LM head in a loop ([tt-metal PR 67360](https://github.com/tenstorrent/tt-metal/pull/67360)).
The time for all other operations (7 to 12 ms per cycle) is a guess.

| Text | Tokens kept per pass (measured) | Estimated tokens/s |
|---|---:|---:|
| Code, greedy | 3.6 | 57 to 78 |
| Code, temperature 1 | 3.9 | 62 to 85 |
| Korean, greedy | 2.9 | 46 to 63 |
| No drafter | 1 | 19 to 27 |

Tokens per pass were measured on the first 300 tokens of one answer each, with Meta's INT4 GGUFs in llama.cpp on CI.
That is a small sample, and the engine's own weight format may shift it.

## Weight formats

Measured on the real checkpoint, all 52 layers streamed on CI ([`ppl.py`](ppl.py), 512 tokens per text). KLD and top-1
agreement are against the bf16 model.

| Weights | KLD English / code / Korean | Same top token | Notes |
|---|---:|---:|---|
| Meta's INT4 (exact) | 0.068 / 0.217 / 0.051 | 93 / 86 / 92% | the card has no such format |
| **bf16 checkpoint in BFP4, better of two exponents per block** | **0.071 / 0.311 / 0.055** | **91 / 83 / 90%** | the default |
| bf16 checkpoint in plain BFP4 | 0.085 / 0.357 / 0.060 | 91 / 81 / 91% | |
| INT4 checkpoint rounded again to BFP4 | 0.122 / 0.360 / 0.094 | 90 / 81 / 87% | loses what its training gained |
| INT4 checkpoint in BFP8 | 0.069 / 0.219 / 0.051 | 92 / 86 / 92% | twice the bytes |
| **bf16 checkpoint, attention in BFP8** | **0.059 / 0.256 / 0.039** | **92 / 87 / 93%** | `--attn-bits 8`: reads 15% more, 9 to 11% slower by the estimate |
| the same with the LM head in BFP8 too | 0.053 / 0.249 / 0.035 | 93 / 86 / 94% | not an option of the engine yet |
| attention and the MLP's down projection in BFP8 | 0.037 / 0.156 / 0.025 | 94 / 88 / 95% | reads 38% more; not an option of the engine yet |

English and Korean lose about as much as with Meta's own INT4; code loses more. `--attn-bits 8` closes most of that gap. Keeping the INT4 codes as BFP4 integers and
applying their scales inside the product (`qcode4`) would give 0.069 / 0.229 / 0.054 at almost the same size. That needs a
custom compute kernel, which is worth writing once there is a card to tune it on.

## Checks

| What | Against | Result |
|---|---|---|
| [`gref.py`](gref.py), the reference | `transformers` 5.27.1 | equal; the drafter's convolutions and selector are not in `transformers`: written from Meta's code, not compared by running it |
| [`slots_test.cpp`](slots_test.cpp), the KV cache | a plain list of tokens | 5672 random passes, 645 compactions: every query sees exactly its window |
| [`test_sim.py`](test_sim.py) `--size real`: one local and one global layer and a 1-layer drafter at the 30B model's sizes, 50512 of the 202048 vocabulary rows | `gref.py` with the same rounded weights | mean error of the logits 0.9%, worst 2.7%; 29 of 30 drafts equal |
| the same with `--attn-bits 8` | same | mean 0.7%, worst 2.1%; 14 of 15 drafts equal |
| `test_sim.py`: 4 small layers, 90-token prompt, past the window and several compactions | same | mean 2.0%, worst 11%, on a random network; 218 of 273 drafts equal |
| `--forced`: 5 tokens kept and 3 rolled back per pass | same | mean 2.1%, worst 8.9% |
| `--turns`: a conversation in three turns | its tokens as one prompt | the same tokens |
| [`probe.cpp`](probe.cpp): single operations, the full-size LM head and top-k | host arithmetic | products 0.5%, attention 1.1%, all 2048 top-k entries right |

`ci.yml` runs the first two on every push; `glimmer-sim.yml` runs the rest on request.

## Not done

- Running on a card: speed, trace replay, and the smaller core grid left when the card uses fast dispatch.
- Images. Only the text model is implemented.
- Prompts go through 32 tokens per pass, estimated at 600 to 850 tokens/s. Wider prompt passes would be faster.
