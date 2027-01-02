"""Charts for ds4/README.md from the measured results (ds4/results/*.json and the S8 runs logged in PLAN.md).
    ~/tt-env/bin/python ds4/docs/make_charts.py      -> ds4/docs/*.png
Every number is a measurement on the p150a except where a chart says "estimate".
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
# palette: reference instance, light mode, first three categorical slots (validated) + neutral
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def finish(ax, path, title, note=None):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    if note:
        ax.figure.text(0.01, -0.07, note, fontsize=8, color=TEXT2, ha="left", va="top")
    ax.figure.savefig(os.path.join(HERE, path)); plt.close(ax.figure)


# 1. layer-0 decode time per optimization round --------------------------------------------------------------------
old, now = load("s8_layer0_bfp8.json"), load("s8_layer0_fp4.json")           # `now`: stages, each traced alone, without the SRAM prefetch
LAYER = load("s26_multitoken.json")["T1"]["us"]                                 # the whole layer as it runs
steps = [("first draft (S8)", 3809, GRAY), ("ttnn ops, tuned (S9-S19), bfp8 weights", old["LAYER"], GRAY),
         ("experts in their own FP4, decoded in the multiply (S21)", 1440, BLUE),
         ("dense weights in their own FP8, shared expert in the same op (S22)", 1322, BLUE),
         ("fused routing, hyper-connection and attention ops (S23-S25)", 885, BLUE),
         ("SRAM prefetch of the next dense weights (S29)", 861, BLUE), ("each expert's second input multicast to its cores (S34)", 837, BLUE),
         ("gate, activation, sums and norms fused; larger multicasts (S48-S50, S65)", LAYER, BLUE)]
fig, ax = plt.subplots(figsize=(8, 3.6))
ys = list(range(len(steps)))[::-1]
for y, (lab, v, c) in zip(ys, steps):
    ax.barh(y, v, height=0.6, color=c)
    ax.text(v + 30, y, f"{v:,.0f} us", va="center", fontsize=9, color=TEXT)
ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in steps], fontsize=8.5)
ax.axvline(640, color=ORANGE, linewidth=2)
ax.text(660, -0.8, "weight-streaming floor now ~640 us (estimate: 281 MB at 440 GB/s)", fontsize=8, color=TEXT2)
ax.set_xlabel("one decode layer (layer 0, real weights), trace replay on the card, us")
ax.set_xlim(0, 4300); ax.set_ylim(-1.1, len(steps) - 0.5)
finish(ax, "layer_time.png", "Layer-0 decode: 3.81 ms -> %.2f ms, now with the checkpoint's own weights" % (LAYER / 1000))

# 2. per-stage: previous round vs now -----------------------------------------------------------------------------------
names = [("hc_mix", 2), ("hc_pre+norm", 2), ("hc_post", 2), ("attention", 1), ("moe(routed+shared)", 1)]
lab = ["HC coefficients (x2)", "HC pre + norm (x2)", "HC post (x2)", "attention", "MoE, 6 routed + shared"]
fig, ax = plt.subplots(figsize=(8, 3.2))
for i, (n, k) in enumerate(names):
    y = len(names) - 1 - i
    for off, d, c, nm in ((0.18, old, GRAY, "tuned ttnn ops, bfp8"), (-0.18, now, BLUE, "native formats, fused ops")):
        ax.barh(y + off, k * d[n], height=0.34, color=c, label=nm if i == 0 else None)
        ax.text(k * d[n] + 10, y + off, f"{k * d[n]:.0f}", va="center", fontsize=8, color=TEXT)
ax.set_yticks(range(len(names))); ax.set_yticklabels(lab[::-1])
ax.set_xlabel("us per layer (each stage traced alone)"); ax.set_xlim(0, 860)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.42), fontsize=8.5)
finish(ax, "stages.png", "Where the layer's time goes")

# 3. native formats against bfp8: time and error ------------------------------------------------------------------------
e, d = load("s21_fp4_gemv.json"), load("s22_dense_fp8.json")
rows = [("6 experts W1+W3 (FP4)", e["W13_bfp8"], e["W13_fp4_HiFi3"]), ("6 experts W2 (FP4)", e["W2_bfp8"], e["W2_fp4_HiFi3"]),
        ("wq_b (FP8)", d["attn.wq_b"]["bfp8 LoFi (now)"], d["attn.wq_b"]["fp8 fused"]),
        ("wo_b (FP8)", d["attn.wo_b"]["bfp8 LoFi (now)"], d["attn.wo_b"]["fp8 fused"])]
for r in rows:
    for q in r[1:]:
        q["pct"] = 100 * q["rel"]
fig, axs = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
for ax, key, f, xl in ((axs[0], "us", lambda v: f"{v:.0f} us", "time, us"), (axs[1], "pct", lambda v: f"{v:.2f} %", "relative error of the product, %")):
    m = max(r[1][key] for r in rows)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        for off, v, c, nm in ((0.18, r[1][key], GRAY, "bfp8 copy, ttnn matmul"), (-0.18, r[2][key], BLUE, "checkpoint's own format, fused op")):
            ax.barh(y + off, v, height=0.34, color=c, label=nm if i == 0 else None)
            ax.text(v + m * 0.02, y + off, f(v), va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, m * 1.25); ax.set_xlabel(xl); ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels([r[0] for r in rows][::-1])
fig.suptitle("The original weights, unrounded: faster and more exact than a bfp8 copy", x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.0)
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="lower left", ncol=2, fontsize=8.5, bbox_to_anchor=(0.0, -0.17))
fig.savefig(os.path.join(HERE, "native_formats.png")); plt.close(fig)

# 4. alternatives measured: adopted vs rejected -------------------------------------------------------------------------
alts = [  # (what, current-or-baseline us, alternative us, adopted?)
    ("routing: fp32 topk + embedding (vs exact bf16 chain)", 215.6, 90.2, True),
    ("routing: generalized_moe_gate bf16 (192/200 wrong sets)", 90.2, 9.6, False),
    ("routing on the host over PCIe Gen2 (per layer)", 15.7, 582.5, False),
    ("6 experts: unified_routed_expert_moe (vs sparse_matmul)", 525, 960.2, False),
    ("attention core: sdpa_decode (vs 4-op matmul/softmax)", 37.2, 52.8, False),
    ("KV ring write: paged_update_cache (vs slice+concat)", 82.0, 12.4, True),
    ("rope: x @ R_p (vs 4 ops)", 28.7, 15.6, True),
    ("HC mix: matmul-only M1 (vs K-split)", 114.2, 171.6, False),
    ("HC mix: K-split, fewer ops (M0b)", 114.2, 98.0, True),
    ("gate: direct GEMV (vs K-split)", 112.5, 31.2, True),
    ("sinkhorn 10 iters instead of 20 (comb off by 0.14)", 55.8, 36.6, False),
]
fig, ax = plt.subplots(figsize=(8.5, 5.0))
for i, (lab, base, alt, ok) in enumerate(alts):
    y = len(alts) - 1 - i
    ax.plot([base, alt], [y, y], color=GRID, linewidth=2, zorder=1)
    ax.scatter([base], [y], s=45, color=GRAY, zorder=2, label="baseline" if i == 0 else None)
    ax.scatter([alt], [y], s=55, color=BLUE if ok else ORANGE, zorder=3,
               label=("alternative: adopted" if ok else "alternative: rejected") if i in (0, 1) else None)
    ax.text(max(base, alt) * 1.12, y, ("adopted" if ok else "rejected"), va="center", fontsize=8, color=TEXT)
ax.set_xscale("log"); ax.set_xlim(6, 2500)
ax.set_yticks(range(len(alts))); ax.set_yticklabels([a[0] for a in alts][::-1], fontsize=8.5)
ax.set_xlabel("us on the card (log scale)")
ax.legend(frameon=False, loc="lower right", fontsize=8)
finish(ax, "alternatives.png", "ttnn alternatives measured on this card (first rounds)",
       "Rejected for accuracy even when faster: bf16 gate op (wrong experts), fewer Sinkhorn iterations (not converged).")

# 4b. what one token costs beyond layer 0: every part of the model that has been timed on the card ------------------------------------
s32, s36, s37 = load("s39_multitoken_compressed.json")["T1"]["us"], load("s36_head.json"), load("s37_source_layer.json")
s41, s43 = load("s41_engram.json"), load("s45_head.json")
parts = [("window layer (0, 1)", LAYER, BLUE), ("compressed-attention layer (2-39)", s32, BLUE), ("  + index source (8 of them)", s37["index_source_us"], BLUE),
         ("  + KV and index source (4 of those)", s37["kv_and_index_source_us"], BLUE), ("  + engram lookup (layers 1, 14)", s41["layer 14"]["us"], BLUE),
         ("output head, bf16 read in full + argmax", s36["head bf16, block 2, HiFi2"]["us"] + s36["argmax of 1 row"]["us"], GRAY),
         ("output head, 4-bit shortlist + exact bf16 rows", s43["T1"]["us"], BLUE)]
fig, ax = plt.subplots(figsize=(8, 3.1))
for i, (n, v, c) in enumerate(parts):
    y = len(parts) - 1 - i; ax.barh(y, v, height=0.6, color=c); ax.text(v + 30, y, f"{v:,.0f} us", va="center", fontsize=9, color=TEXT)
ax.set_yticks(range(len(parts))); ax.set_yticklabels([q[0] for q in parts][::-1], fontsize=8.5); ax.set_xlim(0, 3200); ax.set_xlabel("us per token on the card, trace replay")
finish(ax, "model_parts.png", "Every part of the model, measured (grey: replaced)")

# 5. several tokens per step: measured cost, and the speed-up with the draft head's measured acceptance ---------------------------
m, c = load("s26_multitoken.json"), load("s39_multitoken_compressed.json"); ks = [1, 2, 3, 4, 5]; sp = load("s40_speculation.json")
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.3)); ax = axs[0]
cost = [c[f"T{k}"]["us"] for k in ks]; ax.bar(ks, cost, width=0.6, color=BLUE)
for k, v in zip(ks, cost):
    ax.text(k, v + 30, f"{v:,.0f}", ha="center", fontsize=8, color=TEXT)
ax.set_xlabel("tokens in the step"); ax.set_ylabel("us per compressed layer"); ax.set_ylim(0, 1850); ax.set_xticks(ks)
ax.set_title("One step over several tokens (measured)", loc="left", fontsize=10, fontweight="bold"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax = axs[1]
for (k, dy), col in zip({"code (python)": 0, "english (markdown)": 0.02, "english prose": 0.03, "korean prose": -0.03}.items(), (BLUE, ORANGE, AQUA, TEXT2)):
    v = sp[f"{k} | draft"]["speedup"]; ax.plot(range(5), v, color=col, linewidth=2, marker="o", markersize=6); ax.text(4.12, v[-1] + dy, k, fontsize=8, color=TEXT, va="center")
ax.axhline(1, color=GRAY, linewidth=1); ax.set_xlim(-0.2, 5.6); ax.set_ylim(0.9, 2.3); ax.set_xticks(range(5)); ax.set_xlabel("drafts verified per step"); ax.set_ylabel("speed-up over plain decoding")
ax.set_title("Speed-up with DSpark drafts (estimate from measured parts)", loc="left", fontsize=10, fontweight="bold"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "multitoken.png")); plt.close(fig)
print("charts written to", HERE)
