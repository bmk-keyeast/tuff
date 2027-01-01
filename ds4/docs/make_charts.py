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
l1 = load("s8_layer0_bfp8_l1.json")["LAYER"] if os.path.exists(os.path.join(RES, "s8_layer0_bfp8_l1.json")) else None
steps = [("first draft (S8)", 3809), ("HC K-split, sharded norm, wo_a sparse (S9)", 2008),
         ("exact fp32 top-6, shared expert as 7th, config sweeps (S10-13)", 1811),
         ("paged KV ring, mask softmax, HC matmul config (S14)", 1746),
         ("rope as one matmul, HC mix op cuts (S16-17)", 1687),
         ("direct gate GEMV, fused silu (S18)", load("s8_layer0_bfp8.json")["LAYER"])]
if l1:
    steps.append(("+ wq_b resident in L1 SRAM (S15, few layers per card)", l1))
fig, ax = plt.subplots(figsize=(8, 3.6))
ys = list(range(len(steps)))[::-1]
for y, (lab, v) in zip(ys, steps):
    c = AQUA if "L1" in lab else BLUE
    ax.barh(y, v, height=0.6, color=c)
    ax.text(v + 30, y, f"{v:,.0f} us", va="center", fontsize=9, color=TEXT)
ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in steps], fontsize=8.5)
ax.axvline(918, color=ORANGE, linewidth=2)
ax.text(918 + 20, -0.75, "weight-streaming floor ~918 us (estimate: 402 MB / 438 GB/s)", fontsize=8, color=TEXT2)
ax.set_xlabel("one decode layer (layer 0, real weights, bfp8 experts), trace replay on the card, us")
ax.set_xlim(0, 4300); ax.set_ylim(-1.1, len(steps) - 0.5)
finish(ax, "layer_time.png", "Layer-0 decode: 3.81 ms -> %.2f ms" % (steps[-2][1] / 1000))

# 2. per-stage: first draft vs now --------------------------------------------------------------------------------------
now = load("s8_layer0_bfp8.json")
first = {"hc_mix": 818.6, "hc_pre+norm": 108.3, "attention": 919.5, "hc_post": 44.6, "moe(routed+shared)": 1040.2}
names = ["hc_mix", "hc_pre+norm", "attention", "hc_post", "moe(routed+shared)"]
fig, ax = plt.subplots(figsize=(8, 3.2))
for i, n in enumerate(names):
    y = len(names) - 1 - i
    ax.barh(y + 0.18, first[n], height=0.34, color=GRAY, label="first draft" if i == 0 else None)
    ax.barh(y - 0.18, now[n], height=0.34, color=BLUE, label="now" if i == 0 else None)
    ax.text(first[n] + 15, y + 0.18, f"{first[n]:.0f}", va="center", fontsize=8, color=TEXT2)
    ax.text(now[n] + 15, y - 0.18, f"{now[n]:.0f}", va="center", fontsize=8, color=TEXT)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names[::-1])
ax.set_xlabel("us per call (HC stages run twice per layer)")
ax.set_xlim(0, 1200); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.3))
finish(ax, "stages.png", "Where the layer's time goes (per stage, traced alone)")

# 3. GEMV bandwidth by weight placement ----------------------------------------------------------------------------------
# DRAM / L1 interleaved: s15_l1_weights.json; L1 width-sharded: S15 sharded run (logged in PLAN.md)
l1w = load("s15_l1_weights.json")
rows = [("wq_b 1280x32768 (42.5 MiB)", 1280 * 32768, l1w["wq_b 1280x32768"]["DRAM"], l1w["wq_b 1280x32768"]["L1"], 29.4),
        ("sh13 5120x4608 (23.9 MiB)", 5120 * 4608, l1w["sh13 5120x4608"]["DRAM"], l1w["sh13 5120x4608"]["L1"], 37.0),
        ("wq_a 5120x1280 (6.6 MiB)", 5120 * 1280, l1w["wq_a 5120x1280"]["DRAM"], l1w["wq_a 5120x1280"]["L1"], None)]
fig, ax = plt.subplots(figsize=(8, 3.2))
for i, (lab, n, d, l, s) in enumerate(rows):
    y = len(rows) - 1 - i
    for off, us, c, name in ((0.25, d, GRAY, "DRAM"), (0, l, ORANGE, "L1 interleaved"), (-0.25, s, AQUA, "L1 width-sharded")):
        if us is None:
            continue
        gbs = n * 1.0625 / us / 1e3
        ax.barh(y + off, gbs, height=0.23, color=c, label=name if i == 0 else None)
        ax.text(gbs + 15, y + off, f"{gbs:.0f} GB/s ({us:.0f} us)", va="center", fontsize=8, color=TEXT)
ax.axvline(512, color=TEXT2, linewidth=1, linestyle="--")
ax.text(520, -0.55, "GDDR6 peak 512 GB/s", fontsize=8, color=TEXT2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlabel("effective weight bandwidth of a batch-1 GEMV, bfp8 (weight bytes / time)")
ax.set_xlim(0, 1900); ax.set_ylim(-0.75, len(rows) - 0.55); ax.legend(frameon=False, loc="lower right")
finish(ax, "gemv_placement.png", "Weights in on-chip SRAM: up to 4x faster GEMVs (usable L1: 139 MiB per card)",
       "Small GEMVs (wq_a, wkv, gate) are compute-bound on the 32-row tile: placement does not help them.")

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
finish(ax, "alternatives.png", "Every candidate measured on this card, then adopted or rejected",
       "Rejected for accuracy even when faster: bf16 gate op (wrong experts), fewer Sinkhorn iterations (not converged).")

# 5. multi-token verify (MTP) projection ----------------------------------------------------------------------------------
m = load("s19_mtp_model.json")
fig, ax = plt.subplots(figsize=(7, 3.4))
base = m["1"]["layer_us"]
for a, c in ((0.7, GRAY), (0.8, BLUE), (0.9, AQUA)):
    ks = [1, 2, 3, 4]
    sp = [base / (m[str(k)]["layer_us"] / sum(a ** i for i in range(k))) for k in ks]
    ax.plot(ks, sp, color=c, linewidth=2, marker="o", markersize=8)
    ax.text(4.08, sp[-1], f"acceptance {a}: {sp[-1]:.2f}x", va="center", fontsize=8, color=TEXT)
ax.set_xticks([1, 2, 3, 4]); ax.set_xlim(0.8, 5.0)
ax.set_xlabel("tokens verified per step (1 = plain decode)"); ax.set_ylabel("tokens/s vs plain decode")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title("MTP verify: estimate from measured costs", loc="left", fontsize=11, fontweight="bold")
fig.text(0.01, -0.03, "Measured: dense GEMVs cost the same for 1-32 rows; each extra expert +85 us; real expert overlap "
         "of consecutive tokens.\nAssumed: acceptance rate; MTP draft cost (~1 layer per draft) not included.",
         fontsize=8, color=TEXT2, ha="left", va="top")
fig.savefig(os.path.join(HERE, "mtp_projection.png")); plt.close(fig)
print("charts written to", HERE)
