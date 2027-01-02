"""S54: where the card and the reference pick different experts, was it a tie? From the results of S53: the forced run (every layer on the reference's input) gives each
layer's own error; the reference's scores give the distance between the experts that were swapped. The yardstick is what the checkpoint's own activation quantization
does to the same scores. Host only.    python s54_ties.py "korean prose" 12"""
import json, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); from accept import TMP
text, N = sys.argv[1], int(sys.argv[2]); t = text.replace(" ", "_"); R_ = os.path.join(os.path.dirname(__file__), "..", "results"); import glob
ref = torch.load(sorted(glob.glob(os.path.join(TMP, f"text_{t}_*.pt")))[-1]); sc, want = ref["ideal"]["scores"], ref["ideal"]["experts"]; out = {}; q = lambda v, p: float(torch.tensor(v).quantile(p)) if v else None
noise = torch.stack([(ref["aq"]["scores"][L] - sc[L])[:N] for L in range(40)]).abs(); gap67 = torch.stack([(lambda v: v[:, 5] - v[:, 6])(sc[L][:N].topk(7).values) for L in range(40)])
aq_diff = sum(set(ref["aq"]["experts"][L][p].tolist()) != set(want[L][p].tolist()) for L in range(40) for p in range(N))
for mode in ("forced", "free"):
    f = os.path.join(R_, f"s53_model_{t}_{N}" + ("_forced" if mode == "forced" else "") + ".json")
    if not os.path.exists(f): continue
    r = json.load(open(f))
    if "picks" not in r: continue
    same, diff, gaps, worst = [], [], [], []
    for p in range(N):
        for L in range(40):
            a, b = set(r["picks"][p][L]), set(want[L][p].tolist()); e = r["err"][p][L]
            if a == b: same.append(e); continue
            g = float(sc[L][p][list(b - a)].max() - sc[L][p][list(a - b)].min()); diff.append(e); gaps.append(g); worst.append((g, p, L, len(b - a), e))
    out[mode] = dict(layers=N * 40, different=len(diff), err_same=dict(median=q(same, .5), p99=q(same, .99), max=max(same)), err_different=dict(median=q(diff, .5), max=max(diff, default=None)), score_gap=dict(median=q(gaps, .5), max=max(gaps, default=None)))
    print(mode, json.dumps(out[mode])); print("  largest gaps (gap, position, layer, experts swapped, error):", [(round(g, 4), p, L, n, round(e, 4)) for g, p, L, n, e in sorted(worst, reverse=True)[:8]])
    if mode == "forced": print("  error by layer, median over tokens with the same experts, x 1e-4:", [round(1e4 * (q([r["err"][p][L] for p in range(N) if set(r["picks"][p][L]) == set(want[L][p].tolist())], .5) or -1e-4)) for L in range(40)])
out["reference"] = dict(gap_6th_7th_median=float(gap67.median()), share_of_gaps_below_0_01=float((gap67 < 0.01).float().mean()), aq_changes_scores_by_median=float(noise.median()), aq_changes_experts_in=aq_diff)
print("reference", json.dumps(out["reference"])); json.dump(out, open(os.path.join(R_, f"s54_ties_{t}_{N}.json"), "w"), indent=1)
