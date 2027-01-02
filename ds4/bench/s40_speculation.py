"""S40 (host only, an estimate built from measured parts): does DSpark speculation pay on this engine? Time of one pass through the whole model with
1 + n tokens, plus the draft pass, over the tokens it yields at the measured acceptance. Layers run one after another, all weights on cards (about 16 cards'
worth of DRAM), no card-to-card transfer, no wait for the host's engram lookups: an upper bound for speed, a fair basis for the ratio."""
import json, os
D = os.path.join(os.path.dirname(__file__), "..", "results"); J = lambda n: json.load(open(os.path.join(D, n)))
win, comp, head, src, dl, sh, idx = J("s26_multitoken.json"), J("s39_multitoken_compressed.json"), J("s36_head.json"), J("s37_source_layer.json"), J("s35_draft_layer.json"), J("s38_head_time.json"), J("s31_indexer.json")
eng = J("s41_engram.json"); acc = J("accept_dspark.json"); h43 = J("s45_head.json"); H = lambda T: h43["T1"]["us"] + (T - 1) * (h43["T5"]["us"] - h43["T1"]["us"]) / 4; AM = head["argmax of 1 row"]["us"]; res = {}
grow = {1: 1, 2: idx["T2 n4096"]["us"] / idx["T1 n4096"]["us"], 4: idx["T4 n4096"]["us"] / idx["T1 n4096"]["us"]}; grow[3] = (grow[2] + grow[4]) / 2; grow[5] = grow[4] + grow[4] - grow[3]
def target(T): return 2 * win[f"T{T}"]["us"] + 38 * comp[f"T{T}"]["us"] + 4 * src["kv_and_index_source_us"] + 4 * src["index_source_us"] + 8 * src["indexer_op_us"] * (grow[T] - 1) + sum(eng[f"layer {L}" + (f" T{T}" if T > 1 else "")]["us"] for L in (1, 14)) + H(T)
def draft(h): return dl["main_proj"] + 3 * dl["layer, 12 experts"] + h + 5 * (head["markov head (256 -> vocabulary)"]["us"] + AM)
heads = {"draft": sh["bfp4 block 4 LoFi"]}          # drafts are verified anyway: the bfp4 copy of the head alone
print("whole model, us per pass:", {T: round(target(T)) for T in range(1, 6)}, " draft pass:", {k: round(draft(v)) for k, v in heads.items()})
res["target_us"] = {T: target(T) for T in range(1, 6)}; res["draft_us"] = {k: draft(v) for k, v in heads.items()}; res["plain_tokens_per_s"] = 1e6 / target(1)
for text, a in acc.items():
    for k, h in heads.items():
        tps = [1e6 / target(1)] + [1e6 * a["tokens_per_step"][n] / (target(n + 1) + draft(h)) for n in range(1, 5)]; b = max(range(5), key=lambda n: tps[n])
        res[f"{text} | {k}"] = dict(speedup=[t / tps[0] for t in tps], best_drafts=b); print(f"{text:20s} {k}: speed-up with 0..4 drafts " + " ".join(f"{t / tps[0]:.2f}" for t in tps) + f"   best {b}: {tps[b] / tps[0]:.2f}x")
# how many drafts to verify, decided step by step from DSpark's own confidence head: the count with the best expected gain at the current token rate. `conf` holds
# per start position the 5 confidences and the outcomes seen on the text (an outcome nobody saw, because the text left the greedy path, counts as its confidence).
tt, dr = {T: target(T) for T in range(1, 6)}, draft(heads["draft"])
def got(c, o, n):
    s = t = 1.0
    for i in range(n): s *= float(o[i]) if i < len(o) else c[i]; t += s
    return t
rows = J("accept_conf.json")
for text in list(rows) + ["all"]:
    R = sum(rows.values(), []) if text == "all" else rows[text]; fixed = {n: sum(got(c, o, n) for c, o in R) / len(R) / (tt[n + 1] + dr) for n in range(1, 5)}; b = max(fixed, key=fixed.get); lam = fixed[b]
    for _ in range(20):
        tok = tim = 0.0; hist = [0] * 5
        for c, o in R:
            e = s = 1.0; best, bv = 0, 1 - lam * tt[1]
            for n in range(1, 5):
                s *= c[n - 1]; e += s
                if e - lam * tt[n + 1] > bv: bv, best = e - lam * tt[n + 1], n
            tok += got(c, o, best); tim += tt[best + 1] + dr; hist[best] += 1
        lam = tok / tim
    res[f"{text} | confidence"] = dict(speedup=lam * tt[1], fixed=fixed[b] * tt[1], fixed_drafts=b, steps_with_0_to_4_drafts=hist)
    print(f"{text:20s} fixed {b} drafts {fixed[b] * tt[1]:.2f}x, by confidence {lam * tt[1]:.2f}x = {lam * 1e6:.1f} tok/s   steps with 0..4 drafts {hist}")
json.dump(res, open(os.path.join(D, "s40_speculation.json"), "w"), indent=1)
