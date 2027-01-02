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
json.dump(res, open(os.path.join(D, "s40_speculation.json"), "w"), indent=1)
