"""S59 (host only): tokens per second of the whole-model engine with speculative decoding: step times measured in the engine (S58, host included), drafts right as often as in accept.py
(1257 tokens of four texts), number of drafts by confidence as engine/session.py decides it. Every expert on the card."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "results"); sys.path.insert(0, os.path.join(H, "..", "engine")); from session import how_many
J = lambda n: json.load(open(os.path.join(D, n))); s = J("s58_step_parts_korean_prose.json"); cost = [s[f"{n} tokens"]["ms"] for n in (1, 2, 3, 4)]; draft = s["parts_ms, 8 threads"]["draft, all"]; plain = sorted(J("s53_model_korean_prose_12.json")["fast_ms"])[6]; rows = J("accept_conf.json"); res = dict(cost_ms=cost, draft_ms=draft, plain_ms=plain)
def got(c, o, n):                                                     # expected tokens of a step; an outcome nobody saw (the text left the greedy path) counts as its confidence
    t = p = 1.0
    for i in range(n): p *= float(o[i]) if i < len(o) else c[i]; t += p
    return t
for text in [*rows, "all"]:
    R = sum(rows.values(), []) if text == "all" else rows[text]; out = {}
    for name, pick in (("always 3", lambda c, r: 3), ("by confidence", lambda c, r: how_many(c, cost, r))):
        rate = 2 / 60
        for _ in range(20):
            tok = ms = 0.0
            for c, o in R: n = pick(c, rate); tok += got(c, o, n); ms += cost[n] + draft
            rate = tok / ms
        out[name] = dict(tok_s=1e3 * rate, speedup=rate * plain, tokens_per_step=tok / len(R), ms_per_step=ms / len(R))
    res[text] = out; print(f"{text:20s}" + "   ".join(f"{k}: {v['tok_s']:.1f} tok/s ({v['speedup']:.2f}x, {v['tokens_per_step']:.2f} per step)" for k, v in out.items()))
json.dump(res, open(os.path.join(D, "s59_speed_in_engine.json"), "w"), indent=1)
