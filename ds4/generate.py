"""The card continues texts by itself: the whole model on one p150a (engine/card_model.py), greedy, with DSpark's drafts (engine/draft.py): up to 4 tokens per step. Experts that are
not on the card are read when a token wants them (least recently used ones leave), the engram rows of each token come by HTTP range from the public checkpoint.

    PYTHONPATH=<dir with tokenizers 0.22> [SPEC=0] [CHECK=1] [COST=ms with 0,1,2,3 drafts] python generate.py 24 "대한민국의 수도는" "def fibonacci(n):" """
import os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "engine"), os.path.join(HERE, "bench"), HERE]
import ttnn
import ref as R
from accept import RangeRows, patch_small_engram
from card_model import Model
from common import open_dev, save
from weights import ROOT, Checkpoint


class EngramRows:
    """rows(ids) -> {layer: [6144]} for the last token of ids"""

    def __init__(self, ck, args):
        import json
        from engram import EngramLayout, NgramHashState
        from tokenizers import Tokenizer
        full = json.load(open(os.path.join(ROOT, "inference", "config.json")))
        ea = type("E", (), dict(vars(args), engram_layer_ids=full["engram_layer_ids"], engram_num_embeddings=full["engram_num_embeddings"]))
        tok = self.tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer.json"))

        class Tok:
            backend_tokenizer = tok

            def __len__(self):
                return tok.get_vocab_size(with_added_tokens=True)
        self.lay = EngramLayout.from_args(ea); self.st = NgramHashState(ea, self.lay, Tok()); self.rr = RangeRows(ck)

    def __call__(self, ids, first=0):
        """{layer: [len(ids) - first, 6144]}, the whole text hashed again each time (microseconds next to the download)"""
        h = self.st(torch.tensor(ids)[None], 0)[0][first:]; out = {}
        for li, L in enumerate(self.lay.layer_ids):
            u, inv = h[:, li].reshape(-1).unique(return_inverse=True); w, s = (self.rr.rows(f"layers.{L}.engram.embed.{n}", u)[0] for n in ("weight", "scale")); s = R.pow2(s)
            out[L] = (w.view(torch.float8_e4m3fn).float().unflatten(-1, (s.shape[1], -1)) * s[..., None]).flatten(-2).bfloat16().float()[inv].view(h.shape[0], -1)
        return out


def how_many(conf, cost, rate):
    """Drafts worth checking: the count whose expected tokens (1 + c1 + c1 c2 + ..) minus the time they take at the current rate [tokens / ms] is largest. cost[k]: ms of a step with k drafts"""
    best, gain, e, s = 0, 1 - rate * cost[0], 1.0, 1.0
    for k in range(1, len(cost)):
        s *= conf[k - 1]; e += s
        if e - rate * cost[k] > gain: best, gain = k, e - rate * cost[k]
    return best


def decode(m, rows, ids, n, T, spec, say, cost=None):
    """Greedy from ids on for n tokens; spec: the draft layers' tokens go along as the step's further tokens and stay as far as the model itself would have said them.
    cost: ms of a step with 0, 1, .. drafts; then DSpark's confidence decides how many go along (else always T - 1). Every step runs twice: `step` loads the experts it misses, then `fast` and the draft pass are timed with all of them on the card."""
    m.reset(); ids, P, pos, kept, drafts, log, rate = list(ids), len(ids), 0, None, [], [], 2 / 60; text = rows.tok.decode
    while len(ids) < P + n and ids[-1] != 1:
        gen = pos >= P - 1; toks = [ids[pos]] + drafts[:how_many(m.draft.conf, cost, rate) if cost and drafts else T - 1] if gen else ids[pos:min(pos + T, P)]; rw = rows(ids[:pos] + toks, pos); l0, t = m.pool.loads, time.time()
        out = m.step(toks, pos, rw, kept=kept); load_s = time.time() - t; t = time.perf_counter(); o2, miss = m.fast(toks, pos, rw, kept=kept, again=True); ms = (time.perf_counter() - t) * 1e3; k = len(toks)
        if gen: k = 1 + next((i for i in range(len(toks) - 1) if toks[i + 1] != out[i]), len(toks) - 1); ids += out[:k]
        elif pos + k == P: ids.append(out[k - 1])
        dms = 0.0
        if spec:
            drafts = m.draft(ids[pos + k], pos, k); t = time.perf_counter(); d2 = m.draft(ids[pos + k], pos, k, load=False); dms = (time.perf_counter() - t) * 1e3; assert d2 == drafts
        log.append(dict(pos=pos, gen=gen, given=len(toks), kept=k, ms=ms, draft_ms=dms, load_s=load_s, loaded=m.pool.loads - l0, missed_again=len(miss), same_again=o2[:len(toks)] == out[:len(toks)]))
        say(f"{pos}: {text(toks)!r} -> kept {k} of {len(toks)}, {ms:.1f} + {dms:.1f} ms, {log[-1]['loaded']} experts loaded in {load_s:.1f} s{'' if log[-1]['same_again'] else '  REPEAT DIFFERS'}{f'  {len(miss)} layers missed again' if miss else ''}"); pos += k; kept = k
        if gen and cost: g = [v for v in log if v["gen"]]; rate = (sum(v["kept"] for v in g) + 4) / (sum(v["ms"] for v in g) + 120)        # starts at 2 tokens per 60 ms
    g = [v for v in log if v["gen"]]; new = sum(v["kept"] for v in g); ms = sum(v["ms"] + v["draft_ms"] for v in g); r = dict(ids=ids, text=text(ids[1:]), new=new, steps=len(g), ms_per_step=ms / len(g), tokens_per_step=new / len(g), tok_s_all_on_card=1e3 * new / ms, log=log)
    say(f"TEXT ({'speculative' if spec else 'plain'}): {r['text']!r}\n{new} tokens in {len(g)} steps, {r['tokens_per_step']:.2f} per step, {r['ms_per_step']:.1f} ms per step: {r['tok_s_all_on_card']:.1f} tok/s with every expert on the card"); return r


def main(n, *prompts):
    """SPEC=0: one token per step, no draft layers. CHECK=1: the plain text from the same engine as well"""
    spec, check, slots = int(os.environ.get("SPEC", 1)), int(os.environ.get("CHECK", 0)), int(os.environ.get("SLOTS", 1150)); T = 4 if spec else 1; t0 = time.time(); say = lambda s: print(s, flush=True)
    torch.set_default_dtype(torch.float32); torch.set_num_threads(8); M = R.import_reference(); args = R.make_args(M); ck = Checkpoint(); patch_small_engram(ck, (1, 14)); rows = EngramRows(ck, args)
    dev = open_dev(int(os.environ.get("TRACE_MB", 700))); m = Model(dev, ck, M, args, slots, log=say, tokens=T, drafts=bool(spec)); m.compile(lambda s: None); res = dict(T=T, slots=slots, startup_s=time.time() - t0, runs=[]); say(f"ready after {res['startup_s']:.0f} s")
    cost = [float(v) for v in os.environ["COST"].split(",")] if os.environ.get("COST") else None; res["cost"] = cost
    for p in prompts:
        ids = [0] + rows.tok.encode(p, add_special_tokens=False).ids; r = dict(prompt=p, **{("speculative" if spec else "plain"): decode(m, rows, ids, n, T, spec, say, cost)}); res["runs"].append(r)
        if check and spec:
            q = r["plain_same_engine"] = decode(m, rows, ids, n, T, False, lambda s: s.startswith("TEXT") and say(s)); a, b = r["speculative"]["ids"], q["ids"]; k = min(len(a), len(b)); r["same_text"] = a[:k] == b[:k]; say(f"same text as one token at a time: {r['same_text']}")
        save("generate.json" if spec else "generate_plain.json", res)
    ttnn.close_device(dev)


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:])
