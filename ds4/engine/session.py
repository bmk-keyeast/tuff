"""One conversation on the whole-model engine: prefill, then speculative decoding with DSpark's drafts. The caches stay on the card, so a next turn that only adds to the text
pays for the added tokens alone."""
import torch

EOS = 1


def how_many(conf, cost, rate):
    """Drafts worth checking: the count whose expected tokens (1 + c1 + c1 c2 + ..) minus the time they take at the current rate [tokens / ms] is largest. cost[k]: ms of a step with k drafts"""
    best, gain, e, s = 0, 1 - rate * cost[0], 1.0, 1.0
    for k in range(1, len(cost)):
        s *= conf[k - 1]; e += s
        if e - rate * cost[k] > gain: best, gain = k, e - rate * cost[k]
    return best


def sampler(temperature=0.0, top_p=1.0, seed=None):
    """(ids [K], exact logits [K]) of the head's best K tokens -> token. Drafts are checked against the token drawn here, so they change the speed and never the distribution."""
    if temperature <= 0: return lambda ids, lg: int(ids[lg.argmax()])
    g = torch.Generator()
    if seed is not None: g.manual_seed(seed)
    else: g.seed()

    def pick(ids, lg):
        p, o = (lg.double() / temperature).softmax(0).sort(descending=True); p[(p.cumsum(0) - p) >= top_p] = 0
        return int(ids[o[torch.multinomial(p, 1, generator=g)]])
    return pick


class Session:
    def __init__(self, model, rows, cost=None):
        """rows(ids, first) -> engram rows of the tokens from `first` on; cost: see how_many (None: always as many drafts as fit)"""
        self.m, self.rows, self.cost, self.past, self.kept, self.drafts, self.busy = model, rows, cost, [], None, [], True; model.reset(); self.stats = {}

    def _step(self, toks, pos, rw):
        """the whole chain at once if the step before missed nothing, else layer by layer, which loads what is missing"""
        m = self.m; l0 = m.pool.loads; again = False
        if not self.busy: out, miss = m.fast(toks, pos, rw, kept=self.kept); again = bool(miss)
        if self.busy or again: out = m.step(toks, pos, rw, kept=self.kept, again=again)
        self.busy = m.pool.loads > l0
        return out

    def generate(self, ids, n, pick=None, stop=(EOS,)):
        """Yields lists of new tokens (1 .. T at a time), up to n, the stop token included; an empty list after each step that only read the prompt, so that the caller can stop there."""
        m, T, pick = self.m, self.m.T, pick or sampler(); ids, P = list(ids), len(ids); pos = len(self.past)
        if ids[:pos] != self.past or pos >= P: m.reset(); self.past, self.kept, self.busy, pos = [], None, True, 0
        self.stats = s = dict(prompt=P, reused=pos, done=pos, new=0, loaded=0, steps=0, drafts=0, accepted=0, loads=m.pool.loads); new, rate, self.drafts = 0, 2 / 60, []
        while new < n:
            gen = pos == len(ids) - 1; d = self.drafts[:how_many(m.draft.conf, self.cost, rate) if self.cost and self.drafts else T - 1] if gen else []
            toks = [ids[pos]] + d if gen else ids[pos:pos + T]; self._step(toks, pos, self.rows(ids[:pos] + toks, pos)); last = pos + len(toks) >= len(ids); k, out = len(toks), []
            if gen or last:                                              # the tokens drawn after each position, as long as the drafts are what was drawn
                k = len(toks) if not gen else 0; i = k - 1 if not gen else 0
                while True:
                    out.append(pick(m.logits[0][i], m.logits[1][i])); i += 1
                    if not gen: break
                    k = i
                    if out[-1] in stop or i == len(toks) or toks[i] != out[-1]: break
                s["steps"] += 1; s["drafts"] += len(d); s["accepted"] += len(out) - 1; out = out[:n - new]; k = min(k, max(len(out), 1)) if gen else k
            self.past = ids[:pos] + toks[:k]; ids = ids + out if out else ids; self.kept = k; new += len(out); nxt = ids[pos + k]
            if m.draft: self.drafts = m.draft(nxt, pos, k)
            pos += k; s.update(done=pos, new=new, loaded=m.pool.loads - s["loads"])
            yield out
            if out and out[-1] in stop: return
