"""S58: where a whole-model step of T = 4 tokens spends its time, with every expert on the card, and what a step with fewer tokens costs (the missing ones repeat the last token and
so want no further experts). Real tokens of a reference text. Also the draft pass.
    python s58_step_parts.py "korean prose" """
import glob, os, sys, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, save
import ref as R
from accept import TMP, patch_small_engram
from card_model import Model
from weights import Checkpoint
text = sys.argv[1]; torch.set_default_dtype(torch.float32); torch.set_num_threads(8); M = R.import_reference(); args = R.make_args(M); ck = Checkpoint(); patch_small_engram(ck, (1, 14)); ref = torch.load(sorted(glob.glob(os.path.join(TMP, f"text_{text.replace(' ', '_')}_*.pt")))[-1])
dev = open_dev(700); m = Model(dev, ck, M, args, 1150, tokens=4, drafts=True); m.compile(lambda s: None); print("ready", flush=True); ids = [int(v) for v in ref["ids"]]; eng = ref["eng"]; res = {}
rows = lambda a, n: {L: v[a:a + n] for L, v in eng.items()}; now = time.perf_counter; med = lambda v: sorted(v)[len(v) // 2] * 1e3
m.step(ids[:4], 0, rows(0, 4)); m.draft(ids[4], 0, 4); N = 9
for n in (1, 2, 3, 4):
    a, r = ids[4:4 + n], rows(4, n); m.step(a, 4, r, kept=4, again=n > 1); e = sum(map(len, m.experts)) / 40; w = []
    for _ in range(N): t = now(); o, miss = m.fast(a, 4, r, kept=4, again=True); w.append(now() - t); assert not miss
    res[f"{n} tokens"] = dict(ms=med(w), least=min(w) * 1e3, experts=e); print(n, "tokens:", res[f"{n} tokens"], flush=True)
for nt in (8, 1):                                                    # torch's threads on the host
    torch.set_num_threads(nt); parts = {}; tick = lambda k, t: (parts.setdefault(k, []).append(now() - t), now())[1]
    for _ in range(N):                                                   # the same step in pieces, waiting for the card after each
        t = now(); m.put(a, 4, r, 4); t = tick("put (host)", t); ttnn.synchronize_device(dev); t = tick("put (wait)", t); m._run("input", True); t = tick("input trace", t)
        for L in range(40): m._run(L)
        ttnn.synchronize_device(dev); t = tick("40 layers", t); m._run("head", True); t = tick("head trace", t); i = ttnn.to_torch(m.out[0]); t = tick("read ids", t); lg = ttnn.to_torch(m.out[1]); t = tick("read logits", t); p = ttnn.to_torch(m.all); t = tick("read picks", t)
        m.draft(ids[8], 4, 4, load=True); t = tick("draft, all", t); m._run("draft", True); tick("draft trace", t)
    w = []
    for _ in range(N): t = now(); m.fast(a, 4, r, kept=4, again=True); w.append(now() - t)
    parts["the same step by fast()"] = w; res[f"parts_ms, {nt} threads"] = {k: med(v) for k, v in parts.items()}; print(nt, "threads:", res[f"parts_ms, {nt} threads"], flush=True)
save(f"s58_step_parts_{text.replace(' ', '_')}.json", res); ttnn.close_device(dev)
