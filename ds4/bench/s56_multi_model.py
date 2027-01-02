"""S56: the whole model with T tokens per step, as speculative decoding drives it: each step gets T tokens of which only the first few are the text's; the next step starts after
those. What the text's tokens give must be what the reference gives (ref_text.py), whatever junk ran beside them. Then the time of such a step.
    python s56_multi_model.py "korean prose" 12 4 [slots]"""
import faulthandler, glob, os, sys, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, save
import ref as R
from accept import TMP, patch_small_engram
from card_model import Model
from weights import Checkpoint
faulthandler.dump_traceback_later(int(os.environ.get("DUMP_S", 1200)), exit=True)
text, N, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); slots = int(sys.argv[4]) if len(sys.argv) > 4 else 1200; layers = int(os.environ.get("LAYERS", 40)); ref = torch.load(sorted(glob.glob(os.path.join(TMP, f"text_{text.replace(' ', '_')}_*.pt")))[-1]); ids, eng, I, Q = ref["ids"], ref["eng"], ref["ideal"], ref["aq"]
torch.set_default_dtype(torch.float32); torch.set_num_threads(8); MM = R.import_reference(); args = R.make_args(MM); ck = Checkpoint(); patch_small_engram(ck, (1, 14)); log = lambda s: print(s, flush=True); dev = open_dev(int(os.environ.get("TRACE_MB", 640)))
m = Model(dev, ck, MM, args, slots, layers=layers, head=layers == 40, log=log, tokens=T); m.compile(log); rel = lambda a, b: ((a - b).norm() / b.norm()).item(); res = dict(text=text, T=T, layers=layers, steps=[]); pos = 0; t0 = time.time(); outs = []
for k in ([3, 4, 1, 2] * N)[:N]:
    k = min(k, N - pos, T)
    if k == 0: break
    junk = [(pos * 7 + 3 * j) % len(ids) for j in range(T - k)]; at = [*range(pos, pos + k), *junk]; rows = {L: v[at] for L, v in eng.items()}; err = [[] for _ in range(k)]; kept = m.kept if pos == 0 else k0
    def each(L):
        g = ttnn.to_torch(m.H[1 - L % 2]).float()
        for t in range(k): err[t].append(rel(g[4 * t:4 * t + 4], I["h"][L][pos + t]))
    o = m.step([int(ids[i]) for i in at], pos, rows, each, kept=kept); t1 = time.perf_counter(); f, miss = m.fast([int(ids[i]) for i in at], pos, rows, kept=kept, again=True); ms = (time.perf_counter() - t1) * 1e3
    res["steps"].append(dict(pos=pos, kept=k, err=err, experts=[len(e) for e in m.experts], fast_ms=ms, fast_missed=len(miss), fast_same=f == o)); outs += (o or [None] * T)[:k]
    log(f"position {pos}, {k} of {T} kept: error after 1/10/20/30/40 layers " + " | ".join(" ".join(f"{e[min(i, layers) - 1]:.4f}" for i in (1, 10, 20, 30, 40)) for e in err) + (f"  tokens {o[:k]} ideal {I['argmax'][pos:pos + k].tolist()} aq {Q['argmax'][pos:pos + k].tolist()}" if o else "") + f"  experts per layer {sum(map(len, m.experts)) / layers:.1f}, again at once: {ms:.1f} ms, same {f == o}, missed {len(miss)}  ({time.time() - t0:.0f} s)")
    pos += k; k0 = k
n = 20; t = time.perf_counter()
for _ in range(n): [m._run(k) for k in m.tid]
ttnn.synchronize_device(dev); res["chain_ms"] = (time.perf_counter() - t) / n * 1e3; log(f"traces alone {res['chain_ms']:.2f} ms")
if layers == 40: res.update(outs=outs, as_ideal=sum(a == int(b) for a, b in zip(outs, I["argmax"])), as_aq=sum(a == int(b) for a, b in zip(outs, Q["argmax"]))); log(f"next tokens: {res['as_ideal']} of {pos} as the ideal reference, {res['as_aq']} as aq; experts loaded {m.pool.loads}, replaced {m.pool.evictions}")
save(f"s56_multi_{text.replace(' ', '_')}_T{T}" + (f"_{layers}layers" if layers < 40 else "") + ".json", res); ttnn.close_device(dev)
