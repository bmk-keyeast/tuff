"""S53: the whole model on one card on the first N tokens of a text, against the reference of ref_text.py (ideal: no activation quantization; aq: with it, as the
checkpoint is meant to run). First pass: layer by layer, the card picks the experts itself and the host loads what is missing. Second pass: the same
tokens again from the card alone, all traces in a row, timed.    python s53_model.py "korean prose" 12 [layers] [slots]"""
import faulthandler, os, sys, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, save
import ref as R
from accept import TMP, patch_small_engram
from card_model import Model
from weights import Checkpoint
faulthandler.dump_traceback_later(int(os.environ.get("DUMP_S", 1200)), exit=True)                # where it hangs, if it does
FORCE = "FORCE" in os.environ                                                                       # every layer gets the reference's input: its own error, nothing accumulates
text, N = sys.argv[1], int(sys.argv[2]); layers = int(sys.argv[3]) if len(sys.argv) > 3 else 40; slots = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
import glob; fs = sorted(glob.glob(os.path.join(TMP, f"text_{text.replace(' ', '_')}_*.pt"))); ref = torch.load(fs[-1]) if fs else None
torch.set_default_dtype(torch.float32); torch.set_num_threads(8); MM = R.import_reference(); args = R.make_args(MM); ck = Checkpoint(); patch_small_engram(ck, (1, 14)); log = lambda s: print(s, flush=True)
if ref is None:
    log("no reference yet: tokens 0, 1, .., no comparison"); ids = torch.arange(N); eng = {1: torch.zeros(N, 6144), 14: torch.zeros(N, 6144)}
else: ids, eng = ref["ids"][:N], ref["eng"]
dev = open_dev(int(os.environ.get("TRACE_MB", 640))); res = {"text": text, "tokens": N, "layers": layers, "slots": slots}
def mem(tag):
    for k in ("DRAM", "L1"):
        v = ttnn.get_memory_view(dev, getattr(ttnn.BufferType, k)); res[f"{k} {tag}"] = [v.total_bytes_allocated_per_bank * v.num_banks / 1e6, v.total_bytes_free_per_bank * v.num_banks / 1e6]
        log(f"  {k} {tag}: {res[f'{k} {tag}'][0]:.0f} MB used, {res[f'{k} {tag}'][1]:.0f} MB free, largest free block per bank {v.largest_contiguous_bytes_free_per_bank / 1e3:.0f} KB")
m = Model(dev, ck, MM, args, slots, layers=layers, head=layers == 40 or "HEAD" in os.environ, log=log); mem("weights"); m.compile(log); mem("compiled")
rel = lambda a, b: ((a - b).norm() / b.norm()).item(); err, noise, same, tot, outs, t0 = [], [], 0, 0, [], time.time()
def each(L):
    g = ttnn.to_torch(m.H[1 - L % 2]).float()[:4]; w, q = ref["ideal"]["h"][L][pos], ref["aq"]["h"][L][pos]; err[-1].append(rel(g, w)); noise[-1].append(rel(q, w)); ok[0] += set(m.experts[L]) == set(ref["ideal"]["experts"][L][pos].tolist())
picks = []; to = lambda t, dst: ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), dst)
def before(L):
    if L:
        x = torch.zeros(32, 5120); x[:4] = ref["ideal"]["h"][L - 1][pos]; p = torch.zeros(1, 3, 32, 32); p[0, 0, 0, :4] = ref["ideal"]["pre"][L - 1][pos]; to(x, m.H[L % 2]); to(p, m.PRE[L % 2])
for pos in range(N):
    err.append([]); noise.append([]); ok = [0]; n0 = m.pool.loads; t = m.step([int(ids[pos])], pos, {L: eng[L][pos:pos + 1] for L in eng}, each if ref else None, before if FORCE else None); t = t and t[0]; picks.append(m.experts); outs.append(t); same += ok[0]; tot += layers
    if ref: log(f"position {pos}: error after layers 1/10/20/30/40 " + " ".join(f"{err[-1][min(i, layers) - 1]:.4f}" for i in (1, 10, 20, 30, 40)) + f"  (aq vs ideal at the end {noise[-1][-1]:.4f})  same experts in {ok[0]}/{layers} layers" + (f"  next token {t}, ideal {int(ref['ideal']['argmax'][pos])}, aq {int(ref['aq']['argmax'][pos])}" if layers == 40 else "") + f"  loaded {m.pool.loads - n0}, {time.time() - t0:.0f} s")
    else: log(f"position {pos}: token {t}, loaded {m.pool.loads - n0}, {time.time() - t0:.0f} s, finite {bool(torch.isfinite(ttnn.to_torch(m.H[layers % 2]).float()).all())}")
res.update(loads=m.pool.loads, evictions=m.pool.evictions, outs=outs, err=err, noise=noise, same_experts=[same, tot], picks=picks, forced=FORCE)
if m.pool.evictions == 0 and not FORCE:
    m.reset(); ts, again, missed = [], [], 0
    for pos in range(N):
        t = time.perf_counter(); k, miss = m.fast([int(ids[pos])], pos, {L: eng[L][pos:pos + 1] for L in eng}); k = k and k[0]; ts.append(time.perf_counter() - t); again.append(k); missed += len(miss)
    n = 20; t = time.perf_counter()
    for _ in range(n): [m._run(k) for k in m.tid]
    ttnn.synchronize_device(dev); chain = (time.perf_counter() - t) / n
    res.update(fast_ms=[v * 1e3 for v in ts], fast_same=again == outs, fast_missed=missed, chain_ms=chain * 1e3); log(f"second pass: same tokens {again == outs}, missed {missed}, {sorted(ts)[N // 2] * 1e3:.1f} ms per token with the host's part; traces alone {chain * 1e3:.2f} ms")
if ref and layers == 40: log(f"next tokens: {sum(a == int(b) for a, b in zip(outs, ref['ideal']['argmax']))} of {N} as the ideal reference, {sum(a == int(b) for a, b in zip(outs, ref['aq']['argmax']))} as aq; ideal and aq agree on {int((ref['ideal']['argmax'][:N] == ref['aq']['argmax'][:N]).sum())}")
save(f"s53_model_{text.replace(' ', '_')}_{N}" + (f"_{layers}layers" if layers < 40 else "") + "_forced" * FORCE + ".json", res); ttnn.close_device(dev)
