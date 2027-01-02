"""S57: DSpark's draft pass on the card (engine/draft.py) without the main model: the reference's main hidden states go in as a step of T main tokens would leave them, some of
them rejected, and the drafts come out. Against accept.py's drafts of the same positions (with activation quantization, which the card does not do).
    python s57_draft.py "korean prose" 160 4"""
import os, sys, time, torch, ttnn
from types import SimpleNamespace as NS
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, save
import ref as R
from accept import TMP, sequences
from draft import Drafter
from expert_pool import ExpertPool
from head_ops import Head
from layer import Cfg, tile
from native_ops import XS
from weights import Checkpoint
text, N, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); torch.set_default_dtype(torch.float32); torch.set_num_threads(8); MM = R.import_reference(); args = R.make_args(MM); ck = Checkpoint()
mh = torch.load(TMP + "/main.pt", mmap=True)[text]["mh"].float(); dr = torch.load(TMP + "/drafts.pt")[text]["drafts"]; st = torch.load(TMP + "/draft_states.pt", mmap=True)[text]; ideal = torch.load(TMP + "/draft_ideal.pt")[text]; am = torch.load(TMP + "/main.pt", mmap=True)[text]["argmax"]; acc = lambda g, p: next((i for i in range(3) if g[i] != int(am[p + 1 + i])), 3); ids = sequences(320)[1][text]; dev = open_dev(200); kept = {}
def share(o, a, key):
    if key in kept: ttnn.deallocate(getattr(o, a)); setattr(o, a, kept[key])
    else: kept[key] = getattr(o, a)
cfg = Cfg(dev); m = NS(args=args, dev=dev, ck=ck, cfg=cfg, T=T, n=40, pool=ExpertPool(dev, ck, 43, 384), embed=ck.raw("embed.weight").clone(), share=share, head=Head(cfg, ck.raw("head.weight"), tokens=T)); tid = {}
m._run = lambda k, wait: ttnn.execute_trace(dev, tid[k], cq_id=0, blocking=wait); d = Drafter(m, MM, 5); d._pass(); d.reset(); tid["draft"] = ttnn.begin_trace_capture(dev, cq_id=0); d._pass(); ttnn.end_trace_capture(dev, tid["draft"], cq_id=0); d.reset(); print("ready", flush=True)
pos, same, first3, tot, errs, res = 0, 0, 0, 0, [], dict(text=text, T=T); torch.manual_seed(1); ei, si, hits, cerr = [], 0, [0, 0, 0], []
for k in ([4, 1, 3, 2, 4, 4, 2] * N):
    k = min(k, T)
    if pos + k + 1 >= N: break
    X = torch.zeros(3, 32, 5120)
    for t in range(T): X[:, t] = mh[pos + t if t < k else int(torch.randint(len(mh), (1,)))].view(3, 5120)               # then rejected tokens: junk
    for i, L in enumerate(sorted(d.mh)): ttnn.copy_host_to_device_tensor(ttnn.from_torch(X[i] * 2.0 ** -XS, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), d.mh[L])
    p = pos + k - 1; got = d(int(ids[p + 1]), pos, k)
    if p >= 1:
        same5 = [a == b for a, b in zip(got, ideal["drafts"][p - 1].tolist())]; n5 = 1 + next((i for i, v in enumerate(same5) if not v), 4); cerr += [abs(a - b) for a, b in zip(d.conf[:n5], ideal["conf"][p - 1][:n5].tolist())]
        w = dr[p - 1].tolist(); g, r = ttnn.to_torch(d.x).float()[:5], st["x"][p - 1]; errs.append(((g - r).norm() / r.norm()).item()); same += sum(a == b for a, b in zip(got, w)); first3 += got[:3] == w[:3]; tot += 1
        wi = ideal["drafts"][p - 1].tolist(); r = ideal["x"][p - 1]; ei.append(((g - r).norm() / r.norm()).item()); si += sum(a == b for a, b in zip(got, wi)); hits = [h + acc(v, p) for h, v in zip(hits, (got, wi, w))]
    pos += k
n = 30; t = time.perf_counter()
for _ in range(n): m._run("draft", False)
ttnn.synchronize_device(dev); us = (time.perf_counter() - t) / n * 1e6; q = torch.tensor(errs); res.update(passes=tot, drafts_same=same / (5 * tot), first3_same=first3 / tot, err_median=q.median().item(), err_first=errs[:5], err_last=errs[-5:], conf_error=dict(mean=sum(cerr) / len(cerr), max=max(cerr), n=len(cerr)), err_ideal_median=torch.tensor(ei).median().item(), same_as_ideal=si / (5 * tot), accepted_of_3=dict(zip(("card", "ideal", "aq"), (h / tot for h in hits))), us=us, positions=pos, loads=m.pool.loads, experts=sum(map(len, d.experts()[0])) / 3)
print({k: v for k, v in res.items()}, flush=True); save(f"s57_draft_{text.replace(' ', '_')}.json", res); ttnn.close_device(dev)
