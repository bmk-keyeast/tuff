"""S33 (host only): would SRAM work as an expert cache? Real routes of the 40-layer model (accept.py, 4 texts x 320 tokens): hit rates of an
LRU cache and of a fixed set of popular experts per layer, and how many distinct experts T tokens need, consecutive or from
different texts. Popular sets are chosen on one half of each text and tested on the other."""
import glob, json, os, sys, torch
D = os.path.join(os.environ.get("DS4_TMP", "/mnt/data500/dsv41-accept"), "routes"); res = {}
Ls = sorted(int(os.path.basename(f)[:-3]) for f in glob.glob(D + "/*.pt")); R = {L: torch.load(f"{D}/{L}.pt").long() for L in Ls}
mean = lambda v: sum(v) / len(v)
print("layers", Ls[0], "..", Ls[-1], " tokens", R[Ls[0]].shape[0] * R[Ls[0]].shape[1])
def lru(seq, cap):
    c, hit, n = [], 0, 0
    for row in seq.tolist():
        for e in row:
            n += 1
            if e in c: hit += 1; c.remove(e)
            c.append(e)
        c = c[-cap:] if len(c) > cap else c
    return hit / n
for cap in (6, 12, 24, 48):
    h = mean([mean([lru(r[i], cap) for i in range(4)]) for r in R.values()])
    st = []
    for r in R.values():
        a, b = r[:, :160].reshape(-1), r[:, 160:].reshape(-1); top = torch.bincount(a, minlength=384).topk(cap).indices; st.append(torch.isin(b, top).float().mean().item())
    res[f"cache {cap}"] = dict(lru=h, popular=mean(st)); print(f"{cap:3d} experts per layer ({cap * 20:4d} MB): LRU hits {h:.1%}, popular set hits {mean(st):.1%}")
for T in (2, 3, 4, 5, 6, 8, 16):
    con = mean([mean([len(set(r[i, s:s + T].flatten().tolist())) for i in range(4) for s in range(64, 320 - T, T)]) for r in R.values()])
    mix = mean([mean([len(set(r[:min(4, T), s:s + max(1, T // 4)].flatten().tolist())) for s in range(64, 300, 8)]) for r in R.values()]) if T in (2, 4, 8, 16) else None
    res[f"T{T}"] = dict(consecutive=con, four_texts=mix); print(f"{T:2d} tokens need of {6 * T:2d} experts: consecutive {con:5.1f} distinct;  " + (f"spread over {min(4, T)} different texts {mix:5.1f}" if mix else ""))
json.dump(dict(layers=Ls, **res), open(os.path.join(os.path.dirname(__file__), "..", "results", "s33_expert_cache.json"), "w"), indent=1)
