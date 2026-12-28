"""How much accuracy each card weight format costs on the real Muse Glimmer 1.5 30B: the checkpoint streamed layer by
layer over HTTP (glimmer/gref.py's forward pass, nothing on disk), all formats against bf16 on the same text.

    python glimmer/ppl.py --formats bf16,int4,bfp4 [--tokens 512] [--layers 52]      # -> results/glimmer_ppl.<tag>.json

    bf16      the checkpoint
    int4      Meta's quantization-aware INT4 checkpoint, exact (group 256, fp16 scale and offset)
    bfp4      bf16 -> TT bfp4_b as tt-metal packs it (one exponent per 16 outputs of an input)
    qbfp4     int4 -> bfp4_b (re-rounds the trained grid)
    qbfp4x    the same, each block's exponent chosen for least squared error (we write the tiles ourselves)
    bfp4x     bf16 -> bfp4_b with chosen exponents
    qcode4    int4's codes q - 8 (or q - 7) in bfp4_b, exact but for one clipped code, scale and offset applied per group
    qmix      attention from int4 in bfp8_b, MLP qbfp4x;  bfp8 / qbfp8: everything in bfp8_b
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "glimmer")]
import loader  # noqa: E402
import gref  # noqa: E402

BASE = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B{}/resolve/main/"
TEXTS = {"english": ("Salesforce/wikitext", "wikitext-2-raw-v1", "test"), "code": None, "korean": None}


def source(suffix):
    loader.REPO = BASE.format(suffix)
    s = loader.Source("hf")
    s.repo = loader.REPO
    return s


def raw(src, name):
    loader.REPO = src.repo                                               # Source reads the module's REPO
    return src.raw(name)


def fetch(srcs, name):
    """the checkpoint bytes of a tensor -> {"bf16": W} and, for quantized matrices, {"codes": packed [N, K/2], "scale",
    "offset" [N, K/256]}; views of the download, widened by `widen`"""
    full = name if name == "lm_head" else "model.language_model." + name
    d, dt, sh = raw(srcs["bf16"], full + ".weight")
    out = {"bf16": torch.frombuffer(d, dtype=torch.bfloat16).reshape(sh)}
    if "int4" in srcs and full + ".weight_packed" in srcs["int4"].map:
        for k, dt in (("packed", torch.uint8), ("scale", torch.float16), ("offset", torch.float16)):
            x, _, s = raw(srcs["int4"], full + ".weight_" + k)
            out["codes" if k == "packed" else k] = torch.frombuffer(x, dtype=dt).reshape(s)
    elif "int4" in srcs and full + ".weight" in srcs["int4"].map:       # norms are trained with the quantized model
        d, _, sh = raw(srcs["int4"], full + ".weight")
        out["q"] = torch.frombuffer(d, dtype=torch.bfloat16).reshape(sh)
    return out


def widen(t, rows=slice(None)):
    """rows of a fetched tensor in float32, codes unpacked to uint8 (whole embeddings and heads do not fit the runner)"""
    out = {k: v[rows] for k, v in t.items()}
    if "codes" in out:
        p = out["codes"]
        out["codes"] = torch.stack([p & 15, p >> 4], -1).reshape(len(p), -1)
    return {k: v if k == "codes" else v.float() for k, v in out.items()}


def bfp(w, mb, choose=False):
    """bfp round trip of W [out, in], blocks of 16 outputs (a face row of the W^T tile); choose: also try the next lower
    exponent (finer steps, the largest values clipped) and keep the better one per block"""
    out, n = w.shape
    pad = -out % 16
    x = torch.nn.functional.pad(w, (0, 0, 0, pad)).reshape(-1, 16, n)
    a = x.abs().amax(1)
    e = torch.frexp(torch.where(a > 0, a, torch.ones_like(a)))[1] - 1
    best = None
    for de in (0, 1) if choose else (0,):
        step = torch.ldexp(torch.ones_like(a), e - de - (mb - 1))[:, None]
        q = torch.round(x / step).clamp(-(1 << mb) + 1, (1 << mb) - 1) * step
        if best is None:
            best, err = q, ((q - x) ** 2).sum(1) if choose else None
        else:
            er = ((q - x) ** 2).sum(1)
            best = torch.where((er < err)[:, None], q, best)
    return best.reshape(-1, n)[:out]


def quantized(t, fmt, name):
    if fmt == "bf16" or t["bf16"].ndim == 1:
        return t["bf16"] if fmt in OWN or "q" not in t else t["q"]
    if fmt in ("bfp4", "bfp4x", "bfp8"):
        return bfp(t["bf16"], 7 if fmt == "bfp8" else 3, fmt == "bfp4x")
    if fmt in ("mix", "mixd", "mixh"):                                   # bfp8 where it buys most, bfp4 elsewhere
        wide = "self_attn" in name or (fmt == "mixd" and "down" in name) or (fmt == "mixh" and name == "lm_head")
        return bfp(t["bf16"], 7 if wide else 3, not wide)
    c = t["codes"].float()
    s, o = t["scale"].repeat_interleave(256, 1), t["offset"].repeat_interleave(256, 1)
    if fmt == "qcode4":                                                  # signed codes fit bfp4's -7..7 but for one end
        N, K = c.shape
        g = c.view(N, K // 256, 256)
        shift = torch.where((g == 0).sum(-1) <= (g == 15).sum(-1), 8.0, 7.0)[..., None]
        z = bfp((g - shift).clamp(-7, 7).view(N, K), 3).view(N, K // 256, 256)
        return ((z + shift).view(N, K) + o) * s
    w = (c + o) * s
    if fmt == "int4":
        return w
    if fmt == "qbfp8" or (fmt == "qmix" and "self_attn" in name):
        return bfp(w, 7)
    return bfp(w, 3, fmt in ("qbfp4x", "qmix"))


OWN = ("bf16", "bfp4", "bfp4x", "bfp8", "mix", "mixd", "mixh")                # made from the bf16 checkpoint


def texts(tok, T):
    """T tokens each of English prose, Python code and Korean prose"""
    import urllib.error
    import urllib.request
    import pyarrow.parquet as pq
    import io

    def get(u):
        for wait in (20, 40, 80, 160, None):                             # shared runners share a rate limit
            try:
                return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "tuff"}), timeout=60).read()
            except urllib.error.HTTPError as e:
                if e.code != 429 or wait is None:
                    raise
                time.sleep(float(e.headers.get("Retry-After") or wait))
    wiki = pq.read_table(io.BytesIO(get("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet")))
    en = "".join(wiki["text"].to_pylist())[:40000]
    code = get("https://raw.githubusercontent.com/python/cpython/v3.13.0/Lib/heapq.py").decode()
    ko = json.loads(get("https://ko.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&titles=%EB%B0%98%EB%8F%84%EC%B2%B4"))
    ko = next(iter(ko["query"]["pages"].values()))["extract"]
    ids = [tok(x)["input_ids"][:T] for x in (en, code, ko)]
    assert all(len(i) == T for i in ids), [len(i) for i in ids]
    return torch.tensor(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", default="bf16,int4,bfp4")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--layers", type=int, default=52)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    fmts = a.formats.split(",")
    assert fmts[0] == "bf16"
    import urllib.request
    from transformers import AutoTokenizer
    c = json.loads(urllib.request.urlopen(BASE.format("") + "config.json").read())["text_config"]
    ids = texts(AutoTokenizer.from_pretrained("meta-models/Muse-Glimmer-1.5-30B"), a.tokens)
    srcs = {"bf16": source("")}
    if any(f.startswith(("q", "int4")) for f in fmts):
        srcs["int4"] = source("-INT4")
    cur = {}
    mk = lambda f: gref.Target(lambda n: cur[f][n], c)
    models, pos = {f: mk(f) for f in fmts}, torch.arange(a.tokens)

    def load(names):
        with ThreadPoolExecutor(4) as ex:                                # both checkpoints of a layer: ~1.2 GB
            return dict(zip(names, ex.map(lambda n: fetch(srcs, n), names)))
    t = load(["embed_tokens"])["embed_tokens"]
    x = {}
    for f in fmts:                                                       # embeddings stay on the host: exact for each model
        q = f if f in OWN else "int4"
        x[f] = [gref.rms(quantized(widen(t, i), "bf16" if q != "int4" else q, "embed_tokens"), c["rms_norm_eps"]) for i in ids]
    del t
    mods = ["self_attn." + n + "_proj" for n in ("q", "k", "v", "gate", "o")] + ["mlp." + n + "_proj" for n in ("gate", "up", "down")] + \
           ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"]
    t0, sq = time.time(), {f: [0.0, 0.0] for f in fmts}
    nxt = ThreadPoolExecutor(1)
    names = lambda L: [f"layers.{L}.{m}" for m in mods]
    fut = nxt.submit(load, names(0))
    for L in range(a.layers):
        t = {n: widen(v) for n, v in fut.result().items()}
        fut = nxt.submit(load, names(L + 1)) if L + 1 < a.layers else None
        for f in fmts:
            cur[f] = {}
            for n, v in t.items():
                cur[f][n] = quantized(v, f, n)
                if v["bf16"].ndim == 2 and f != "bf16":
                    base = v["bf16"] if f in ("bfp4", "bfp4x", "bfp8") else (v["codes"] + v["offset"].repeat_interleave(256, 1)) * v["scale"].repeat_interleave(256, 1)
                    sq[f][0] += float(((cur[f][n] - base) ** 2).sum())
                    sq[f][1] += float((base ** 2).sum())
            x[f] = [models[f].layer(L, h, pos)[0] for h in x[f]]
            del cur[f]
        del t
        dev = {f: round(float((torch.stack(x[f]) - torch.stack(x["bf16"])).norm() / torch.stack(x["bf16"]).norm()), 4) for f in fmts[1:]}
        print(f"layer {L}: {time.time() - t0:.0f} s, residual off by {dev}", flush=True)
    t = load(["norm", "lm_head"])
    res = {}
    lp0 = None
    for f in fmts:
        z, N = [], len(t["lm_head"]["bf16"])
        for r in range(0, N, 16384):
            cur[f] = {n: quantized(widen(v, slice(r, r + 16384) if n == "lm_head" else slice(None)), f, n) for n, v in t.items()}
            z.append([models[f].head(h) for h in x[f]])
        lp = [torch.log_softmax(torch.cat(p, -1), -1) for p in zip(*z)]
        lp0 = lp0 or lp
        r = {}
        for k, i, l, l0 in zip(("english", "code", "korean"), ids, lp, lp0):
            r[k] = dict(nll=float(-l[:-1].gather(1, i[1:, None]).mean()), kld=float((l0.exp() * (l0 - l)).sum(-1).mean()),
                        top1=float((l.argmax(-1) == l0.argmax(-1)).float().mean()))
        r["weight_sqnr_db"] = float(10 * np.log10(sq[f][1] / sq[f][0])) if sq[f][0] else None
        res[f] = r
        del cur[f], lp, z
        print(f, json.dumps(r), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"glimmer_ppl.{a.tag}.json").write_text(json.dumps(dict(tokens=a.tokens, layers=a.layers, formats=res), indent=1))


if __name__ == "__main__":
    with torch.no_grad():
        main()
