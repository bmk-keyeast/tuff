"""DeepSeek-V4.1-Flash-1214's real forward pass on a 16 GB GitHub runner, streaming the 510 GB checkpoint: routing trace.

    python ds_trace.py [--tokens 1024] [--layers 40]     # -> results/ds_routes.npz, then analyze() -> results/ds_trace.md
    python ds_trace.py analyze

Runs DeepSeek's own reference model (inference/model.py and engram.py, fetched from the model repo) on the meta device,
with its tilelang GPU kernels replaced by the plain-torch CPU versions below (same math: FP8 activation quantization,
FP4/FP8 block-scaled weights, sparse attention with sinks, the hyper-connection Sinkhorn). Each layer's dense weights are
fetched with HTTP range requests just before it runs and dropped right after; routed experts only for the experts the
router picked; the Engram tables and the token embeddings only for the rows the text needs. Activations run in fp32.

The bf16-vs-reference check is the perplexity (no other implementation runs this model on CPU). Output: which experts
each token uses at each layer, and how often a placement / adaptive cache of a given size would hold them.
"""
import argparse
import json
import os
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import loader
from loader import Source
from trace import rows, simulate_cache

REPO_ID = os.environ.get("DS_REPO", "deepseek-ai/DeepSeek-V4.1-Flash-1214")
loader.REPO = f"https://huggingface.co/{REPO_ID}/resolve/main/"
ROOT = Path(__file__).parent
E, K = 384, 6
DT = {"F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu, "BF16": torch.bfloat16, "F32": torch.float32,
      "I8": torch.int8, "I32": torch.int32, "I64": torch.int64}


# ---- CPU stand-ins for inference/kernel.py (tilelang) -------------------------------------------------------------

def pow2(s):
    """e8m0 scale tensor -> float32 powers of two."""
    return torch.pow(2.0, s.view(torch.uint8).float() - 127)


def pow2_ceil(v):
    return torch.pow(2.0, torch.ceil(torch.log2(v)))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    """FP8 e4m3 per block of `block_size`, scale amax/448 (power of two when scale_fmt is set). Returns the dequantized
    activation (the gemms below take it as is) or writes it back in place."""
    xb = x.float().unflatten(-1, (-1, block_size))
    amax = xb.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = pow2_ceil(amax / 448) if scale_fmt is not None else amax / 448
    y = ((xb / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).flatten(-2)
    if inplace:
        x.copy_(y)
        return x
    return y, None


FP4_V = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
FP4_B = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0])


def fp4_round(v):
    """Round to e2m1, ties to even (0.75 -> 1, 1.75 -> 2, 3.5 -> 4; 0.25 -> 0, 1.25 -> 1, 2.5 -> 2, 5 -> 4)."""
    m = v.abs()
    i = torch.bucketize(m, FP4_B) + ((m == .75) | (m == 1.75) | (m == 3.5))
    return torch.copysign(FP4_V[i], v)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace
    xb = x.float().unflatten(-1, (-1, block_size))
    amax = xb.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp_min(6 * 2 ** -9) / 6).to(torch.float8_e4m3fn).float()
    else:
        s = pow2_ceil(amax.clamp_min(6 * 2 ** -126) / 6)
    x.copy_((fp4_round((xb / s).clamp(-6, 6)) * s).flatten(-2))
    return x


def blocks(s, shape, bo, bi):
    return s.repeat_interleave(bo, 0)[:shape[0]].repeat_interleave(bi, 1)[:, :shape[1]]


def dequant_fp8(w, s):
    """[N, K] e4m3 with an e8m0 scale per (bo x bi) block (block size from the shapes: 32x32 or 128x128)."""
    bo, bi = -(-w.shape[0] // s.shape[0]), -(-w.shape[1] // s.shape[1])
    return w.float() * blocks(pow2(s), w.shape, bo, bi)


FP4_PAIRS = torch.stack([torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])[i] for i in
                         (torch.arange(256) & 15, torch.arange(256) >> 4)], -1)          # byte -> (low, high) value


def dequant_fp4(w, s):
    """[N, K/2] packed e2m1 (low nibble = even column) with an e8m0 scale per 32 columns."""
    u = w.view(torch.uint8)
    v = FP4_PAIRS[u.long()].reshape(u.shape[0], -1)
    return v * pow2(s).repeat_interleave(32, 1)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=None, block_size=128):
    return (a @ dequant_fp8(b, b_s).T).to(torch.get_default_dtype())


def fp4_gemm(a, a_s, b, b_s, scale_dtype=None, act_block_size=128):
    return (a @ dequant_fp4(b, b_s).T).to(torch.get_default_dtype())


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, chunk=64):
    """Each query attends to the kv rows topk_idxs lists (-1 = none), plus a per-head sink logit."""
    b, m, h, d = q.shape
    o = torch.empty(b, m, h, d)
    sink = attn_sink.float()[None, :, None]
    for bi in range(b):
        for s0 in range(0, m, chunk):
            idx = topk_idxs[bi, s0:s0 + chunk].long()
            g = kv[bi][idx.clamp_min(0)].float()                                  # [c, k, d]
            sc = torch.einsum("chd,ckd->chk", q[bi, s0:s0 + chunk].float(), g) * softmax_scale
            sc = sc.masked_fill((idx < 0)[:, None, :], -torch.inf)
            mx = torch.maximum(sc.amax(-1, keepdim=True), sink)
            p = torch.exp(sc - mx)
            o[bi, s0:s0 + chunk] = torch.einsum("chk,ckd->chd", p, g) / (p.sum(-1, keepdim=True) + torch.exp(sink - mx))
    return o


def import_reference():
    """inference/model.py + engram.py from the model repo, with this file's kernels and no vision tower."""
    from huggingface_hub import hf_hub_download
    kernel = types.ModuleType("kernel")
    for f in (act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn):
        setattr(kernel, f.__name__, f)
    ip = types.ModuleType("image_processor")
    ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = 0, 1, 2, 3
    vision = types.ModuleType("vision")
    vision.ViT = vision.Aligner = None
    sys.modules.update(kernel=kernel, image_processor=ip, vision=vision)
    d = Path(hf_hub_download(REPO_ID, "inference/model.py")).parent
    hf_hub_download(REPO_ID, "inference/engram.py")
    sys.path.insert(0, str(d))
    import model as M
    return M, d


# ---- streaming ------------------------------------------------------------------------------------------------------

def raw(src, name):
    data, dt, shape = src.raw(name)
    t = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    t = t.view(DT[dt]) if DT[dt].itemsize == 1 else torch.frombuffer(bytearray(data), dtype=DT[dt])
    return t.reshape(shape)


def load(src, name, like):
    """Checkpoint tensor `name` in the form the model's (meta) parameter `like` expects."""
    t = raw(src, name)
    if like.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        return t
    if like.dtype == torch.float4_e2m1fn_x2:
        return t.view(torch.uint8).view(torch.float4_e2m1fn_x2)
    if t.dtype == torch.float8_e4m3fn:                          # e.g. wo_a: stored fp8, used dequantized (convert.py)
        return dequant_fp8(t, raw(src, name.replace(".weight", ".scale")))
    return t.float()


def put(module, dotted, t):
    *path, leaf = dotted.split(".")
    for p in path:
        module = getattr(module, p)
    if leaf in module._parameters:
        module._parameters[leaf] = t            # plain tensor: nn.Parameter refuses inference-mode tensors
    else:
        module._buffers[leaf] = t


def materialize(src, module, prefix, skip=()):
    names = [n for n, p in module.named_parameters() if p.device.type == "meta" and not n.startswith(skip)]
    likes = dict(module.named_parameters())
    with ThreadPoolExecutor(8) as ex:
        for n, t in zip(names, ex.map(lambda n: load(src, prefix + n, likes[n]), names)):
            put(module, n, t)
    for lin in module.modules():                                 # model.linear() reads the scale off the weight
        if getattr(lin, "scale", None) is not None and "weight" in lin._parameters:
            lin.weight.scale = lin.scale


def release(module):
    for n, p in list(module.named_parameters()):
        if p.device.type != "meta":
            put(module, n, torch.empty(p.shape, dtype=p.dtype, device="meta"))


class EmbedRows(torch.nn.Module):
    """The token embedding, fetching only the rows the text uses."""

    def __init__(self, src):
        super().__init__()
        self.src = src

    def forward(self, ids):
        return rows(self.src, "embed.weight", ids.reshape(-1).numpy()).reshape(*ids.shape, -1)


class EngramRows(torch.nn.Module):
    """ParallelEngramEmbedding (a 98 GB fp8 table per layer), fetching only the rows the hash ids ask for."""

    def __init__(self, src, prefix):
        super().__init__()
        self.src, self.prefix, self.fetched = src, prefix, 0

    def fetch(self, name, u, width):
        f, start, _ = self.src.info(name)
        runs = np.split(u, np.flatnonzero(np.diff(u) != 1) + 1)
        get = lambda r: self.src._get(f, start + int(r[0]) * width, start + (int(r[-1]) + 1) * width - 1)
        with ThreadPoolExecutor(64) as ex:
            return torch.frombuffer(bytearray(b"".join(ex.map(get, runs))), dtype=torch.uint8).reshape(len(u), width)

    def forward(self, indices):
        flat = indices.reshape(-1).numpy()
        u = np.unique(flat)
        self.fetched += len(u)
        w = self.fetch(self.prefix + "weight", u, 256).view(torch.float8_e4m3fn).float()
        s = pow2(self.fetch(self.prefix + "scale", u, 8))
        table = (w.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return table[torch.from_numpy(np.searchsorted(u, flat))].reshape(*indices.shape, -1)


class Capture(torch.nn.Module):
    """Stands in for the LM head: keeps the final normed hidden states (the head only returns the last position)."""

    def forward(self, x, full_logits=False):
        self.x = x
        return x[:, -1, :8]


RAW = "https://raw.githubusercontent.com/"
# text sets for parallel runs. base = the three texts of the 1017 run; fresh = written in December 2026, after training
SETS = {"code": [("py_argparse", "python/cpython/v3.12.0/Lib/argparse.py", 20000),
                 ("c_redis", "redis/redis/7.2.0/src/t_zset.c", 30000),
                 ("ts_vscode", "microsoft/vscode/1.90.0/src/vs/base/common/async.ts", 5000)],
        "fresh": [("ko_homelab", "bmk-keyeast/deepseek-homelab/43d4bb9/docs/03-engine.md", 3000),
                  ("en_tuff", "bmk-keyeast/tuff/3546753/README.md", 2000),
                  ("py_tuff", "bmk-keyeast/tuff/3546753/ds_trace.py", 9000)]}


def set_texts(tok, T, which):
    import urllib.request
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    if which in SETS:
        src = {n: urllib.request.urlopen(RAW + u, timeout=60).read().decode("utf-8")[o:] for n, u, o in SETS[which]}
    else:                                                       # "chat": instructions, math, other Korean articles
        chat = pq.read_table(hf_hub_download("HuggingFaceH4/no_robots", "data/test-00000-of-00001.parquet",
                                             repo_type="dataset")).to_pylist()
        gsm = pq.read_table(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet",
                                            repo_type="dataset")).to_pylist()
        p = hf_hub_download("wikimedia/wikipedia", "20231101.ko/train-00000-of-00003.parquet", repo_type="dataset")
        ko = pq.ParquetFile(p).read_row_group(0, columns=["text"]).column("text").to_pylist()
        src = {"en_chat": "\n\n".join(f"{m['role']}: {m['content']}" for r in chat for m in r["messages"]),
               "en_math": "\n\n".join(r["question"] + "\n" + r["answer"] for r in gsm),
               "ko_wiki2": "\n\n".join(ko[len(ko) // 2:])}
    out = {}
    for name, text in src.items():
        out[name] = [tok.bos_token_id] + tok(text[:T * 12], add_special_tokens=False)["input_ids"][:T - 1]
        assert len(out[name]) == T, (name, len(out[name]))
    return out


def texts(tok, T, code):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    wiki = "".join(pq.read_table(p).column("text").to_pylist())
    p = hf_hub_download("wikimedia/wikipedia", "20231101.ko/train-00000-of-00003.parquet", repo_type="dataset")
    ko = "\n\n".join(pq.ParquetFile(p).read_row_group(0, columns=["text"]).column("text").to_pylist()[100:])
    out = {}
    for name, text in [("english", wiki[20000:]), ("korean", ko), ("code", code[5000:])]:
        ids = [tok.bos_token_id] + tok(text, add_special_tokens=False)["input_ids"][:T - 1]
        assert len(ids) == T, (name, len(ids))
        out[name] = ids
    return out


class Head(torch.nn.Module):
    """The LM head with its bf16 weight kept as is, fp32 logits in vocab slices."""

    def __init__(self, W):
        super().__init__()
        self.W = W

    def forward(self, x, full_logits=False):
        x = (x if full_logits else x[:, -1]).float()
        return torch.cat([x @ self.W[i:i + 32768].float().T for i in range(0, self.W.shape[0], 32768)], -1)


def make_moe(src, moe, prefix, stats, record=None, cache=None):
    """MoE.forward that fetches only the routed experts. Streamed (download overlaps compute) unless `cache` is a
    dict, which then keeps every fetched expert's packed weights for later calls (the MTP layers run many times)."""
    def fetch(e):
        if cache is not None and e in cache:
            cache[e] = cache.pop(e)                              # most recently used last
            return e, cache[e]
        params = {n: load(src, f"{prefix}.ffn.experts.{e}.{n}", p) for n, p in moe.experts[e].named_parameters()}
        if cache is not None:
            cache[e] = params
            while len(cache) > 128:                              # ~1.3 GB per MTP layer; unbounded ran out of RAM
                cache.pop(next(iter(cache)))
        return e, params

    def forward(x, image_mask=None):
        shape = x.size()
        x = x.view(-1, moe.dim)
        weights, indices = moe.gate(x)
        if record is not None:
            record(indices)
        y = torch.zeros_like(x, dtype=torch.float32)
        hit = torch.unique(indices).tolist()
        t0 = time.time()
        with ThreadPoolExecutor(16) as ex:
            for e, params in ex.map(fetch, hit):
                exp = moe.experts[e]
                for n, t in params.items():
                    put(exp, n, t)
                for lin in (exp.w1, exp.w2, exp.w3):
                    lin.weight.scale = lin.scale
                idx, top = torch.where(indices == e)
                y[idx] += exp(x[idx], weights[idx, top, None])
                release(exp)
        stats["fetch_s"] += time.time() - t0
        stats["experts"] += len(hit)
        y += moe.shared_experts(x)
        return y.type_as(x).view(shape)
    return forward


def mtp_accept(model, src, stats, ids, g, main_hidden, start, every):
    """DSpark drafts (inference/model.py forward_spec, greedy) at every `every`-th position from `start`, on the main
    model's own hidden states. Draft k counts where the text equals the main model's greedy pick at the draft's
    position and before it (so verification would see the same context) and drafts 1..k-1 were accepted; it is
    accepted when it equals the main model's greedy pick. Returns counted / accepted per text and draft, [C, block]."""
    C, T = ids.shape
    mtp, blk_n = model.mtp, model.mtp[0].block_size
    for i, blk in enumerate(mtp):
        materialize(src, blk, f"mtp.{i}.", skip=("ffn.experts.", "embed.", "head."))
        blk.ffn.forward = make_moe(src, blk.ffn, f"mtp.{i}", stats, cache={})
    with torch.inference_mode():
        MX = mtp[0].main_norm(mtp[0].main_proj(main_hidden))                    # [C, T, d]
    agree = (g[:, :-1] == ids[:, 1:]).numpy()                               # greedy at p == text at p+1
    n, acc = np.zeros((C, blk_n)), np.zeros((C, blk_n))
    for t in range(start, T - blk_n - 1, every):
        with torch.inference_mode():
            for blk in mtp:                                                  # the ring of main KV up to t-1
                blk.attn(None, 0, MX[:, :t])
            out_ids = model.forward_spec(ids[:, t + 1], main_hidden[:, t:t + 1], t)[0][:, 1:]
        for c in range(C):
            if not agree[c, t]:
                continue
            for k in range(blk_n):
                n[c, k] += 1
                if out_ids[c, k] != g[c, t + 1 + k]:
                    break
                acc[c, k] += 1
                if not agree[c, t + 1 + k]:
                    break
        print(f"mtp t={t}: accepted {acc.sum(0).astype(int).tolist()} of {n.sum(0).astype(int).tolist()}", flush=True)
    return n, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=40, help="run only the first N layers (smoke test)")
    ap.add_argument("--mtp-every", type=int, default=8, help="draft at every N-th position of each text's second half")
    ap.add_argument("--set", default="base", choices=["base", "code", "fresh", "chat"])
    a = ap.parse_args()
    from transformers import AutoTokenizer
    t_start = time.time()
    torch.set_default_dtype(torch.float32)
    M, ref_dir = import_reference()
    tok = AutoTokenizer.from_pretrained(REPO_ID)
    src = Source("hf")
    data = (texts(tok, a.tokens, (ref_dir / "model.py").read_text(encoding="utf-8")) if a.set == "base"
            else set_texts(tok, a.tokens, a.set))
    chunks, T = list(data), a.tokens
    C = len(chunks)
    ids = torch.tensor([data[c] for c in chunks])

    from huggingface_hub import hf_hub_download
    cfg = json.loads(Path(hf_hub_download(REPO_ID, "inference/config.json")).read_text())
    cfg.update(max_batch_size=C, max_seq_len=T, vision_n_layers=0, temperature=0)
    args = M.ModelArgs(**cfg)
    with torch.device("meta"):
        model = M.Transformer(args, tok)
    model.engram_hash = M.NgramHashState(args, model.engram_layout, tok)       # real buffers (the meta build's are empty)
    M.precompute_freqs_cis.cache_clear()
    for mod in model.modules():
        for n, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "meta":
                mod._buffers[n] = torch.full(b.shape, -torch.inf if n == "score_state" else 0, dtype=b.dtype)
        if isinstance(mod, M.Attention):
            osl, theta = (args.original_seq_len, args.compress_rope_theta) if mod.compress_ratio else (0, args.rope_theta)
            mod._buffers["freqs_cis"] = M.precompute_freqs_cis(args.rope_head_dim, args.max_seq_len, osl, theta,
                                                               args.rope_factor, args.beta_fast, args.beta_slow)
    model.embed = EmbedRows(src)
    model.head = Capture()
    model.layers = model.layers[:a.layers]
    materialize(src, model.norm, "norm.")

    routes = np.zeros((a.layers, C * T, K), np.int16)
    stats = dict(fetch_s=0.0, experts=0)
    timing = []
    for L, layer in enumerate(model.layers):
        layer.ffn.forward = make_moe(src, layer.ffn, f"layers.{L}", stats,
                                     record=lambda ix, L=L: routes.__setitem__(L, ix.numpy()))
        if layer.engram is not None:
            layer.engram.embed = EngramRows(src, f"layers.{L}.engram.embed.")
            layer.engram.register_forward_pre_hook(lambda m, i, L=L: materialize(src, m, f"layers.{L}.engram.",
                                                                                  skip=("embed.",)))
            layer.engram.register_forward_hook(lambda m, i, o: release(m))

        def pre(mod, args_, L=L):
            t0 = time.time()
            materialize(src, mod, f"layers.{L}.", skip=("ffn.experts.", "engram."))
            mod._t = (time.time(), time.time() - t0, stats["fetch_s"], stats["experts"])

        def post(mod, args_, out, L=L):
            t0, load_s, f0, n0 = mod._t
            release(mod)
            timing.append((L, load_s, stats["fetch_s"] - f0, stats["experts"] - n0, time.time() - t0))
            print(f"layer {L:2d}: dense load {load_s:.0f} s, {stats['experts'] - n0} experts in "
                  f"{stats['fetch_s'] - f0:.0f} s, total {time.time() - t0:.0f} s", flush=True)

        layer.register_forward_pre_hook(pre)
        layer.register_forward_hook(post)

    main_hidden = model(ids)[2]
    x = model.head.x                                                        # [C, T, d], normed
    out = dict(routes=routes.reshape(a.layers, C, T, K), chunks=np.array(chunks), ids=ids.numpy(),
               timing=np.array(timing), layers_run=a.layers)
    # logits, perplexity and the main model's greedy picks (with fewer layers only the code path is meaningful)
    head = Head(raw(src, "head.weight"))
    nll, g = np.zeros(C), torch.zeros(C, T, dtype=torch.long)
    for c in range(C):
        for t0 in range(0, T, 128):
            lg = head(x[c:c + 1, t0:t0 + 128], full_logits=True)[0]
            g[c, t0:t0 + 128] = lg.argmax(-1)
            n = min(t0 + 128, T - 1) - t0
            lp = torch.log_softmax(lg[:n], -1)
            nll[c] -= lp[torch.arange(n), ids[c, t0 + 1:t0 + 1 + n]].sum().item()
    out["nll"], out["greedy"] = nll / (T - 1), g.numpy()
    print("ppl", dict(zip(chunks, np.exp(out["nll"]).round(3).tolist())), flush=True)

    if main_hidden is None:                                                 # smoke run: target layers did not run
        main_hidden = x.repeat(1, 1, len(args.dspark_target_layer_ids))
    for blk in model.mtp:
        blk.embed, blk.head = model.embed, head
    out["mtp_every"] = a.mtp_every
    out["mtp_n"], out["mtp_acc"] = mtp_accept(model, src, stats, ids, g, main_hidden, T // 2, a.mtp_every)
    out["wall_s"] = time.time() - t_start
    (ROOT / "results").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "results" / "ds_routes.npz", **out)
    print(f"done in {out['wall_s'] / 60:.1f} min; {stats['experts']} expert fetches")


# ---- analysis -------------------------------------------------------------------------------------------------------

def analyze():
    z = np.load(ROOT / "results" / "ds_routes.npz")
    R = z["routes"].astype(np.int64)                                        # [L, C, T, k]
    L, C, T, k = R.shape
    chunks = [str(c) for c in z["chunks"]]
    flat = R + (np.arange(L) * E)[:, None, None, None]                       # global id layer*E+e
    LE, H = L * E, T // 2
    # profiles from each text's first half; every hit rate below is measured on second halves only
    prof = {name: np.bincount(flat[:, c, :H].ravel(), minlength=LE) for c, name in enumerate(chunks)}
    prof["all three mixed"] = sum(prof[n] for n in chunks)
    order = {n: np.argsort(-p, kind="stable") for n, p in prof.items()}
    evals = {name: flat[:, c, H:] for c, name in enumerate(chunks)}            # [L, T-H, k]
    fracs = (0.15, 0.25, 0.33, 0.40, 0.46, 0.55, 0.70)
    caps = [int(f * LE) for f in fracs]

    def hit(o, n, x):
        on = np.zeros(LE, bool)
        on[o[:n]] = True
        return on[x].mean()

    out = [f"## {REPO_ID.split('/')[-1]} forward pass, streamed from the checkpoint\n",
           f"{T} tokens of each text ({', '.join(chunks)}), {L} layers, DeepSeek's reference model.py on CPU (fp32 "
           f"activations, the checkpoint's FP8/FP4 weights). Wall time {float(z['wall_s']) / 60:.0f} min on a GitHub "
           "runner.\n"]
    if "nll" in z:
        out.append("Perplexity (checks the harness): " +
                   ", ".join(f"{n} {np.exp(v):.3f}" for n, v in zip(chunks, z["nll"])) + ".\n")
    out += ["### Static placement by a domain profile\n",
            f"Hit rate = share of the {k} routed experts per token and layer that the devices hold, when they hold a "
            f"given share of all {LE:,} experts, picked by a profile (expert use counts) from the first {H} tokens of "
            f"a text. Measured on the last {T - H} tokens of each text, so a profile never scores the tokens it was "
            "made from. 'own second half' places by the measured tokens' own counts (upper bound).\n",
            "| Profile | Measured on | " + " | ".join(f"{f:.0%} ({n:,})" for f, n in zip(fracs, caps)) + " |",
            "|---|---|" + "---:|" * len(caps),
            "| uniform | any | " + " | ".join(f"{f:.1%}" for f in fracs) + " |"]
    for name, x in evals.items():
        own = np.argsort(-np.bincount(x.ravel(), minlength=LE), kind="stable")
        out.append(f"| own second half | {name} | " + " | ".join(f"{hit(own, n, x):.1%}" for n in caps) + " |")
        for pn in order:
            out.append(f"| {pn} | {name} | " + " | ".join(f"{hit(order[pn], n, x):.1%}" for n in caps) + " |")
    reuse = [np.mean([len(set(R[l, c, t]) & set(R[l, c, t - 1])) / k for l in range(L) for t in range(1, T)])
             for c in range(C)]
    out.append("\nShare of a token's experts that the previous token also used, same layer: " +
               ", ".join(f"{n} {r:.1%}" for n, r in zip(chunks, reuse)) + ".")
    tot = [np.bincount(flat[:, c].ravel(), minlength=LE) for c in range(C)]
    top = [np.sort(t)[::-1][:int(0.1 * LE)].sum() / t.sum() for t in tot]
    out.append("Share of routings that go to the 10% most used experts: " +
               ", ".join(f"{n} {t:.1%}" for n, t in zip(chunks, top)) + ".")

    seqs = {(name, name): x.transpose(1, 0, 2) for name, x in evals.items()}  # [T-H, L, k], own-domain profile
    seqs.update({("all three mixed", name): x.transpose(1, 0, 2) for name, x in evals.items()})
    seqs[("all three mixed", " then ".join(chunks))] = np.concatenate([x.transpose(1, 0, 2) for x in evals.values()])
    budgets = (0, 2, 5, 10, 25)
    out += ["\n### Adaptive cache (simulated on the second halves)\n",
            "Starts from a profile's placement. A miss runs on the CPU and is copied to a device for the next token, "
            "evicting the least recently used; 'copies' caps the copies per token (0 = static). One expert is ~13 MB "
            "at 3 bits/weight, ~19 MB in FP4, so 5 copies per token at 60 t/s move 4-6 GB/s over PCIe and out of host "
            "RAM. Cells: hit rate (copies per token actually made).\n"]
    for f, n in zip(fracs, caps):
        if f not in (0.25, 0.33, 0.46, 0.55):
            continue
        out += [f"\n{f:.0%} of experts on devices ({n:,}):\n",
                "| Profile | Text | " + " | ".join(f"{b} copies" for b in budgets) + " |",
                "|---|---|" + "---:|" * len(budgets)]
        for (pn, name), s in seqs.items():
            cells = [simulate_cache(s, n, b, order[pn], LE) for b in budgets]
            out.append(f"| {pn} | {name} | " + " | ".join(f"{h:.1%} ({cp:.1f})" for h, cp in cells) + " |")
    if "mtp_n" in z:
        n, acc = z["mtp_n"], z["mtp_acc"]                                     # [C, block]
        nb = n.shape[1]
        rate = lambda a, b: np.where(b > 0, a / np.maximum(b, 1), 0)
        out += ["\n### MTP: DSpark draft acceptance (greedy)\n",
                "DeepSeek's own draft head (the 3 mtp.* layers, inference/model.py forward_spec) drafting at every "
                f"{int(z['mtp_every'])}th position of each text's second half, on the main model's hidden states. "
                "Draft k counts where the text equals the main model's greedy picks up to that point and drafts "
                "1..k-1 were accepted (so verification would see the same context); it is accepted when it equals the "
                "main model's greedy pick. 'Tokens per step' = 1 + expected accepted drafts when k drafts are verified "
                "together.\n",
                "| Text | " + " | ".join(f"draft {i + 1}" for i in range(nb)) + " | " +
                " | ".join(f"tokens/step, {i + 1} drafts" for i in range(nb)) + " |", "|---|" + "---:|" * (2 * nb)]
        for c, name in enumerate(chunks + ["all"]):
            a_, b_ = (acc.sum(0), n.sum(0)) if name == "all" else (acc[c], n[c])
            r = rate(a_, b_)
            steps = [1 + sum(np.prod(r[:i + 1]) for i in range(j + 1)) for j in range(nb)]
            out.append(f"| {name} | " + " | ".join(f"{x:.1%} (n={int(m)})" for x, m in zip(r, b_)) + " | " +
                       " | ".join(f"{s:.2f}" for s in steps) + " |")
    out += ["\n### Experts per layer when m consecutive tokens go through together (MTP verification)\n",
            "| m tokens | unique experts per layer |", "|---:|---:|"]
    for m in (1, 2, 3, 4, 6):
        u = [len(np.unique(R[l, c, t:t + m])) for l in range(L) for c in range(C) for t in range(0, T - m + 1, m)]
        out.append(f"| {m} | {np.mean(u):.1f} |")
    text = "\n".join(out) + "\n"
    (ROOT / "results" / "ds_trace.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if sys.argv[1:2] == ["analyze"]:
        analyze()
    else:
        main()
