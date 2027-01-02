"""CPU reference for DeepSeek-V4.1-Flash-1214 layers: DeepSeek's own inference/model.py with its tilelang kernels
replaced by plain-torch versions (same math, from tuff's ds_trace.py), real weights for the chosen layers only.

    python ref.py --layers 0,2,3 --prefill 200      -> results/ref_L0_2_3_p200.pt

Runs the prefill, then one decode step, and saves for every layer: the decode step's input stream h [4, 5120],
input pre_mix [4], output h and pre_mix, and the layer's caches as they are before that step. The card code is checked
against these (device/…), so it never needs the whole model: each layer is compared on the same inputs.
Engram layers (1, 14) and layers not listed are skipped; the stream then goes straight from one listed layer to the
next, which is not the real model's stream, but each layer still sees a realistic input and the same one on both sides.
"""
import argparse, json, os, sys, types
import torch
sys.path.insert(0, os.path.dirname(__file__))
from weights import Checkpoint, ROOT

# ---- CPU stand-ins for inference/kernel.py (from tuff/ds_trace.py) ----------------------------------------------


def pow2(s):
    return torch.pow(2.0, s.view(torch.uint8).float() - 127)


def pow2_ceil(v):
    return torch.pow(2.0, torch.ceil(torch.log2(v)))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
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
    bo, bi = -(-w.shape[0] // s.shape[0]), -(-w.shape[1] // s.shape[1])
    return w.float() * blocks(pow2(s), w.shape, bo, bi)


FP4_PAIRS = torch.stack([torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])[i] for i in
                         (torch.arange(256) & 15, torch.arange(256) >> 4)], -1)


def dequant_fp4(w, s):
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
    b, m, h, d = q.shape
    o = torch.empty(b, m, h, d)
    sink = attn_sink.float()[None, :, None]
    for bi in range(b):
        for s0 in range(0, m, chunk):
            idx = topk_idxs[bi, s0:s0 + chunk].long()
            g = kv[bi][idx.clamp_min(0)].float()
            sc = torch.einsum("chd,ckd->chk", q[bi, s0:s0 + chunk].float(), g) * softmax_scale
            sc = sc.masked_fill((idx < 0)[:, None, :], -torch.inf)
            mx = torch.maximum(sc.amax(-1, keepdim=True), sink)
            p = torch.exp(sc - mx)
            o[bi, s0:s0 + chunk] = torch.einsum("chk,ckd->chd", p, g) / (p.sum(-1, keepdim=True) + torch.exp(sink - mx))
    return o


def _no_act_quant(x, *a, inplace=False, **k):
    return x if inplace else (x, None)


def _no_fp4_act_quant(x, *a, **k):
    return x


def import_reference(root=ROOT, act_quant_on=True):
    """act_quant_on=False: activations stay in full precision (no FP8/FP4 activation emulation), i.e. the ideal math
    the card approximates with bf16, to separate the card's own error from the checkpoint's activation quantization."""
    kernel = types.ModuleType("kernel")
    for f in (act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn):
        setattr(kernel, f.__name__, f)
    if not act_quant_on:
        kernel.act_quant, kernel.fp4_act_quant = _no_act_quant, _no_fp4_act_quant
    ip = types.ModuleType("image_processor")
    ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = 0, 1, 2, 3
    vision = types.ModuleType("vision")
    vision.ViT = vision.Aligner = None
    sys.modules.update(kernel=kernel, image_processor=ip, vision=vision)
    sys.path.insert(0, os.path.join(root, "inference"))
    import model as M
    return M


# ---- building layers with real weights --------------------------------------------------------------------------


def make_args(M, max_seq_len=4096):
    cfg = json.load(open(os.path.join(ROOT, "inference", "config.json")))
    cfg.update(max_batch_size=1, max_seq_len=max_seq_len, vision_n_layers=0, temperature=0,
               engram_layer_ids=[], engram_num_embeddings=[])
    return M.ModelArgs(**cfg)


def load_block(M, args, ck, L, experts=True):
    """experts=False: the routed experts stay without data (7 GB less to read; enough for everything but ffn.forward).
    experts="lazy": each one is read when a token first needs it."""
    with torch.device("meta"):
        blk = M.Block(L, args, None)
    pre = f"layers.{L}."

    def put(n, p):
        t = ck.raw(pre + n)
        if p.dtype == torch.float4_e2m1fn_x2:
            t = t.view(torch.uint8).view(torch.float4_e2m1fn_x2)
        elif p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            pass
        elif t.dtype == torch.float8_e4m3fn:        # wo_a: stored fp8, used dequantized
            t = dequant_fp8(t, ck.raw(pre + n.replace(".weight", ".scale")))
        else:
            t = t.float()                           # activations run in fp32 (as tuff's ds_trace.py)
        *path, leaf = n.split(".")
        mod = blk
        for q in path:
            mod = getattr(mod, q)
        mod._parameters[leaf] = t
        if leaf == "weight" and getattr(mod, "scale", None) is not None:
            t.scale = mod.scale
        elif leaf == "scale" and mod._parameters.get("weight") is not None:
            mod._parameters["weight"].scale = t

    lazy = {}
    for n, p in list(blk.named_parameters()):
        if experts is not True and ".experts." in n:
            lazy.setdefault(int(n.split(".experts.")[1].split(".")[0]), []).append((n, p))
        else:
            put(n, p)
    if experts == "lazy":
        for e, ps in lazy.items():
            def hook(mod, _in, e=e, ps=ps):
                if ps and hasattr(ck, "fetch"):
                    ck.fetch(f"{pre}ffn.experts.{e}.")
                for n, p in ps:
                    put(n, p)
                ps.clear()
            blk.ffn.experts[e].register_forward_pre_hook(hook)
    for mod in blk.modules():
        if getattr(mod, "scale", None) is not None and "weight" in mod._parameters:
            mod.weight.scale = mod.scale
        for n, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "meta":
                mod._buffers[n] = torch.full(b.shape, -torch.inf if n == "score_state" else 0, dtype=b.dtype)
        if isinstance(mod, M.Attention):
            osl, theta = (args.original_seq_len, args.compress_rope_theta) if mod.compress_ratio else (0, args.rope_theta)
            M.precompute_freqs_cis.cache_clear()
            mod._buffers["freqs_cis"] = M.precompute_freqs_cis(args.rope_head_dim, args.max_seq_len, osl, theta,
                                                               args.rope_factor, args.beta_fast, args.beta_slow)
            if mod.indexer is not None:
                mod.indexer.freqs_cis = mod._buffers["freqs_cis"]
    return blk


def state_of(blk):
    """The layer's caches (what a decode step reads), cloned."""
    return {n: b.clone() for n, b in blk.named_buffers() if n.endswith(("cache", "_state"))}


def tokens(n):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer.json"))
    text = open(os.path.join(ROOT, "inference", "model.py")).read()
    ids = tok.compile().encode(text).ids
    return torch.tensor(ids[: n + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,2,3")
    ap.add_argument("--prefill", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1, help="decode steps (extra ones saved in out['steps'])")
    ap.add_argument("--no-actquant", action="store_true", help="no FP8/FP4 activation quantization")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(os.cpu_count())
    M = import_reference(act_quant_on=not a.no_actquant)
    args = make_args(M)
    ck = Checkpoint()
    Ls = [int(x) for x in a.layers.split(",")]
    blocks_ = {L: load_block(M, args, ck, L) for L in Ls}
    ids = tokens(a.prefill + a.steps - 1)
    emb = ck.raw("embed.weight")[ids].float()                  # [P+1, 5120]
    out = {"layers": Ls, "prefill": a.prefill, "ids": ids, "steps": {}}

    gate_idx = {}
    for L in Ls:                                   # record the routed experts of the last token of every call
        blocks_[L].ffn.gate.register_forward_hook(
            lambda m, i, o, L=L: gate_idx.__setitem__(L, o[1].reshape(-1, o[1].shape[-1])[-1].clone()))

    def run(x, start):
        h = x.view(1, x.shape[0], 1, -1).repeat(1, 1, args.hc_mult, 1)
        pre_mix = M.make_identity_pre_mix(h, args.hc_mult)
        rec = {}
        for L in Ls:
            rec[L] = {"h_in": h.clone(), "pre_in": pre_mix.clone()}
            if start > 0:
                rec[L]["state"] = state_of(blocks_[L])
            with torch.inference_mode():
                h, pre_mix = blocks_[L](h, start, pre_mix, None)
            rec[L]["h_out"], rec[L]["pre_out"] = h.clone(), pre_mix.clone()
            if L in gate_idx:
                rec[L]["experts"] = gate_idx[L]
            print(f"layer {L} start {start}: |h| {h.norm():.3e}", flush=True)
        return rec

    run(emb[: a.prefill], 0)
    out["decode"] = run(emb[a.prefill: a.prefill + 1], a.prefill)
    for t in range(1, a.steps):              # later steps: inputs/outputs only (the card carries its own caches)
        r = run(emb[a.prefill + t: a.prefill + t + 1], a.prefill + t)
        out["steps"][a.prefill + t] = {L: {k: v for k, v in r[L].items() if k != "state"} for L in r}
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    path = os.path.join(os.path.dirname(__file__), "results", f"ref_L{'_'.join(map(str, Ls))}_p{a.prefill}" + (f"_s{a.steps}" if a.steps > 1 else "") + ("_noaq" if a.no_actquant else "") + ".pt")
    torch.save(out, path)
    print("saved", path)


if __name__ == "__main__":
    main()
