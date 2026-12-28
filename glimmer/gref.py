"""Muse Glimmer 1.5 30B (text) and its DFlash-2 drafter, written out in plain float32 torch: the specification the C++
engine (engine/glimmer.cpp) is checked against.

    python glimmer/gref.py          # self-check against transformers' MuseGlimmer on a tiny random config (needs >= 5.27)

Target   52 pre/post-normed layers: gated GQA attention (32 q heads, 2 kv heads, q and k RMS-normed without weights, q
         scaled by 3.87) and a SwiGLU MLP. Every 4th layer attends globally without positions, the others over the last
         2048 tokens with RoPE. Embeddings are RMS-normed; logits go through 20 * tanh(z * 0.196 / 20).
Drafter  5 bidirectional layers over [context, block]: the context keys and values come from the target's hidden states
         after layers 1, 13, 25, 37, 49; the block is the last token and 15 mask tokens (raw embeddings). A two-tap
         grouped convolution with input-dependent taps sits before and after each sublayer. The selector walks the top
         16 candidates of each position, adding a low-rank score of (previous token, candidate).
"""
import math

import torch
import torch.nn.functional as F

EPS_POST = 1e-8


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rope_tables(pos, head_dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    f = pos.float()[:, None] * inv[None]
    return torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()


def rope(x, cos, sin):
    """x [heads, T, hd]; cos, sin [T, hd] (half-split order)"""
    h = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin


class Target:
    """W: callable name -> float32 tensor ("layers.3.mlp.up_proj", "norm", "embed_tokens", "lm_head"); c: text_config
    as a dict."""

    def __init__(self, W, c):
        self.W, self.c, self.cache, self.t = W, c, {}, 0

    def embed(self, ids):
        return rms(F.embedding(torch.as_tensor(ids), self.W("embed_tokens")), self.c["rms_norm_eps"])

    def layer(self, L, x, pos, past=None):
        """x [T, d] at positions pos; past: (k, v) [kv, S, hd] of earlier positions 0..S-1 -> (x, (k, v))"""
        c, W, p = self.c, self.W, f"layers.{L}."
        T, hd, H, KV = x.shape[0], c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        cn = lambda v, name, eps: rms(v, eps) * (1 + W(p + name))
        h = cn(x, "input_layernorm", c["rms_norm_eps"])
        q = F.linear(h, W(p + "self_attn.q_proj")).view(T, H, hd).transpose(0, 1)
        k = F.linear(h, W(p + "self_attn.k_proj")).view(T, KV, hd).transpose(0, 1)
        v = F.linear(h, W(p + "self_attn.v_proj")).view(T, KV, hd).transpose(0, 1)
        q, k = rms(q, c["rms_norm_eps"]) * c["qk_scale_factor"], rms(k, c["rms_norm_eps"])
        local = c["layer_types"][L] == "sliding_attention"
        if c["layer_rope_theta"][L]:
            cos, sin = rope_tables(pos, hd, c["rope_parameters"]["rope_theta"])
            q, k = rope(q, cos, sin), rope(k, cos, sin)
        if past is not None:
            k, v = torch.cat([past[0], k], 1), torch.cat([past[1], v], 1)
        S = k.shape[1]
        i, j = pos[:, None], torch.arange(S)[None]
        ok = (j <= i) & ((j > i - c["sliding_window"]) if local else True)
        mask = torch.where(ok, 0.0, -math.inf)
        kk, vv = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
        a = torch.softmax(q @ kk.transpose(1, 2) * hd ** -0.5 + mask, -1) @ vv
        a = a.transpose(0, 1).reshape(T, H * hd) * torch.sigmoid(F.linear(h, W(p + "self_attn.gate_proj")))
        x = x + cn(F.linear(a, W(p + "self_attn.o_proj")), "post_attention_layernorm", c["post_norm_eps"])
        h = cn(x, "pre_feedforward_layernorm", c["rms_norm_eps"])
        h = F.silu(F.linear(h, W(p + "mlp.gate_proj"))) * F.linear(h, W(p + "mlp.up_proj"))
        x = x + cn(F.linear(h, W(p + "mlp.down_proj")), "post_feedforward_layernorm", c["post_norm_eps"])
        return x, (k, v)

    def head(self, x):
        """logits after the final norm, output multiplier and soft cap"""
        c = self.c
        z = F.linear(rms(x, c["rms_norm_eps"]) * self.W("norm"), self.W("lm_head"))
        s = c["final_logit_softcapping"]
        return s * torch.tanh(z * c["output_multiplier"] / s)

    def verify(self, ids, taps=()):
        """Runs ids at positions t.. (nothing committed) -> (final residual [m, d], {layer: residual after it})"""
        pos, x, self.new, hid = torch.arange(self.t, self.t + len(ids)), self.embed(ids), {}, {}
        for L in range(self.c["num_hidden_layers"]):
            x, self.new[L] = self.layer(L, x, pos, self.cache.get(L))
            if L in taps:
                hid[L] = x
        return x, hid

    def commit(self, j):
        self.t += j
        self.cache = {L: (k[:, :self.t], v[:, :self.t]) for L, (k, v) in self.new.items()}


class Drafter:
    """W: callable name -> float32 tensor of the assistant checkpoint; c: its config dict; embed: the target's raw
    embedding rows by id; head: hidden -> the target's LM head product (no multiplier, no cap)."""

    def __init__(self, W, c, embed, head):
        self.W, self.c, self.embed_raw, self.head = W, c, embed, head
        self.ctx = [None] * c["num_hidden_layers"]                       # per layer (k, v) of the committed context
        self.n = 0

    def norm(self, x, name):
        return rms(x, self.c["rms_norm_eps"]) * self.W(name)

    def kv(self, L, h, pos):
        c, p, hd, KV = self.c, f"layers.{L}.self_attn.", self.c["head_dim"], self.c["num_key_value_heads"]
        k = F.linear(h, self.W(p + "k_proj")).view(-1, KV, hd)
        v = F.linear(h, self.W(p + "v_proj")).view(-1, KV, hd).transpose(0, 1)
        cos, sin = rope_tables(pos, hd, c["rope_parameters"]["rope_theta"])
        return rope(self.norm(k, p + "k_norm").transpose(0, 1), cos, sin), v

    def catch_up(self, hid):
        """hid: the target's residuals after dflash_config.target_layer_ids, concatenated, of newly committed tokens"""
        h = self.norm(F.linear(hid, self.W("fc")), "hidden_norm")
        pos = torch.arange(self.n, self.n + len(h))
        for L in range(self.c["num_hidden_layers"]):
            k, v = self.kv(L, h, pos)
            if self.ctx[L] is not None:
                k, v = torch.cat([self.ctx[L][0], k], 1), torch.cat([self.ctx[L][1], v], 1)
            self.ctx[L] = (k, v)
        self.n += len(h)

    def conv(self, x, coef, base):
        """x [B, d]; coef [B, taps, groups]; base [taps, d]: tap i multiplies the row i back (rows before the block: 0)"""
        g = self.c["dflash_config"]["conv_group_size"]
        y = 0
        for tap in range(base.shape[0]):
            xs = torch.cat([torch.zeros(tap, x.shape[1]), x[:len(x) - tap]])
            y = y + (base[tap] + coef[:, tap].repeat_interleave(g, -1)) * xs
        return y

    def block(self, ids):
        """ids: the last token and block_size - 1 mask tokens, at positions n.. -> final hidden [B, d]"""
        c, W = self.c, self.W
        B, hd, H, KV = len(ids), c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        x, pos, taps = self.embed_raw(ids), torch.arange(self.n, self.n + len(ids)), c["dflash_config"]["conv_kernel_size"]
        cos, sin = rope_tables(pos, hd, c["rope_parameters"]["rope_theta"])
        for L in range(c["num_hidden_layers"]):
            p = f"layers.{L}."
            h = self.norm(x, p + "input_layernorm")
            co = F.linear(h, W(p + "attention_conv.kernel_projection")).view(B, 2, taps, -1)
            h = self.conv(h, co[:, 0], W(p + "attention_conv.base_kernel")[0])
            q = self.norm(F.linear(h, W(p + "self_attn.q_proj")).view(B, H, hd), p + "self_attn.q_norm")
            q = rope(q.transpose(0, 1), cos, sin)
            k, v = self.kv(L, h, pos)
            w = c["sliding_window"]                                      # context within the window of each query
            k, v = torch.cat([self.ctx[L][0], k], 1), torch.cat([self.ctx[L][1], v], 1)
            j, i = torch.arange(k.shape[1])[None], pos[:, None]
            mask = torch.where((j - i).abs() < w, 0.0, -math.inf)
            r = H // KV
            a = torch.softmax(q @ k.repeat_interleave(r, 0).transpose(1, 2) * hd ** -0.5 + mask, -1) @ v.repeat_interleave(r, 0)
            h = F.linear(a.transpose(0, 1).reshape(B, H * hd), W(p + "self_attn.o_proj"))
            x = x + self.conv(h, co[:, 1], W(p + "attention_conv.base_kernel")[1])
            h = self.norm(x, p + "post_attention_layernorm")
            co = F.linear(h, W(p + "mlp_conv.kernel_projection")).view(B, 2, taps, -1)
            h = self.conv(h, co[:, 0], W(p + "mlp_conv.base_kernel")[0])
            h = F.linear(F.silu(F.linear(h, W(p + "mlp.gate_proj"))) * F.linear(h, W(p + "mlp.up_proj")), W(p + "mlp.down_proj"))
            x = x + self.conv(h, co[:, 1], W(p + "mlp_conv.base_kernel")[1])
        return self.norm(x, "norm")

    def lattice(self, h, anchor):
        """h [n, d]: hidden states of the mask positions -> (candidates [n, k], scores [n, k, k]: previous x next)"""
        k = self.c["dflash_config"]["selector_top_k"]
        unary, cand = torch.topk(self.head(h), k, -1)
        gate = F.linear(h, self.W("candidate_selector.hidden_projection"))
        prev = torch.cat([torch.full((1, k), int(anchor)), cand[:-1]])
        P, S = self.W("candidate_selector.predecessor_codebook"), self.W("candidate_selector.successor_codebook")
        return cand, unary[:, None] + torch.einsum("npr,nr,ncr->npc", P[prev], gate, S[cand])

    def propose(self, anchor):
        """greedy walk over the lattice -> block_size - 1 drafts"""
        dc = self.c["dflash_config"]
        h = self.block(torch.tensor([anchor] + [dc["mask_token_id"]] * (dc["block_size"] - 1)))
        cand, s = self.lattice(h[1:], anchor)
        out, prev = [], 0
        for i in range(len(cand)):
            prev = int(s[i, prev].argmax())
            out.append(int(cand[i, prev]))
        return out


def generate(target, drafter, prompt, n):
    """greedy speculative decoding -> (tokens, tokens accepted per pass)"""
    taps = drafter.c["dflash_config"]["target_layer_ids"] if drafter else ()
    x, hid = target.verify(prompt, taps)
    target.commit(len(prompt))
    out, per = [int(target.head(x[-1:]).argmax())], []
    if drafter:
        drafter.catch_up(torch.cat([hid[L] for L in taps], -1))
    while len(out) < n:
        ids = [out[-1]] + (drafter.propose(out[-1]) if drafter else [])
        x, hid = target.verify(ids, taps)
        pred = target.head(x).argmax(-1).tolist()
        j = 1
        while j < len(ids) and ids[j] == pred[j - 1]:
            j += 1
        target.commit(j)
        if drafter:
            drafter.catch_up(torch.cat([hid[L][:j] for L in taps], -1))
        out += pred[:j]
        per.append(j)
    return out[:n], per


# ---------------------------------------------------------------- tiny random models for tests
def tiny_config(layers=4):
    kinds = ["sliding_attention"] * 3 + ["full_attention"]
    lt = (kinds * layers)[:layers]
    return dict(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=layers, num_attention_heads=8,
                num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-5, post_norm_eps=EPS_POST, qk_scale_factor=3.87,
                output_multiplier=0.19611613513818404, final_logit_softcapping=20.0, sliding_window=32,
                rope_parameters=dict(rope_theta=500000.0, rope_type="default"), max_position_embeddings=4096,
                layer_types=lt, layer_rope_theta=[500000.0 if k == "sliding_attention" else 0 for k in lt],
                hidden_activation="silu", pad_token_id=0, bos_token_id=1, eos_token_id=2, attention_bias=False)


def tiny_draft_config(c, layers=2):
    return dict(hidden_size=c["hidden_size"], intermediate_size=c["intermediate_size"], num_hidden_layers=layers,
                num_attention_heads=8, num_key_value_heads=4, head_dim=32, rms_norm_eps=1e-5, sliding_window=32,
                vocab_size=c["vocab_size"], rope_parameters=c["rope_parameters"],
                dflash_config=dict(block_size=8, mask_token_id=511, target_layer_ids=[0, 2], conv_kernel_size=2,
                                   conv_group_size=16, selector_rank=32, selector_top_k=4))


def tiny_weights(c, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, k=None: torch.randn(*s, generator=g) / math.sqrt(k or s[-1])
    d, I, H, KV, hd = (c[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim"))
    w = {"embed_tokens": r(c["vocab_size"], d, k=1), "lm_head": 8 * r(c["vocab_size"], d), "norm": 1 + 0.2 * r(d, k=1)}
    for L in range(c["num_hidden_layers"]):
        p = f"layers.{L}."
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            w[p + n] = 0.2 * r(d, k=1)
        for n, o, i in (("q", H * hd, d), ("k", KV * hd, d), ("v", KV * hd, d), ("gate", H * hd, d), ("o", d, H * hd)):
            w[p + f"self_attn.{n}_proj"] = r(o, i)
        for n, o, i in (("gate", I, d), ("up", I, d), ("down", d, I)):
            w[p + f"mlp.{n}_proj"] = r(o, i)
    return w


def tiny_draft_weights(c, seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, k=None: torch.randn(*s, generator=g) / math.sqrt(k or s[-1])
    d, I, H, KV, hd = (c[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim"))
    dc = c["dflash_config"]
    t, gr = dc["conv_kernel_size"], d // dc["conv_group_size"]
    w = {"fc": r(d, d * len(dc["target_layer_ids"])), "hidden_norm": 1 + 0.2 * r(d, k=1), "norm": 1 + 0.2 * r(d, k=1),
         "candidate_selector.hidden_projection": r(dc["selector_rank"], d),
         "candidate_selector.predecessor_codebook": r(c["vocab_size"], dc["selector_rank"]),
         "candidate_selector.successor_codebook": r(c["vocab_size"], dc["selector_rank"])}
    for L in range(c["num_hidden_layers"]):
        p = f"layers.{L}."
        for n in ("attention_conv", "mlp_conv"):
            w[p + n + ".base_kernel"] = 0.3 * r(2, t, d, k=1)
            w[p + n + ".kernel_projection"] = r(2 * t * gr, d)
        for n in ("input_layernorm", "post_attention_layernorm"):
            w[p + n] = 1 + 0.2 * r(d, k=1)
        for n in ("q_norm", "k_norm"):
            w[p + f"self_attn.{n}"] = 1 + 0.2 * r(hd, k=1)
        for n, o, i in (("q", H * hd, d), ("k", KV * hd, d), ("v", KV * hd, d), ("o", d, H * hd)):
            w[p + f"self_attn.{n}_proj"] = r(o, i)
        for n, o, i in (("gate", I, d), ("up", I, d), ("down", d, I)):
            w[p + f"mlp.{n}_proj"] = r(o, i)
    return w


def tiny(layers=4):
    """-> (target config, target weights, drafter config, drafter weights)"""
    c = tiny_config(layers)
    dc = tiny_draft_config(c)
    return c, tiny_weights(c), dc, tiny_draft_weights(dc)


def tiny_models(layers=4):
    c, w, dc, dw = tiny(layers)
    t = Target(w.__getitem__, c)
    return t, Drafter(dw.__getitem__, dc, lambda i: w["embed_tokens"][torch.as_tensor(i)], lambda h: F.linear(h, w["lm_head"]))


def main():
    ids = torch.randint(3, 500, (90,), generator=torch.Generator().manual_seed(3)).tolist()     # past the 32-token window
    c, w, dc, _ = tiny()
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
    cfg = MuseGlimmerTextConfig(**c)
    cfg._attn_implementation = "eager"
    m = MuseGlimmerTextModel(cfg).eval()
    m.load_state_dict({k + ".weight": v for k, v in w.items() if k != "lm_head"})
    with torch.no_grad():
        want = m(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
    t = Target(w.__getitem__, c)
    x, _ = t.verify(ids)
    got = rms(x, c["rms_norm_eps"]) * w["norm"]
    err = ((got - want).abs().amax(1) / want.abs().amax(1)).max()
    print(f"ref == transformers: {len(ids)} tokens, max relative error {err:.1e}")
    assert err < 1e-4
    t = Target(w.__getitem__, c)                                         # blocks with rollback == one pass
    rows, i = [], 0
    for m_, j in ((40, 40), (8, 3), (8, 8), (8, 1), (8, 5), (8, 8), (16, 16), (9, 9)):
        rows.append(t.verify(ids[i:i + m_])[0][:j])
        t.commit(j)
        i += j
    err = ((torch.cat(rows) - x[:i]).abs().amax(1) / x[:i].abs().amax(1)).max()
    print(f"blocks with rollback == one pass: max relative error {err:.1e}")
    assert err < 1e-4
    from transformers import MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel    # DFlash (1): the shared part
    ac = MuseGlimmerAssistantConfig(**{k: v for k, v in dc.items() if k != "dflash_config"}, block_size=8, mask_token_id=511,
                                    target_layer_ids=[0, 2])
    ac._attn_implementation = "eager"
    am = MuseGlimmerAssistantModel(ac).eval()
    dw = tiny_draft_weights(dc)
    sd = {("encoder.fc.weight" if k == "fc" else "encoder.output_norm_enc.weight" if k == "hidden_norm" else k + ".weight"): v
          for k, v in dw.items() if "conv" not in k and "selector" not in k}
    am.load_state_dict(sd)
    flat = dict(dw)                                                      # convolutions that pass their input through
    for L in range(dc["num_hidden_layers"]):
        for n in ("attention_conv", "mlp_conv"):
            b = torch.zeros_like(dw[f"layers.{L}.{n}.base_kernel"])
            b[:, 0] = 1
            flat[f"layers.{L}.{n}.base_kernel"], flat[f"layers.{L}.{n}.kernel_projection"] = b, torch.zeros_like(dw[f"layers.{L}.{n}.kernel_projection"])
    d = Drafter(flat.__getitem__, dc, lambda i: w["embed_tokens"][i], None)
    hid = torch.randn(20, 256, generator=torch.Generator().manual_seed(5))
    d.catch_up(hid)
    blk = torch.tensor([7] + [511] * 7)
    with torch.no_grad():
        want = am(noise_embeds=w["embed_tokens"][blk][None], context_hidden_states=hid[None], use_cache=False).last_hidden_state[0]
    err = ((d.block(blk) - want).abs().amax(1) / want.abs().amax(1)).max()
    print(f"drafter with pass-through convolutions == transformers' DFlash: max relative error {err:.1e}")
    assert err < 1e-4
    t, _ = tiny_models()
    plain, _ = generate(t, None, ids[:20], 40)
    spec, per = generate(*tiny_models(), ids[:20], 40)
    print(f"speculative == greedy: {spec == plain}, {len(per)} passes")
    assert spec == plain


if __name__ == "__main__":
    with torch.no_grad():
        main()
