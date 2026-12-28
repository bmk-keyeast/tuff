"""The card engine (build/glimmer) against the specification (gref.py), on ttsim or a card: random weights are written as
Hugging Face snapshots (float and Meta's INT4 packing), the engine runs them, and every pass it logs is replayed.

    python glimmer/test_sim.py build/glimmer --sim [--size tiny|real] [--forced] [-n 40]

    tiny    4 layers of width 512, checked against the window, the ring and several compactions
    real    1 local + 1 global layer, the head and a 1-layer drafter at the 30B model's sizes: do the buffers fit
    forced  the engine is told what to emit, and drafts it with every 5th token wrong: passes keep 5 tokens and roll 3 back
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gref  # noqa: E402


def bfp(w, mb):
    """W [out, in] as tiles.h stores it: blocks of 16 outputs, the better of two exponents"""
    if len(w) > 4096:
        return torch.cat([bfp(x, mb) for x in w.split(4096)])
    x = F.pad(w, (0, 0, 0, -len(w) % 16)).reshape(-1, 16, w.shape[1])
    a = x.abs().amax(1)
    e = torch.frexp(torch.where(a > 0, a, torch.ones_like(a)))[1] - 1
    qs = []
    for de in (0, 1):
        step = torch.ldexp(torch.ones_like(a), e - de - (mb - 1))[:, None]
        qs.append(torch.round(x / step).clamp(1 - (1 << mb), (1 << mb) - 1) * step)
    err = [((q - x) ** 2).sum(1) for q in qs]
    return torch.where((err[1] < err[0])[:, None], qs[1], qs[0]).reshape(-1, w.shape[1])[:len(w)]


ATTN_BITS = 4


def on_card(name, w, hd):
    """the weight the card computes with"""
    if w.ndim != 2 or "codebook" in name or "embed" in name:
        return w
    mb = 7 if "kernel_projection" in name or "hidden_projection" in name or (ATTN_BITS == 8 and "self_attn" in name) else 3
    if not name.endswith(("q_proj", "k_proj")):
        return bfp(w, mb)
    i = torch.arange(len(w))
    order = i // hd * hd + (i % 2) * (hd // 2) + i % hd // 2             # rotary pairs side by side
    out = torch.empty_like(w)
    out[order] = bfp(w[order], mb)
    return out


def int4(w):
    """-> (packed, scale, offset) and the values they stand for"""
    if len(w) > 4096:
        return [torch.cat(x) for x in zip(*(int4(x) for x in w.split(4096)))]
    N, K = w.shape
    g = w.reshape(N, K // 256, 256)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    s = ((hi - lo) / 15).half()
    o = (lo / s.float()).half()
    q = torch.round(g / s.float() - o.float()).clamp(0, 15)
    v = ((q + o.float()) * s.float()).reshape(N, K)
    q = q.reshape(N, K).to(torch.uint8)
    return q[:, ::2] | q[:, 1::2] << 4, s[..., 0], o[..., 0], v


def save(path, cfg, w, prefix, packed, hd):
    """empties w -> the weights the card computes with, large ones as bf16 rounded to nothing worse than the file"""
    from safetensors.torch import save_file
    t, held = {}, {}
    for n in list(w):
        full, x = n if n == "lm_head" else prefix + n, w.pop(n)
        if packed(n, x):
            t[full + ".weight_packed"], t[full + ".weight_scale"], t[full + ".weight_offset"], x = int4(x)
        else:
            t[full + ("" if "codebook" in n or "base_kernel" in n else ".weight")] = x.contiguous()
        x = on_card(n, x, hd)
        held[n] = x.bfloat16() if x.numel() > 1 << 24 and "embed" not in n else x                    # exact: 3 mantissa bits
    path.mkdir()
    save_file(t, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(cfg))
    return held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--size", default="tiny")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--forced", action="store_true")
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--turns", action="store_true", help="only: a conversation in three turns == its tokens as one prompt")
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--prompt", type=int, default=90)
    ap.add_argument("--attn-bits", type=int, default=4)
    a = ap.parse_args()
    global ATTN_BITS
    ATTN_BITS = a.attn_bits
    c = gref.tiny_config(4)
    if a.size == "tiny":
        c.update(hidden_size=512, intermediate_size=1024, vocab_size=2048)
        dc = gref.tiny_draft_config(c)
    else:
        c.update(hidden_size=6656, intermediate_size=19968, vocab_size=50512, num_hidden_layers=2, num_attention_heads=32, head_dim=128,
                 sliding_window=2048, layer_types=["sliding_attention", "full_attention"], layer_rope_theta=[500000.0, 0])
        dc = gref.tiny_draft_config(c, 1)
        dc.update(num_attention_heads=32, num_key_value_heads=8, head_dim=128, sliding_window=2048)
        dc["dflash_config"].update(block_size=16, target_layer_ids=[0, 1], selector_rank=256, selector_top_k=16)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        big = a.size == "real"
        pack = lambda n, x: x.ndim == 2 and x.shape[1] % 256 == 0 and "codebook" not in n and "conv" not in n and "hidden_proj" not in n and (big or "down" in n or "embed" in n)
        w = save(tmp / "t", dict(text_config=c), gref.tiny_weights(c), "model.language_model.", pack, c["head_dim"])
        dw = save(tmp / "d", dc, gref.tiny_draft_weights(dc), "", pack, dc["head_dim"])
        head = lambda h: torch.cat([F.linear(h, x.float()) for x in w["lm_head"].split(8192)], -1)
        mk = lambda: (gref.Target(lambda n: w[n].float(), c), None if a.no_draft else gref.Drafter(
            lambda n: dw[n].float(), dc, lambda i: w["embed_tokens"][torch.as_tensor(i)], head))
        prompt = torch.randint(3, 500, (a.prompt,), generator=torch.Generator().manual_seed(3)).tolist()

        def engine(*more, turns=(prompt,), n=a.n):
            cmd = [a.engine, "--model", str(tmp / "t"), "-n", str(n), "--ctx", "512", "--attn-bits", str(a.attn_bits), "--log", str(tmp / "log")] + ["--sim"] * a.sim + list(more)
            out = subprocess.run(cmd, input="".join(" ".join(map(str, t)) + "\n" for t in turns), stdout=subprocess.PIPE, text=True)
            print("engine exit code", out.returncode, flush=True)
            assert out.returncode == 0
            lines = [[int(x) for x in s.split()] for s in out.stdout.splitlines() if s.strip() and s.replace(" ", "").isdigit()]       # ttsim prints too
            return lines if len(turns) > 1 else lines[-1]

        draft = [] if a.no_draft else ["--draft", str(tmp / "d")]
        if a.turns:
            parts = [prompt[:37], prompt[37:50], prompt[50:]]
            said = engine(*draft, turns=parts, n=6)
            whole = sum((p + s for p, s in zip(parts, said[:2])), []) + parts[2]
            one = engine(*draft, turns=[whole], n=6)
            print("turns:", said, "as one prompt:", one)
            assert [len(s) for s in said] == [6] * 3 and said[2] == one
            return
        if a.forced:
            text = torch.randint(3, 500, (a.n,), generator=torch.Generator().manual_seed(4)).tolist()
            draft += ["--force", " ".join(map(str, text))]
        got = engine(*draft)
        assert not a.forced or got == text
        log = [json.loads(x) for x in (tmp / "log").read_text().splitlines()]
    t, d = mk()
    taps = dc["dflash_config"]["target_layer_ids"] if d else ()
    z = lambda x: head(gref.rms(x, c["rms_norm_eps"]) * w["norm"])
    x, hid = t.verify(prompt, taps)
    t.commit(len(prompt))
    if d:
        d.catch_up(torch.cat([hid[L] for L in taps], -1))
    first = z(x[-1:])[0]
    errs, gaps, same, drafted, kept = [], [0.0 if a.forced else float((first.max() - first[got[0]]) / first.abs().max())], 0, 0, []
    row = {}
    for i, p in enumerate(log):
        assert p["t"] == t.t, (p["t"], t.t)
        if d and not a.forced:
            want = d.propose(p["ids"][0])
            same += sum(u == v for u, v in zip(want, p["ids"][1:]))
            drafted += len(want)
        x, hid = t.verify(p["ids"], taps)
        ref, m = z(x), len(p["ids"])
        for r in range(m):
            s = ref[r].abs().max()
            errs += [float((ref[r, k] - v).abs() / s) for k, v in p["top"][r]]
            row.setdefault(r, []).append(sum(errs[-4:]) / 4)
            gaps.append(float((ref[r].max() - ref[r, p["top"][r][0][0]]) / s))
        j = log[i + 1]["t"] - p["t"] if i + 1 < len(log) else len(got) - 1 - sum(kept)
        assert a.forced or all(p["ids"][r + 1] == p["top"][r][0][0] for r in range(j - 1))
        t.commit(j)
        kept.append(j)
        if d:
            d.catch_up(torch.cat([hid[L][:j] for L in taps], -1))
    print(f"{len(got)} tokens in {len(log)} passes, kept {kept}")
    print(f"logits: mean relative error {sum(errs) / max(1, len(errs)):.4f}, worst {max(errs, default=0):.4f}")
    print("  by row of the pass:", " ".join(f"{sum(v) / len(v):.4f}" for v in row.values()))
    print(f"the engine's first choice is at most {max(gaps):.4f} below the reference's best")
    if drafted:
        print(f"drafts equal to the reference's: {same} of {drafted}")
    # bf16 and bfp4 noise of a random network, whose choices are often near ties; what rows the cache shows: slots_test.cpp
    assert sum(errs) < 0.03 * len(errs) and max(errs, default=0) < 0.15 and max(gaps) < 0.15
    assert not drafted or same > 0.7 * drafted
    assert len(got) == a.n or a.n > len(got) > 0


if __name__ == "__main__":
    with torch.no_grad():
        main()
