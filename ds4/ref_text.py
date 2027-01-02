"""Reference for the whole model on the first N tokens of a text: every layer's output for every position, from DeepSeek's own model.py on the CPU,
reading only the experts these tokens use (the model is 297 GB; N = 16 needs about 40). Two passes side by side: `aq` with the checkpoint's activation
quantization, as the model is meant to run, and `ideal` without it, which is what the card computes. Their distance is the yardstick for the card's error.

    PYTHONPATH=<dir with tokenizers 0.22> python ref_text.py "korean prose" 16      -> $DS4_TMP/text_korean_prose_16.pt
"""
import os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref as R
from accept import SHARED, TMP, engram_forward, patch_small_engram, sequences
from weights import Checkpoint


def main(text, N):
    torch.set_default_dtype(torch.float32); torch.set_num_threads(12)
    M = R.import_reference(); args = R.make_args(M); ck = Checkpoint(); patch_small_engram(ck, (1, 14)); sh = M.shared_attn
    ids = sequences(320)[1][text][:N]; eng = {L: v[text][:N] for L, v in torch.load(os.path.join(TMP, "engram.pt")).items()}
    quant = {"aq": (M.act_quant, M.fp4_act_quant), "ideal": (R._no_act_quant, R._no_fp4_act_quant)}
    h = ck.raw("embed.weight")[ids].float()[None, :, None].repeat(1, 1, args.hc_mult, 1)
    st = {m: dict(h=h, pre=M.make_identity_pre_mix(h, args.hc_mult), shared={}) for m in quant}
    out = {m: dict(h=[], pre=[], experts=[], scores=[]) for m in quant}; t0 = time.time()
    for L in range(args.n_layers):
        blk = R.load_block(M, args, ck, L, experts="lazy"); rec = []; W, B = blk.ffn.gate.weight.float(), blk.ffn.gate.bias.float(); blk.ffn.gate.register_forward_hook(lambda _m, i, o: rec.append((o[1], torch.nn.functional.softplus(i[0].float().view(-1, args.dim) @ W.t()).sqrt() + B)))
        for m, s in st.items():
            M.act_quant, M.fp4_act_quant = quant[m]
            for a in SHARED: setattr(sh, a, s["shared"].get(a))
            h = engram_forward(ck, M, args, L, s["h"], eng[L]) if L in eng else s["h"]
            with torch.inference_mode(): h, pre = blk(h, 0, s["pre"], None)
            s["h"], s["pre"] = h.clone(), pre.clone(); s["shared"] = {a: getattr(sh, a).clone() for a in SHARED if getattr(sh, a) is not None}
            o = out[m]; o["h"].append(s["h"][0]); o["pre"].append(s["pre"][0]); ix, sc = rec.pop(); o["experts"].append(ix.view(N, -1).clone()); o["scores"].append(sc.clone()); assert torch.equal(sc.topk(ix.shape[-1]).indices.sort(-1)[0], ix.view(N, -1).sort(-1)[0].long())
        d = ((st["aq"]["h"] - st["ideal"]["h"]).norm() / st["ideal"]["h"].norm()).item()
        print(f"layer {L}: {time.time() - t0:.0f} s, aq vs ideal {d:.4f}, tokens with the same experts {(out['aq']['experts'][L].sort(-1)[0] == out['ideal']['experts'][L].sort(-1)[0]).all(-1).sum()}/{N}, experts {len(out['ideal']['experts'][L].unique())}", flush=True)
    norm, head = ck.raw("norm.weight").float(), ck.raw("head.weight").float()
    for m, s in st.items():
        x = (s["pre"][0][..., None] * s["h"][0]).sum(1); x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + args.norm_eps) * norm
        lg = x @ head.t(); t = lg.topk(5); out[m].update(x=x, argmax=lg.argmax(-1), top=t.indices, top_logits=t.values)
    res = dict(text=text, ids=ids, eng=eng, **out); p = os.path.join(TMP, f"text_{text.replace(' ', '_')}_{N}.pt"); torch.save(res, p); print("saved", p)
    full = torch.load(os.path.join(TMP, "main.pt"), mmap=True)[text]["argmax"][:N]; print("argmax as in the full run (aq / ideal):", (out["aq"]["argmax"] == full).sum().item(), (out["ideal"]["argmax"] == full).sum().item(), "of", N)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
