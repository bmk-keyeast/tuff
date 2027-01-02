"""The card continues a text by itself: the whole model on one p150a (engine/card_model.py), greedy, one token per step. Experts that are not on the card are read
from the checkpoint when a token wants them (least recently used ones leave), the engram rows of each token come by HTTP range from the public checkpoint.

    PYTHONPATH=<dir with tokenizers 0.22> python generate.py "대한민국의 수도는" 8 [slots]"""
import os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "engine"), os.path.join(HERE, "bench"), HERE]
import ttnn
import ref as R
from accept import RangeRows, patch_small_engram
from card_model import Model
from common import open_dev, save
from weights import ROOT, Checkpoint


class EngramRows:
    """rows(ids) -> {layer: [6144]} for the last token of ids"""

    def __init__(self, ck, args):
        import json
        from engram import EngramLayout, NgramHashState
        from tokenizers import Tokenizer
        full = json.load(open(os.path.join(ROOT, "inference", "config.json")))
        ea = type("E", (), dict(vars(args), engram_layer_ids=full["engram_layer_ids"], engram_num_embeddings=full["engram_num_embeddings"]))
        tok = self.tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer.json"))

        class Tok:
            backend_tokenizer = tok

            def __len__(self):
                return tok.get_vocab_size(with_added_tokens=True)
        self.lay = EngramLayout.from_args(ea); self.st = NgramHashState(ea, self.lay, Tok()); self.rr = RangeRows(ck)

    def __call__(self, ids, first=0):
        """{layer: [len(ids) - first, 6144]}, the whole text hashed again each time (microseconds next to the download)"""
        h = self.st(torch.tensor(ids)[None], 0)[0][first:]; out = {}
        for li, L in enumerate(self.lay.layer_ids):
            u, inv = h[:, li].reshape(-1).unique(return_inverse=True); w, s = (self.rr.rows(f"layers.{L}.engram.embed.{n}", u)[0] for n in ("weight", "scale")); s = R.pow2(s)
            out[L] = (w.view(torch.float8_e4m3fn).float().unflatten(-1, (s.shape[1], -1)) * s[..., None]).flatten(-2).bfloat16().float()[inv].view(h.shape[0], -1)
        return out


def main(prompt, n, slots=1215):
    torch.set_default_dtype(torch.float32); torch.set_num_threads(8); M = R.import_reference(); args = R.make_args(M); ck = Checkpoint(); patch_small_engram(ck, (1, 14)); rows = EngramRows(ck, args)
    ids = [0] + rows.tok.encode(prompt, add_special_tokens=False).ids; P = len(ids); rw = rows(ids); print(f"{P} prompt tokens, engram rows read", flush=True)
    dev = open_dev(640); m = Model(dev, ck, M, args, slots, log=lambda s: print(s, flush=True)); m.compile(lambda s: None); log = []
    for pos in range(P + n - 1):
        if pos >= P: rw = {L: torch.cat([v, rows(ids, pos)[L]]) for L, v in rw.items()}
        l0, t = m.pool.loads, time.time(); k = m.step(ids[pos], pos, {L: v[pos] for L, v in rw.items()}); log.append(dict(pos=pos, s=time.time() - t, loaded=m.pool.loads - l0, top=float(m.logits[1].softmax(0).max())))
        if pos >= P - 1: ids.append(k)
        print(f"{pos}: {rows.tok.decode([ids[pos]])!r} -> {rows.tok.decode([k])!r} ({log[-1]['top']:.2f})  {log[-1]['loaded']} experts loaded, {log[-1]['s']:.1f} s", flush=True)
        if k == 1: break
    print("TEXT:", rows.tok.decode(ids[1:]), flush=True); save("generate.json", dict(prompt=prompt, ids=ids, text=rows.tok.decode(ids[1:]), steps=log, evictions=m.pool.evictions)); ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *(int(v) for v in sys.argv[3:]))
