"""Acceptance of the checkpoint's own draft head (DSpark, mtp.0-2), measured with the real 40-layer model on the CPU.

The model (297 GB of layers) does not fit in RAM, so layers are loaded one at a time and several token sequences go through
together (teacher forcing: every position's main-model argmax at once). Then, from every position p, DSpark drafts 5
tokens in one pass, exactly as model.py's forward_spec does, and draft i is checked against the main model's argmax.

Draft i+1 can be judged only when drafts 1..i equal the text (the main model has then seen the same prefix). Chains that leave
the text while still agreeing with the argmax are censored: a_i = P(draft i = argmax | drafts < i = text) is estimated
from the chains still alive, and the expected accepted length is 1 + a1 + a1 a2 + ... (greedy decoding).

    PYTHONPATH=<dir with tokenizers 0.22> python accept.py --len 320     state after each layer (a restart goes on from it) is kept in DS4_TMP (default /mnt/data500/dsv41-accept)
"""
import argparse, hashlib, http.client, json, os, sys, threading, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from weights import Checkpoint, ROOT
import ref as R

TMP = os.environ.get("DS4_TMP", "/mnt/data500/dsv41-accept")
URL = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/"


def sequences(n):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer.json"))
    here = os.path.dirname(os.path.abspath(__file__))
    srcs = {"code (python)": open(os.path.join(ROOT, "inference", "model.py")).read()[6000:],
            "english (markdown)": open(os.path.join(here, "..", "README.md")).read(),
            "english prose": open(os.path.join(here, "texts", "prose_en.txt")).read(),
            "korean prose": open(os.path.join(here, "texts", "prose_ko.txt")).read()}
    out = {}
    for k, t in srcs.items():
        ids = [0] + tok.encode(t, add_special_tokens=False).ids
        out[k] = torch.tensor(ids[:n])
    return tok, out


class RangeRows:
    """Rows of the two 101 GB engram tables by HTTP range (only the rows a text hashes to are read)."""

    def __init__(self, ck):
        self.ck, self.hdr, self.tl = ck, {}, threading.local()

    def _req(self, url, a, b):
        """One byte range over this thread's kept-alive connection."""
        u = urllib.parse.urlsplit(url); err = None
        for t in range(8):
            try:
                c = getattr(self.tl, "c", None)
                if c is None:
                    c = self.tl.c = http.client.HTTPSConnection(u.netloc, timeout=30)
                c.request("GET", u.path + "?" + u.query, headers={"Range": f"bytes={a}-{b - 1}"})
                r = c.getresponse(); d = r.read()
                if r.status != 206 or len(d) != b - a:
                    raise IOError(f"status {r.status}, {len(d)} bytes")
                return d
            except Exception as e:
                err = e; self.tl.c = None; time.sleep(0.5 * (t + 1))
        raise err

    def header(self, f):
        if f not in self.hdr:
            # one redirect resolved once: later ranges go straight to the storage host
            q = urllib.request.Request(URL + f, headers={"Range": "bytes=0-7"})
            with urllib.request.urlopen(q, timeout=30) as r:
                final, n = r.geturl(), int.from_bytes(r.read(), "little")
            self.hdr[f] = (final, 8 + n, json.loads(self._req(final, 8, 8 + n)))
        return self.hdr[f]

    def rows(self, name, idx):
        f = self.ck.map[name]
        url, base, h = self.header(f)
        m = h[name]; n = m["shape"][1]                    # one byte per element (fp8 / e8m0)
        o = base + m["data_offsets"][0]
        with ThreadPoolExecutor(32) as ex:
            got = list(ex.map(lambda i: self._req(url, o + i * n, o + (i + 1) * n), idx.tolist()))
        return torch.frombuffer(bytearray(b"".join(got)), dtype=torch.uint8).view(len(idx), n), m["dtype"]


def engram_tables(ck, M, args, tok_dir, seqs):
    """{layer: {seq: [L, 24 * 256] looked-up, dequantized rows}}"""
    p = os.path.join(TMP, "engram.pt")
    if os.path.exists(p):
        return torch.load(p)
    from engram import EngramLayout, NgramHashState
    from tokenizers import Tokenizer

    class Tok:                                            # the two things build_compressed_token_map needs of a HF tokenizer
        backend_tokenizer = Tokenizer.from_file(os.path.join(ROOT, "tokenizer.json"))

        def __len__(self):
            return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)
    lay = EngramLayout.from_args(args)
    st = NgramHashState(args, lay, Tok())
    rr, out = RangeRows(ck), {L: {} for L in lay.layer_ids}
    for k, ids in seqs.items():
        h = st(ids[None], 0)[0]                                                   # [L, 2, 24]
        for li, L in enumerate(lay.layer_ids):
            part = os.path.join(TMP, f"engram_{L}_{len(out[L])}.pt")
            if os.path.exists(part):
                out[L][k] = torch.load(part); continue
            u, inv = h[:, li].reshape(-1).unique(return_inverse=True)
            t = time.time()
            w, dt = rr.rows(f"layers.{L}.engram.embed.weight", u)
            s, ds = rr.rows(f"layers.{L}.engram.embed.scale", u)
            w = w.view(torch.float8_e4m3fn).float()
            s = R.pow2(s)
            v = (w.unflatten(-1, (s.shape[1], -1)) * s[..., None]).flatten(-2).bfloat16().float()
            v = v[inv].view(len(ids), -1)
            torch.save(v, part); out[L][k] = v
            print(f"engram layer {L} {k}: {len(u)} rows ({dt}, {ds}) in {time.time() - t:.0f} s", flush=True)
    torch.save(out, p)
    return out


def patch_small_engram(ck, layers):
    """The engram layers' small tensors also live in the 101 GB shards: fetched by range, served from memory by ck.raw."""
    p = os.path.join(TMP, "engram_small.pt")
    if not os.path.exists(p):
        rr, d = RangeRows(ck), {}
        ty = {"F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu, "BF16": torch.bfloat16, "F32": torch.float32}
        for L in layers:
            for n in ("q_weight", "k_weight", "wkv.weight", "wkv.scale"):
                k = f"layers.{L}.engram.{n}"
                url, base, h = rr.header(ck.map[k]); a, b = h[k]["data_offsets"]
                raw = b"".join(rr._req(url, base + o, base + min(o + (8 << 20), b)) for o in range(a, b, 8 << 20))
                d[k] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(ty[h[k]["dtype"]]).view(h[k]["shape"])
        torch.save(d, p)
    small, raw0 = torch.load(p), ck.raw
    ck.raw = lambda n: small[n] if n in small else raw0(n)


def engram_forward(ck, M, args, L, h, rows):
    """Engram.forward with the rows already looked up; h [1, L, 4, D]."""
    p = f"layers.{L}.engram."
    kv = rows @ ck.get(p + "wkv.weight").t()
    key, val = kv.split([args.hc_mult * args.dim, args.dim], -1)
    key = key.view(-1, args.hc_mult, args.dim)
    w = ck.raw(p + "q_weight").float() * ck.raw(p + "k_weight").float()
    x, eps = h[0], args.norm_eps
    r = torch.rsqrt(x.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (x * w * key).sum(-1) * r * args.dim ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return (x + gate[..., None] * val[:, None])[None]


def wait_for(ck, name):
    f = os.path.join(ROOT, ck.map[name]); said = False
    while not os.path.exists(f):
        if not said:
            print("waiting for", os.path.basename(f), flush=True); said = True
        time.sleep(10)
    verify(f)


CHECKED = set()


def verify(f):
    """The shard's sha256 against the hub's (TMP/sums.txt, lines "<sha256>  <file>"), once per file. The sequential read also
    fills the page cache, so the layer that follows does not fault its weights in one page at a time."""
    sums = os.path.join(TMP, "sums.txt")
    if f in CHECKED or not os.path.exists(sums):
        return
    want = {l.split()[1]: l.split()[0] for l in open(sums)}[os.path.basename(f)]
    h, t = hashlib.sha256(), time.time()
    with open(f, "rb", buffering=0) as fd:
        os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        while b := fd.read(16 << 20):
            h.update(b)
    if h.hexdigest() != want:
        raise SystemExit(f"{f}: sha256 differs from the hub's, download it again")
    CHECKED.add(f)
    print(f"{os.path.basename(f)}: sha256 ok, {time.time() - t:.0f} s", flush=True)


def drop_cache(f):
    with open(f, "rb") as fd:
        os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


SHARED = ("compress_kv", "index_k", "topk_idxs", "candidates")


def run_main(M, args, ck, seqs, eng):
    """Main model over all sequences as one batch, layer by layer, one layer in memory at a time (shorter texts are
    padded at the end: everything is causal). Returns per sequence: main argmax, nll of the text, main_hidden."""
    fin = os.path.join(TMP, "main.pt")
    if os.path.exists(fin):
        return torch.load(fin)
    keys = list(seqs); n = max(len(v) for v in seqs.values())
    pad = lambda v: torch.cat([v, v[-1:].expand(n - len(v), *v.shape[1:])])
    st_path, st = os.path.join(TMP, "state_b.pt"), None
    if os.path.exists(st_path):
        st = torch.load(st_path, weights_only=False)
        print("resuming at layer", st["next"], flush=True)
    else:
        h = ck.raw("embed.weight")[torch.stack([pad(seqs[k]) for k in keys])].float()[:, :, None].repeat(1, 1, args.hc_mult, 1)
        st = {"h": h, "pre": M.make_identity_pre_mix(h, args.hc_mult), "shared": {}, "mh": [], "next": 0}
    sh = M.shared_attn

    def warm(L):
        """Read (and check) the next layer's shard while this layer computes: page cache only, no process memory."""
        f = os.path.join(ROOT, ck.map[f"layers.{L}.attn.wq_a.weight"])
        if os.path.exists(f):
            verify(f)
    bg = ThreadPoolExecutor(1); nxt = None

    def load(L):
        if nxt is not None:
            nxt.result()                                          # raises if the shard is damaged
        wait_for(ck, f"layers.{L}.attn.wq_a.weight"); wait_for(ck, f"layers.{L}.ffn.experts.383.w3.weight")
        t = time.time(); b = R.load_block(M, args, Checkpoint(), L)
        return b, time.time() - t
    L0 = st["next"]
    for L in range(L0, args.n_layers):
        blk, tl = load(L)
        t = time.time()
        rec = []; blk.ffn.gate.register_forward_hook(lambda _m, _i, o: rec.append(o[1]))
        nxt = bg.submit(warm, L + 1) if L + 1 < args.n_layers else None
        for a in SHARED:
            setattr(sh, a, st["shared"].get(a))
        h = st["h"]
        if L in eng:
            h = torch.cat([engram_forward(ck, M, args, L, h[i: i + 1], pad(eng[L][k])) for i, k in enumerate(keys)])
        if L in args.dspark_target_layer_ids:
            st["mh"].append(h.mean(2))
        with torch.inference_mode():
            h, pre = blk(h, 0, st["pre"], None)
            if L == L0 and not st.get("checked"):                 # the batch gives what a sequence alone gives
                for a in SHARED:
                    v = st["shared"].get(a); setattr(sh, a, v[:1] if v is not None else None)
                h1, _ = blk(st["h"][:1] if L not in eng else engram_forward(ck, M, args, L, st["h"][:1], pad(eng[L][keys[0]])), 0, st["pre"][:1], None)
                e = ((h1 - h[:1]).norm() / h1.norm()).item(); st["checked"] = e
                print(f"batch vs single sequence at layer {L}: rel diff {e:.1e}", flush=True); assert e < 1e-3
        st["h"], st["pre"] = h.clone(), pre.clone()
        d = {a: getattr(sh, a) for a in SHARED}
        st["shared"] = {a: (v.clone() if a in SHARED[2:] else v[:, :n].clone()) for a, v in d.items() if v is not None}
        st["next"] = L + 1
        os.makedirs(os.path.join(TMP, "routes"), exist_ok=True)         # which experts every token used: [texts, n, 6]
        torch.save(rec[0].view(len(keys), n, -1).short(), os.path.join(TMP, "routes", f"{L}.pt"))
        torch.save(st, st_path + ".tmp"); os.replace(st_path + ".tmp", st_path)
        del blk
        drop_cache(os.path.join(ROOT, ck.map[f"layers.{L}.attn.wq_a.weight"]))
        print(f"layer {L}: load {tl:.0f} s, forward {time.time() - t:.0f} s", flush=True)
    wait_for(ck, "head.weight")
    norm, head, out = ck.raw("norm.weight").float(), ck.raw("head.weight").float(), {}
    for i, k in enumerate(keys):
        m = len(seqs[k])
        x = (st["pre"][i, :m, :, None] * st["h"][i, :m]).sum(1)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + args.norm_eps) * norm
        lg = x @ head.t()
        out[k] = dict(argmax=lg.argmax(-1), nll=F.cross_entropy(lg[:-1], seqs[k][1:], reduction="none"), mh=torch.cat([v[i, :m] for v in st["mh"]], -1))
    torch.save(out, fin)
    return out


def load_mtp(M, args, ck, i):
    """DSparkBlock i without the tensors it shares with the main model."""
    wait_for(ck, f"mtp.{i}.attn.wq_a.weight")
    sub = {n[len(f"mtp.{i}."):]: n for n in ck.map if n.startswith(f"mtp.{i}.")}

    class CK:                                                        # load_block reads names under "layers.L."
        def raw(self, n):
            return ck.raw(f"mtp.{i}." + n.split(".", 2)[2])
    orig = M.Block
    M.Block = lambda L, a, _e: M.DSparkBlock(L, a)
    try:
        blk = R.load_block(M, args, CK(), args.n_layers + i)
    finally:
        M.Block = orig
    return blk, sub


def dspark(M, args, ck, seqs, main):
    """Draft 5 tokens from every position p (>= 1): returns {seq: drafts [P, 5]}, row p = drafts for positions p+2.. given
    the token at p+1 (which greedy decoding has just produced)."""
    B, win, rd = args.dspark_block_size, args.window_size, args.rope_head_dim
    emb, head = ck.raw("embed.weight"), ck.raw("head.weight").float()
    blks = [load_mtp(M, args, ck, i)[0] for i in range(args.n_mtp_layers)]
    last = blks[-1]; out = {}; states = {}
    for k, ids in seqs.items():
        T = len(ids); P = T - 1                                       # start positions 1 .. T-2 (+1 is the input token)
        ps = torch.arange(1, P)
        with torch.inference_mode():
            main_x = blks[0].main_norm(blks[0].main_proj(main[k]["mh"][None]))            # [1, T, D]
            x = emb[torch.full((len(ps), B), args.dspark_noise_token_id)].float()
            x[:, 0] = emb[ids[ps + 1]].float()
            h = x[:, :, None].repeat(1, 1, args.hc_mult, 1)
            pre = M.make_identity_pre_mix(h, args.hc_mult)
            for blk in blks:
                at = blk.attn
                mkv = at.kv_norm(at.wkv(main_x)); M.apply_rotary_emb(mkv[..., -rd:], at.freqs_cis[:T])
                M.act_quant(mkv, 128, "ue8m0", torch.float8_e8m0fnu, True)
                mkv = mkv[0]

                def attn(x, _sp, *_a, at=at, mkv=mkv):                # DSparkAttention.forward's decode branch for all starts at once
                    q = at.wq_b(at.q_norm(at.wq_a(x))).unflatten(-1, (at.n_heads, at.head_dim))
                    fr = at.freqs_cis[(ps[:, None] + 1 + torch.arange(B)).flatten()]          # position start + 1 + j
                    q = q.flatten(0, 1)[None]; M.apply_rotary_emb(q[..., -rd:], fr)
                    kv = at.kv_norm(at.wkv(x)).flatten(0, 1)[None]; M.apply_rotary_emb(kv[..., -rd:], fr)
                    M.act_quant(kv, 128, "ue8m0", torch.float8_e8m0fnu, True)
                    q, kv = q[0].view(len(ps), B, at.n_heads, -1), kv[0].view(len(ps), B, -1)
                    o = torch.empty(len(ps), B, at.n_heads, at.head_dim)
                    for i, p in enumerate(ps.tolist()):
                        g = torch.cat([mkv[max(0, p - win + 1): p + 1], kv[i]])
                        sc = torch.einsum("bhd,kd->bhk", q[i], g) * at.softmax_scale
                        pr = torch.cat([sc, at.attn_sink[None, :, None].expand(B, -1, 1)], -1).softmax(-1)[..., :-1]
                        o[i] = torch.einsum("bhk,kd->bhd", pr, g)
                    o = o.flatten(0, 1)[None]; M.apply_rotary_emb(o[..., -rd:], fr, True)
                    o = o[0].view(len(ps), B, at.n_groups, -1); M.act_quant(o, 128, "ue8m0", torch.float8_e8m0fnu, True)
                    o = torch.einsum("bsgd,grd->bsgr", o, at.wo_a.weight.view(at.n_groups, at.o_lora_rank, -1))
                    return at.wo_b(o.flatten(2))
                at.forward = attn
                h, pre = M.Block.forward(blk, h, 1, pre, None)
            x = blk.hc_pre(h, pre)
            lg = last.norm(x).float() @ head.t()                       # [P, 5, V]
            me, mh = ck.raw("mtp.2.markov_head.embed.weight").float(), ck.raw("mtp.2.markov_head.head.weight").float()
            cur, dr, pq, conf = ids[ps + 1], [], [], []
            proj = ck.raw("mtp.2.confidence_head.proj.weight").float()
            for i in range(B):
                e = me[cur]
                conf.append(torch.sigmoid(torch.cat([x[:, i], e], -1) @ proj.t()).squeeze(-1))
                cur = (lg[:, i] + e @ mh.t()).argmax(-1); dr.append(cur)
        out[k] = dict(ps=ps, drafts=torch.stack(dr, 1), conf=torch.stack(conf, 1))
        states[k] = dict(x=last.norm(x).float().clone(), first=ids[ps + 1].clone())
    torch.save(states, os.path.join(TMP, "draft_states.pt"))                     # what the head reads, for S47
    return out


def estimate(seqs, main, dr):
    res = {}
    pool = {"at": torch.zeros(5), "hit": torch.zeros(5)}
    for k, ids in list(seqs.items()) + [("all", None)]:
        if k != "all":
            T, am, d = len(ids), main[k]["argmax"], dr[k]
            at, hit = torch.zeros(5), torch.zeros(5)
            for r, p in enumerate(d["ps"].tolist()):
                for i in range(5):
                    q = p + 1 + i                                      # main argmax at q predicts token q + 1, as draft i does
                    if q + 1 >= T:
                        break
                    at[i] += 1
                    ok = d["drafts"][r, i] == am[q]
                    hit[i] += bool(ok)
                    if not ok or d["drafts"][r, i] != ids[q + 1]:
                        break
            pool["at"] += at; pool["hit"] += hit
            extra = dict(ppl=float(main[k]["nll"].mean().exp()), argmax_is_text=float((am[:-1] == ids[1:]).float().mean()))
        else:
            at, hit, extra = pool["at"], pool["hit"], {}
        a = (hit / at.clamp_min(1))
        cum = a.cumprod(0)
        res[k] = dict(a=a.tolist(), samples=at.int().tolist(), tokens_per_step=[1 + float(cum[:n].sum()) for n in range(6)], **extra)
        print(f"{k:20s} a_i " + " ".join(f"{v:.3f}" for v in a) + "  n " + " ".join(f"{int(v)}" for v in at) +
              "  tokens/step with 0..5 drafts: " + " ".join(f"{v:.2f}" for v in res[k]["tokens_per_step"]) +
              "".join(f"  {n} {v:.3f}" for n, v in extra.items()), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--len", type=int, default=320); ap.add_argument("--engram-only", action="store_true"); ap.add_argument("--drafts-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    torch.set_default_dtype(torch.float32); torch.set_num_threads(int(os.environ.get("DS4_THREADS", "20")))
    M = R.import_reference()
    args = R.make_args(M, max_seq_len=2 * a.len); args.max_batch_size = 4
    full = json.load(open(os.path.join(ROOT, "inference", "config.json")))
    eargs = type("E", (), dict(vars(args), engram_layer_ids=full["engram_layer_ids"], engram_num_embeddings=full["engram_num_embeddings"]))
    ck = Checkpoint(); _, seqs = sequences(a.len)
    if a.drafts_only:                                  # the main pass is on disk
        d = dspark(M, args, ck, seqs, torch.load(os.path.join(TMP, "main.pt"))); old = torch.load(os.path.join(TMP, "drafts.pt"))
        print("same drafts as before:", all(torch.equal(d[k]["drafts"], old[k]["drafts"]) for k in d)); return
    eng = engram_tables(ck, M, eargs, ROOT, seqs)
    patch_small_engram(ck, full["engram_layer_ids"])
    if a.engram_only:
        return
    m = run_main(M, args, ck, seqs, eng)
    for k in seqs:
        print(f"{k}: ppl {float(m[k]['nll'].mean().exp()):.2f}, argmax = text {float((m[k]['argmax'][:-1] == seqs[k][1:]).float().mean()):.3f}", flush=True)
    d = dspark(M, args, ck, seqs, m)
    torch.save(d, os.path.join(TMP, "drafts.pt"))
    res = estimate(seqs, m, d)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "accept_dspark.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
