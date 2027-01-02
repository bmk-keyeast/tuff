"""The whole model on one card (S53): all 40 layers, both engram lookups, the compressed KV caches with their indexers, the final norm and the output head, T = 1 .. 4
tokens per step. Everything but the routed experts is resident (9 GB); the experts live in an ExpertPool, and a layer whose token wants one that is
not there is repeated after the host has loaded it. So a text whose experts fit runs from the card alone, and a longer one still runs, at the
speed of the host's disk.

One trace per layer. Layer L reads the stream from buffer L % 2 and leaves it in the other one, and the sources keep what they carry to the next token apart
(`commit`), so every layer and every step can be repeated. All layers share the position, the attention output buffer and, per group, the 512 picked rows."""
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
import numpy as np
import torch
import ttnn
from engram_ops import Engram
from draft import Drafter
from expert_pool import NONE, ExpertPool
from hc_ops import L1, Norm
from head_ops import Head
from layer import Cfg, D, Layer, tile
from native_ops import XS, fp8_common_scale, pack_fp8, prepare, upload_pages
from source_ops import SourceT

DR = ttnn.DRAM_MEMORY_CONFIG


class Model:
    def __init__(self, dev, ck, M, args, slots, engram=(1, 14), max_rows=2048, layers=None, head=True, log=print, tokens=1, drafts=False):
        """M, args: DeepSeek's module and ModelArgs (rope tables and the layer plan only); max_rows: compressed rows kept; layers: the first n only"""
        self.dev, self.ck, self.args = dev, ck, args; cfg = self.cfg = Cfg(dev); self.n = n = layers or args.n_layers; t0 = time.time()
        rm = lambda t, mem=L1: ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)
        self.H = [tile(torch.zeros(32, D), dev) for _ in range(2)]; self.PRE = [tile(torch.zeros(1, 3, 32, 32), dev) for _ in range(2)]
        self.pos_t = rm(torch.zeros(1, 8, dtype=torch.int32)); self.pool = ExpertPool(dev, ck, n + 3 * bool(drafts), slots); self.embed = ck.raw("embed.weight").clone(); T = self.T = tokens; self.nk = T * args.n_activated_experts + 1; self.kept = 1
        self.pick = [ttnn.from_torch(torch.zeros(1, 1, 1, 2 * self.nk, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1) for _ in range(n)]
        self.lay, self.src, self.eng, self.rows, far = [], {}, {}, {}, None; kept = {}
        def share(o, a, key):                                     # scratch buffers and equal tables exist once for all layers (small tensors in L1 cost a page on every core)
            if key in kept: ttnn.deallocate(getattr(o, a)); setattr(o, a, kept[key])
            else: kept[key] = getattr(o, a)
        self.share = share
        ahead = ThreadPoolExecutor(3); mats = lambda L: [[f"layers.{L}.attn.wq_a.weight", f"layers.{L}.attn.wkv.weight"], *(f"layers.{L}.attn.{k}.weight" for k in ("wq_b", "wo_a", "wo_b")),
                                                         [f"layers.{L}.ffn.shared_experts.{k}.weight" for k in ("w1", "w3")], f"layers.{L}.ffn.shared_experts.w2.weight"]
        for L in range(n):
            for i in range(L + 2 if L else 0, min(L + 3, n)): prepare(ahead, ck, *mats(i))                      # layers 0 .. 2 first, then one more each time
            ratio = args.compress_ratios[L]; osl, theta = (args.original_seq_len, args.compress_rope_theta) if ratio else (0, args.rope_theta)
            fr = M.precompute_freqs_cis(args.rope_head_dim, args.max_seq_len, osl, theta, args.rope_factor, args.beta_fast, args.beta_slow)
            l = Layer(cfg, ck, L, NS(attn=NS(compress_ratio=ratio, freqs_cis=fr, window_size=args.window_size)), expert_fmt="fp4", dense_fmt="fp8", load_experts=False, tokens=T)
            for o, a, k in ((l.attn, "out", "out"), (l.attn, "table", ("table", bool(ratio))), *((n, "gather", sum(n.nt)) for n in (*l.pre_norm.values(), l.qkv_norm))): share(o, a, k)
            sh = f"layers.{L}.ffn.shared_experts."; (a, ca, _), (b, cb, _) = fp8_common_scale(ck, [sh + "w1.weight", sh + "w3.weight"]), fp8_common_scale(ck, sh + "w2.weight")
            l.sh13, l.sh2, l.scales, l.W13, l.W2 = upload_pages(dev, pack_fp8(a)), upload_pages(dev, pack_fp8(b)), (ca, cb), self.pool.w["W13"], self.pool.w["W2"]; l.make_moe_ops()
            l.gate_op.map, l.gate_op.idx, l.gate_op.live, l.pos_t = self.pool.map[L], self.pick[L], self.pos_t, self.pos_t; l.ring = l.attn.new_ring(torch.zeros(args.window_size, 512), 0)
            if L in args.kv_source_layers:
                C = ttnn.from_torch(torch.zeros(max_rows, 512), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR); K = tile(torch.zeros(max_rows, 128), dev, mem=DR)
            if L in args.index_source_layers:
                s = self.src[L] = SourceT(cfg, ck, L, fr, ratio, L in args.kv_source_layers, C, K, tokens=T); far = dict(cache=C, idx=rm(torch.zeros(T, 512, dtype=torch.int32)))
                def pick(x, qr, pos, s=s, buf=far["idx"]): ttnn.copy(s(x, qr, pos), buf); return buf
                l.source = pick
            if ratio: l.far = dict(far)
            if L in engram: self.eng[L], self.rows[L] = Engram(cfg, ck, L, tokens=T), tile(torch.zeros(32, 6144), dev)
            self.lay.append(l)
            if L % 8 == 7: log(f"  {L + 1} layers on the card, {time.time() - t0:.0f} s")
        self.norm = Norm(dev, [ck.raw("norm.weight").float()], T, pre=True); share(self.norm, "gather", sum(self.norm.nt)); self.head = Head(cfg, ck.raw("head.weight"), tokens=T) if head else None
        raw = lambda w: ttnn.from_torch(torch.zeros(32, w).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR)
        self.raw = {"h": raw(D), **{L: raw(6144) for L in self.rows}}; self._h, self._r = torch.zeros(32, D).bfloat16(), torch.zeros(32, 6144).bfloat16()
        p = torch.zeros(1, 3, 32, 32); p[0, 0, range(T), [4 * t for t in range(T)]] = 1; self.pre0 = tile(p, dev)
        self.zero = tile(torch.zeros(32, 1024), dev, ttnn.float32); self.zring = ttnn.clone(self.lay[0].ring); self.tid = {}; self.draft = None

        if drafts: self.draft = Drafter(self, M)
        log(f"  everything loaded in {time.time() - t0:.0f} s")

    # what one trace holds
    def _layer(self, L):
        h, pre = self.H[L % 2], self.PRE[L % 2]
        if L in self.eng: h = self.eng[L](h, self.rows[L])
        if self.draft and L in self.args.dspark_target_layer_ids: self.draft.tap(L, h)
        h, pre = self.lay[L].forward(h, pre); ttnn.copy(h, self.H[1 - L % 2]); ttnn.copy(pre, self.PRE[1 - L % 2])

    def _commit(self):
        """The step before is over: what its source layers computed becomes the past. Once per step, not when a step is repeated."""
        for s in self.src.values():
            if s.owns and s.ratio > 1: ttnn.copy(s.next, s.state)

    def _input(self):
        for k, dst in (("h", self.H[0]), *self.rows.items()): ttnn.copy(ttnn.to_layout(self.raw[k], ttnn.TILE_LAYOUT, memory_config=L1), dst)
        ttnn.copy(self.pre0, self.PRE[0])

    def _head(self):
        self.all = ttnn.concat(self.pick, dim=2)                        # [1, 1, n, 2 nk]: what every layer picked, in one read
        self.x = self.norm(self.H[self.n % 2], self.PRE[self.n % 2])
        return self.head(self.x) if self.head else None

    def reset(self):
        self.kept = 1
        if self.draft: self.draft.reset()
        for l in self.lay: ttnn.copy(self.zring, l.ring)
        for s in self.src.values():
            if s.owns: ttnn.copy(self.zero, s.state); ttnn.copy(self.zero, s.next)

    def compile(self, log=print):
        """Every op once (kernels are built and cached), then the traces."""
        t0 = time.time(); self._commit(); self._input(); self.pool._copy("W13", 0); self.pool._copy("W2", 0)
        for L in range(self.n):
            self._layer(L)
            if L % 8 == 7: log(f"  {L + 1} layers compiled, {time.time() - t0:.0f} s")
        self._head()
        if self.draft: [f() for f in self.draft.traces().values()]
        self.reset(); fs = {"commit": self._commit, "input": self._input, **{L: (lambda L=L: self._layer(L)) for L in range(self.n)}, "head": self._head, **(self.draft.traces() if self.draft else {})}
        for k, f in fs.items():
            t = ttnn.begin_trace_capture(self.dev, cq_id=0); r = f(); ttnn.end_trace_capture(self.dev, t, cq_id=0); self.tid[k] = t
            if k == "head": self.out = r
        self.reset(); ttnn.synchronize_device(self.dev); log(f"  traces captured, {time.time() - t0:.0f} s")

    def _run(self, k, wait=False):
        ttnn.execute_trace(self.dev, self.tid[k], cq_id=0, blocking=wait)

    def picked(self, L):
        return [int(e) for e in ttnn.to_torch(self.pick[L]).flatten()[self.nk:2 * self.nk - 1] if e != NONE]

    def put(self, tokens, pos, rows, kept=None):
        """A step's input: up to T tokens from position pos on (missing ones are repeated, want no experts, and nothing later sees them). rows {engram layer: [n, 6144] table rows of these
        tokens}. kept: how many tokens of the step before stay (default: all it was given). Row-major: the `input` trace turns it into tiles on the card."""
        to = lambda t, dst, dt=ttnn.bfloat16: ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT), dst)
        n = len(tokens); at = [min(t, n - 1) for t in range(self.T)]; self._h[:4 * self.T] = self.embed[[tokens[i] for i in at]].repeat_interleave(4, 0); to(self._h, self.raw["h"])
        w = torch.zeros(1, 8, dtype=torch.int32); w[0, 0], w[0, 1], w[0, 2] = pos, self.kept if kept is None else kept, n; to(w, self.pos_t, ttnn.uint32); self.kept = n
        for L, r in rows.items():
            if L in self.rows: self._r[:self.T] = r[at] * 2.0 ** -XS; to(self._r, self.raw[L])

    def step(self, tokens, pos, rows, each=None, before=None, kept=None, again=False):
        """Layer by layer, loading what is missing. before(L), each(L): called before and after every layer. -> T next tokens (or None without a head)"""
        self.put(tokens, pos, rows, kept); again or self._run("commit"); self._run("input"); self.experts = []
        for L in range(self.n):
            if before: before(L)
            while True:
                self._run(L, True); e = self.picked(L); miss = self.pool.missing(L, e)
                if not miss: break
                self.pool.load([(L, k) for k in miss])
            self.pool.touch(L, e); self.experts.append(e)
            if each: each(L)
        return self.finish()

    def fast(self, tokens, pos, rows, kept=None, again=False):
        """All traces in a row; the experts are checked at the end. -> (T next tokens, layers that missed one: then these are wrong, and step() with the same arguments, kept included, and again=True repeats it)"""
        self.put(tokens, pos, rows, kept); again or self._run("commit"); self._run("input")
        for L in range(self.n): self._run(L)
        t = self.finish(); self.experts = [[e for e in l if e != NONE] for l in ttnn.to_torch(self.all)[0, 0, :, self.nk:2 * self.nk - 1].tolist()]
        return t, [L for L, e in enumerate(self.experts) if self.pool.missing(L, e)]

    def finish(self):
        """-> the next token after each of the step's T tokens"""
        self._run("head", True)
        if self.out is None: return None
        ids, lg, _ = self.out; T = self.T; ids = ttnn.to_torch(ids).view(T, -1).long(); lg = ttnn.to_torch(lg).float(); K = ids.shape[1]; lg = torch.stack([lg[t * K:(t + 1) * K, t] for t in range(T)])
        self.logits = ids, lg; return ids.gather(1, lg.argmax(1, keepdim=True))[:, 0].tolist()
