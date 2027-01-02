"""DSpark inside the whole-model engine: after a step of the main model, five draft tokens from one pass of the three draft layers (mtp.0 .. 2).

What the draft layers read of the main model is the stream that enters its layers 37, 38 and 39, averaged over the four streams (`tap`, inside those layers' traces), projected to
one vector per token. Each draft layer turns these vectors into KV rows of its own window cache. The step's tokens go along as extra rows of the draft's own attention
input, so they cost no further pass over the weights; rejected ones do not enter the cache. The five drafts see each other, and the 128 main tokens before them."""
from types import SimpleNamespace as NS
import torch
import ttnn
from hc_ops import L1, Norm
from head_ops import DraftHead
from layer import D, Layer, tile
from native_ops import XS, Fp8Dense, fp8_common_scale, pack_fp8, upload_pages


class Renamed:
    """a Checkpoint in which layer L is mtp.i"""

    def __init__(self, ck, L, i):
        self._ck, self._a, self._b = ck, f"layers.{L}.", f"mtp.{i}."

    def _q(self, n):
        return n.replace(self._a, self._b, 1) if isinstance(n, str) else [self._q(v) for v in n]

    def __getattr__(self, f):
        g = getattr(self._ck, f)
        return (lambda n, *a, **k: g(self._q(n), *a, **k)) if callable(g) else g


class Drafter:
    B = 5

    def __init__(self, m, M, n=None):
        """n: drafts to name, at most 5 (default: as many as a step of the model can check)"""
        self.n = n or max(1, m.T - 1); self.m, a, dev, ck, cfg, B, T = m, m.args, m.dev, m.ck, m.cfg, self.B, m.T; self.n0 = m.n; self.k = a.dspark_n_activated_experts; self.nk = B * self.k + 1
        fr = M.precompute_freqs_cis(a.rope_head_dim, a.max_seq_len, 0, a.rope_theta, a.rope_factor, a.beta_fast, a.beta_slow)
        u32 = lambda *s: ttnn.from_torch(torch.zeros(*s, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
        self.pos_t = u32(1, 8); self.H, self.PRE = tile(torch.zeros(32, D), dev), tile(torch.zeros(1, 3, 32, 32), dev)
        self.mh = {L: tile(torch.zeros(32, D), dev) for L in a.dspark_target_layer_ids}; avg = torch.zeros(32, 32); mv = torch.zeros(32, 32)
        for t in range(T): avg[t, 4 * t:4 * t + 4] = 0.25 * 2.0 ** -XS; mv[B + t, t] = 1                                       # the FP8 product wants x 2^-XS; then row t -> row B + t
        self.avg, self.mv = tile(avg, dev), tile(mv, dev); self.proj = Fp8Dense(dev, ck, "mtp.0.main_proj.weight", xs=XS)
        self.mnorm = Norm(dev, [ck.raw("mtp.0.main_norm.weight").float() * 2.0 ** -XS], T); self.lay, self.pick = [], []
        for i in range(3):
            L = self.n0 + i; c = Renamed(ck, L, i)
            l = Layer(cfg, c, L, NS(attn=NS(compress_ratio=0, freqs_cis=fr, window_size=a.window_size)), expert_fmt="fp4", dense_fmt="fp8", load_experts=False, tokens=B, top_k=self.k, main_rows=T)
            sh = f"mtp.{i}.ffn.shared_experts."; (w13, ca, _), (w2, cb, _) = fp8_common_scale(ck, [sh + "w1.weight", sh + "w3.weight"]), fp8_common_scale(ck, sh + "w2.weight")
            l.sh13, l.sh2, l.scales, l.W13, l.W2 = upload_pages(dev, pack_fp8(w13)), upload_pages(dev, pack_fp8(w2)), (ca, cb), m.pool.w["W13"], m.pool.w["W2"]; l.make_moe_ops()
            p = ttnn.from_torch(torch.zeros(1, 1, 1, 2 * self.nk, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
            l.gate_op.map, l.gate_op.idx, l.gate_op.live, l.pos_t = m.pool.map[L], p, self.pos_t, self.pos_t; l.ring = l.attn.new_ring(torch.zeros(a.window_size, 512), 0)
            for o, n, key in ((l.attn, "out", "out"), (l.attn, "table", ("table", False)), *((v, "gather", sum(v.nt)) for v in (*l.pre_norm.values(), l.qkv_norm))): m.share(o, n, key)
            self.lay.append(l); self.pick.append(p)
        self.zring = ttnn.clone(self.lay[0].ring); self.norm = Norm(dev, [ck.raw("mtp.2.norm.weight").float()], B, pre=True); m.share(self.norm, "gather", sum(self.norm.nt)); m.share(self.mnorm, "gather", sum(self.mnorm.nt))
        self.head = DraftHead(cfg, m.head, ck.raw("mtp.2.markov_head.embed.weight").clone(), ck.raw("mtp.2.markov_head.head.weight").clone(), B, self.n)
        p = torch.zeros(1, 3, 32, 32); p[0, 0, range(B), [4 * t for t in range(B)]] = 1; self.pre0 = tile(p, dev)
        w = ck.raw("mtp.2.confidence_head.proj.weight").float().flatten(); self.etab = ck.raw("mtp.2.markov_head.embed.weight").float() @ w[D:]     # the token's share of the confidence: a table
        self.cw = tile(torch.nn.functional.pad(w[:D, None], (0, 31)), dev, ttnn.float32); self.conf = []
        self.raw = ttnn.from_torch(torch.zeros(1, D).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)        # the last token's embedding
        h = torch.zeros(32, D); h[4:4 * B] = m.embed[a.dspark_noise_token_id].float(); self.noise = tile(h, dev, mem=ttnn.DRAM_MEMORY_CONFIG); s = torch.zeros(32, 32); s[:4, 0] = 1; self.first = tile(s, dev)

    def tap(self, L, h):
        ttnn.copy(ttnn.matmul(self.avg, h, memory_config=L1, compute_kernel_config=self.m.cfg.ck_hifi, dtype=ttnn.bfloat16, core_grid=ttnn.CoreGrid(y=1, x=10)), self.mh[L])

    def _input(self):
        x = ttnn.reshape(ttnn.to_layout(self.raw, ttnn.TILE_LAYOUT, memory_config=L1), ttnn.Shape([32, D]), ttnn.Shape([32, D])); ttnn.copy(self.pre0, self.PRE)
        ttnn.copy(ttnn.add(self.noise, ttnn.matmul(self.first, x, memory_config=L1, compute_kernel_config=self.m.cfg.ck_hifi, dtype=ttnn.bfloat16, core_grid=ttnn.CoreGrid(y=1, x=10)), memory_config=L1), self.H)
        x = self.mnorm(self.proj(ttnn.concat([self.mh[L] for L in sorted(self.mh)], dim=-1, memory_config=L1)))
        self.main = ttnn.matmul(self.mv, x, memory_config=L1, compute_kernel_config=self.m.cfg.ck_hifi, dtype=ttnn.bfloat16, core_grid=ttnn.CoreGrid(y=1, x=10))

    def _pass(self):
        """main tokens' vectors, the three layers, the head: one trace, since a missing expert here costs only a worse draft"""
        self._input(); h, pre = self.H, self.PRE
        for l in self.lay: l.more_rows = self.main; h, pre = l.forward(h, pre)
        mm = lambda a, b: ttnn.matmul(a, b, memory_config=L1, compute_kernel_config=self.m.cfg.ck_hifi, dtype=ttnn.float32); self.clog = mm(ttnn.slice(pre, (0, 0, 0, 0), (1, 1, 32, 32)), ttnn.reshape(mm(h, self.cw), (1, 1, 32, 32)))
        self.x = self.norm(h, pre); self.all = ttnn.concat(self.pick, dim=2); return self.head(self.x)

    def traces(self):
        return {"draft": self._pass}

    def reset(self):
        for l in self.lay: ttnn.copy(self.zring, l.ring)

    def experts(self):
        return self.m.pool.check(self.n0, ttnn.to_torch(self.all)[0, 0, :, self.nk:2 * self.nk - 1])

    def __call__(self, token, pos, kept, load=True):
        """After a main step at pos of which `kept` tokens stay, token being the next one: -> drafts for what follows it; self.conf: DSpark's own probability that each is right if those before it are. Missing experts are loaded and the pass repeated."""
        to = lambda t, dst, dt: ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT), dst)
        to(self.m.embed[token:token + 1], self.raw, ttnn.bfloat16); w = torch.zeros(1, 8, dtype=torch.int32); w[0, 0], w[0, 1] = pos, kept; to(w, self.pos_t, ttnn.uint32)
        first = torch.zeros(1, 16, dtype=torch.int32); first[0, 0] = token; pool = self.m.pool
        while True:
            to(first, self.head.toks, ttnn.uint32); self.m._run("draft", True); ex, gone = self.experts(); miss = [(L, e) for L, l in gone.items() for e in l]
            if not miss or not load: break
            pool.load(miss)
        for i, l in enumerate(ex): pool.touch(self.n0 + i, [e for e in l if e not in gone.get(self.n0 + i, ())] if gone else l)
        d = ttnn.to_torch(self.head.toks).flatten()[1:1 + self.n].tolist(); self.conf = (ttnn.to_torch(self.clog)[0, 0, :self.n, 0].float() + self.etab[[token] + d[:-1]]).sigmoid().tolist(); return d
