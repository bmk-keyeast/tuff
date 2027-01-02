"""DeepSeek-V4.1-Flash-1214 decode layer on one p150a (batch 1), draft.

Layout of the residual stream on the card: H [32, 5120] bf16 tile, rows 0..3 = the 4 hyper-connection streams, the
rest zero. A single vector (sublayer input/output) is a [32, n] tile with row 0 real.

    mixes  = rms(flat H) @ hc_fn^T               (flat H = reshape [1, 20480])
    pre, post, comb = mhc_split_sinkhorn(mixes)   (ttnn's fused DeepSeek-V4 op)
    x      = PRE @ H                              (PRE: 32x32 tile, row 0 = pre)      = sum_i pre_i H_i
    H'     = COMB^T @ H + POST @ X                (POST: column 0 = post, X: row 0 = sublayer output)

Attention (window-only layers here; compressed layers reuse the same pieces with extra KV rows):
    qr = q_norm(x @ wq_a); q = heads(qr @ wq_b) [64, 512]; kv = kv_norm(x @ wkv) [1, 512]
    rope on the last 64 of each 512 (adjacent pairs, as the reference): y = x*C + (x @ J)*S
    window cache [128, 512] (ring, slot pos % 128); logits = q @ K^T * scale; sink as an extra column
    o = softmax(logits) @ V; inverse rope; wo_a per group of 8 heads; wo_b
MoE: sqrtsoftplus gate + bias -> top-6 on device -> sparse_matmul gather (W13, W2) -> weighted sum + shared expert.

This first version is eager (correctness). Shapes that change per step (position) come from device tensors so the
same code can be captured in a trace later.
"""
import math
import torch
import ttnn
from native_ops import upload_fp4, NativeGemv, Fp8Dense, fp8_common_scale, pack_fp8, upload_pages, GateRoute, WindowAttention, XS
from hc_ops import Act, HcMix, HcWide, Norm

L1 = ttnn.L1_MEMORY_CONFIG
DR = ttnn.DRAM_MEMORY_CONFIG
D, HC, NH, HD, RD, QR, OG, OR_, I, E, K = 5120, 4, 64, 512, 64, 1280, 8, 1024, 2304, 384, 6
HCNB = 40   # K-split factor of the HC mixes and gate GEMVs (S9b)


def tile(t, dev, dtype=ttnn.bfloat16, mem=L1):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)


def pad_rows(v, rows=32):
    out = torch.zeros(rows, v.shape[-1])
    out[: v.shape[0]] = v
    return out


class Cfg:
    def __init__(self, dev):
        self.dev = dev
        G = dev.compute_with_storage_grid_size()
        self.G = G
        self.ck_lofi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                              math_approx_mode=True, fp32_dest_acc_en=False,
                                                              packer_l1_acc=True)
        self.ck_hifi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                              math_approx_mode=False, fp32_dest_acc_en=True,
                                                              packer_l1_acc=False)

    def gemv(self, k, n, pcn=None, bw=None):
        """Best 1D-mcast config for x[1,k] @ W[k,n] from the S2b sweep's rule: ~24-54 cores, in0_block_w 4-16."""
        kt, nt = k // 32, n // 32
        if pcn is None:
            cands = [p for p in range(1, 17) if nt % p == 0 and nt // p <= self.G.x * self.G.y]
            pcn = min(cands, key=lambda p: abs(nt // p - 40))
        if bw is None:
            bw = max(b for b in (1, 2, 4, 8, 16) if kt % b == 0)
        nc = math.ceil(nt / pcn)
        gx = min(self.G.x, nc)
        gy = math.ceil(nc / gx)
        sw = max(d for d in range(1, 9) if pcn % d == 0)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=1,
            out_subblock_w=sw, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)

    def sparse(self, k, n, pcn, bw):
        kt, nt = k // 32, n // 32
        nc = nt // pcn
        gx = max(d for d in range(1, self.G.x + 1) if nc % d == 0)
        sw = max(d for d in range(1, 9) if pcn % d == 0)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, nc // gx), in0_block_w=bw, out_subblock_h=1,
            out_subblock_w=sw, per_core_M=1, per_core_N=pcn, fuse_batch=False, fused_activation=None, mcast_in0=True)


def rope_tables(freqs_cis, inverse=False):
    """C, S [maxlen, 512] and J [512, 512] so that rope(x) = x*C + (x@J)*S on the last 64 dims (pairs adjacent)."""
    n = freqs_cis.shape[0]
    cos, sin = freqs_cis.real.float(), freqs_cis.imag.float()          # [n, 32]
    if inverse:
        sin = -sin
    C = torch.ones(n, HD)
    S = torch.zeros(n, HD)
    C[:, HD - RD::2] = cos; C[:, HD - RD + 1::2] = cos
    S[:, HD - RD::2] = sin; S[:, HD - RD + 1::2] = sin
    J = torch.zeros(HD, HD)                       # (x@J)[2i] = -x[2i+1], (x@J)[2i+1] = x[2i]
    for i in range(HD - RD, HD, 2):
        J[i + 1, i] = -1.0
        J[i, i + 1] = 1.0
    return C, S, J


class Layer:
    """One decode layer's weights and state on the card."""

    def __init__(self, cfg, ck, L, ref_blk, expert_fmt=ttnn.bfloat8_b, dense_fmt=ttnn.bfloat8_b, n_experts=None,
                 load_experts=True, l1_weights=(), tokens=1, prefetch=None, top_k=None, main_rows=0):
        dev = cfg.dev
        self.cfg, self.L, self.dev, self.T = cfg, L, dev, tokens      # tokens per step (native path only)
        self.k = top_k or K                                           # routed experts per token
        self.more_rows, ta = None, tokens + main_rows                 # draft layers: rows `tokens` .. ta - 1 of the attention's input are main-model tokens, added as `more_rows`; they only give their KV
        self.pf, self.next = prefetch, self                           # a Prefetch shared by the card's layers; `next`: layer that runs after this one
        p = f"layers.{L}."
        g = lambda n: ck.get(p + n)
        self.ratio = ref_blk.attn.compress_ratio
        assert self.ratio == 0 or dense_fmt == "fp8", "compressed layers: native path only"
        # --- hyper-connections
        self.hc = {}
        self.native = dense_fmt == "fp8"      # native formats + the fused ops of S21-S24
        self.hcw = HcWide(dev, D)
        for s in ("attn", "ffn"):
            fn, base, scale = g(f"hc_{s}_fn"), g(f"hc_{s}_base"), g(f"hc_{s}_scale")
            if self.native:
                self.hc[s] = HcMix(dev, fn, base, scale, tokens=tokens)
                continue
            self.hc[s] = dict(fn3=tile(fn.t().reshape(HCNB, HC * D // HCNB, 24).unsqueeze(0), dev, ttnn.float32, DR),
                              consts=tile(_consts(scale, base), dev, ttnn.float32, DR))
        self.sh = sh = 2.0 ** -XS if self.native else 1.0                        # what feeds an FP8 GEMV carries this factor: see NativeGemv, xs
        if self.native:                       # the norms (S50): one op each, the first two with hc_pre inside, the last for q and kv together
            self.pre_norm = {n: Norm(dev, [g(f"{n}_norm.weight") * sh], tokens, pre=True) for n in ("attn", "ffn")}
            self.qkv_norm = Norm(dev, [g("attn.q_norm.weight") * sh, g("attn.kv_norm.weight")], ta, grid=(8, 7))
        else:
            self.attn_norm, self.ffn_norm = _Norm(cfg, g("attn_norm.weight"), 10), _Norm(cfg, g("ffn_norm.weight"), 10)
            self.q_norm, self.kv_norm = _Norm(cfg, g("attn.q_norm.weight"), 10), _Norm(cfg, g("attn.kv_norm.weight"), 8)
        # --- attention
        if self.native:                       # the checkpoint's own FP8, multiplied as it is (S22)
            a = f"layers.{L}.attn."
            self.wqkv = Fp8Dense(dev, ck, [a + "wq_a.weight", a + "wkv.weight"], xs=XS)       # same input: one op
            self.wq_b = Fp8Dense(dev, ck, a + "wq_b.weight", heads=HD // 32, tokens=ta, xs=XS)     # writes [tokens * NH, HD]
            self.attn = WindowAttention(dev, ref_blk.attn.freqs_cis, g("attn.attn_sink"), HD ** -0.5, tokens=ta, block=tokens if main_rows else 0, window=ref_blk.attn.window_size,
                                        far=4 if self.ratio else 0, ys=XS)           # + 512 rows of the compressed KV cache (S30)
            self.far = {}                     # compressed layers: cache=, idx= (device tensors owned by the source layers)
            self.source = None                # source_ops.Source of an index source layer
            self.wo_a = Fp8Dense(dev, ck, a + "wo_a.weight", groups=OG, xs=XS, ys=XS)
            self.wo_b = Fp8Dense(dev, ck, a + "wo_b.weight", xs=XS)
            if self.pf is not None:
                self.enable_prefetch()
        else:
            self.wq_a = tile(g("attn.wq_a.weight").t(), dev, dense_fmt, DR)
            self.wq_b = tile(g("attn.wq_b.weight").t(), dev, dense_fmt, DR)
            self.wkv = tile(g("attn.wkv.weight").t(), dev, dense_fmt, DR)
            woa = g("attn.wo_a.weight").view(OG, OR_, NH * HD // OG)     # [8, 1024, 4096]
            self.wo_a = tile(woa.transpose(1, 2).unsqueeze(0), dev, dense_fmt, DR)   # [1, 8, 4096, 1024]
            self.wo_b = tile(g("attn.wo_b.weight").t(), dev, dense_fmt, DR)
        self.sink = g("attn.attn_sink")                               # [64]
        if not self.native:
            C, S, J = rope_tables(ref_blk.attn.freqs_cis)
            self.J_host = J
            Ci, Si, _ = rope_tables(ref_blk.attn.freqs_cis, inverse=True)
            self.rope_host = (C, S, Ci, Si)
            self.J = tile(J, dev)
        self.win = ref_blk.attn.window_size
        # --- MoE
        self.gate_w = tile(g("ffn.gate.weight").t() / sh, dev, ttnn.bfloat16, DR)   # stored bf16 in the checkpoint: exact
        self.gate_bias = g("ffn.gate.bias")
        if self.native:
            self.gate_op = GateRoute(dev, self.gate_w, self.gate_bias, tokens, self.k, 1.5, xs=XS)
        self.n_experts = n_experts or E
        self.expert_fmt = expert_fmt
        self.shared_in_sparse = expert_fmt in (ttnn.bfloat8_b, "fp4")
        self._get, self._ck = g, ck
        if load_experts:
            self.upload_experts()
        self._after_experts(g, dense_fmt)
        # per-core N / in0_block_w from the S13 (dense) and S12 (sparse) sweeps
        self.pc = {n: cfg.gemv(k, m, pcn, bw) for n, (k, m, pcn, bw) in dict(
            wq_a=(D, QR, 2, 16), wq_b=(QR, NH * HD, 16, 2), wkv=(D, HD, 2, 16), wo_b=(OG * OR_, D, 5, 4),
            sh13=(D, 2 * I, 9, 8), sh2=(I, D, 4, 8), gate=(D, E, 2, 16)).items()}
        # weights kept resident in on-chip SRAM, width-sharded so each core reads its own slice (S15: wq_b 120 -> 29 us,
        # wo_b 110 -> 54 us). Only worth it when the card holds few layers: usable L1 is ~139 MiB per card.
        for name, pcn in (("wq_b", 16), ("wo_b", 2)):   # wo_b on 80 cores: 0.53 + 0.66 MiB per core with wq_b
            if name in l1_weights:
                w = getattr(self, name)
                k, m = w.shape[-2], w.shape[-1]
                cores = ttnn.num_cores_to_corerangeset(m // 32 // pcn, cfg.G, row_wise=True)
                mem = ttnn.create_sharded_memory_config((k, pcn * 32), cores, ttnn.ShardStrategy.WIDTH,
                                                        use_height_and_width_as_shard_shape=True)
                setattr(self, name, ttnn.to_memory_config(w, mem))
                ttnn.deallocate(w)
                self.pc[name] = cfg.gemv(k, m, pcn, 8)
        self.pc13 = cfg.sparse(D, 2 * I, 4, 4)
        self.pc2 = cfg.sparse(I, D, 8, 4)
        self.pc_woa = cfg.sparse(NH * HD // OG, OR_, 2, 16)

    def upload_experts(self):
        """Routed experts as one [1, n(+1), k, m] stack each for W13 and W2. With bfp8 experts the shared expert is
        stacked as expert n and run as a 7th routed expert of weight 1 (S13/S14: saves its two GEMVs and 6 ops)."""
        g, dev, expert_fmt, n = self._get, self.dev, self.expert_fmt, self.n_experts
        if expert_fmt == "fp4":          # the checkpoint's own 4 bits, decoded by the op that multiplies them (S20/S21)
            parts = lambda e, w: self._ck.fp4_parts(f"layers.{self.L}.ffn.experts.{e}.{w}.weight")
            self.W13 = upload_fp4(dev, lambda e: tuple(torch.cat(t) for t in zip(parts(e, "w1"), parts(e, "w3"))), n, cache=f"L{self.L}_W13")
            self.W2 = upload_fp4(dev, lambda e: parts(e, "w2"), n, cache=f"L{self.L}_W2")
            sh = f"layers.{self.L}.ffn.shared_experts."          # the FP8 shared expert is the op's 7th slot
            s13, c13, _ = fp8_common_scale(self._ck, [sh + "w1.weight", sh + "w3.weight"])
            s2, c2, _ = fp8_common_scale(self._ck, sh + "w2.weight")
            self.sh13, self.sh2 = upload_pages(dev, pack_fp8(s13)), upload_pages(dev, pack_fp8(s2))
            self.scales = c13, c2
            self.make_moe_ops()
            return
        name = lambda e, w: f"ffn.experts.{e}.{w}.weight" if e < n else f"ffn.shared_experts.{w}.weight"
        tot = n + self.shared_in_sparse
        self.W13 = _upload_experts(dev, lambda e: torch.cat([g(name(e, "w1")), g(name(e, "w3"))], 0).t(), tot, expert_fmt)
        self.W2 = _upload_experts(dev, lambda e: g(name(e, "w2")).t(), tot, expert_fmt)

    def make_moe_ops(self):
        dev, (c13, c2) = self.dev, self.scales
        self.act = Act(dev, 10.0)
        self.op13 = NativeGemv(dev, D, 2 * I, n4=self.k * self.T, n8=1, scale=c13, xs=XS, inflight=2)      # fewer pages in flight: shorter DRAM queues (S49)
        self.op2 = NativeGemv(dev, I, D, n4=self.k * self.T, n8=1, scale=c2, per_slot_x=True, zero_skipped=self.T > 1, xs=XS, inflight=2)

    def share_experts(self, other):
        """Use another Layer object's experts on the card (same layer, other number of tokens per step)."""
        for n in ("W13", "W2", "sh13", "sh2", "scales"):
            setattr(self, n, getattr(other, n))
        self.make_moe_ops()

    def _after_experts(self, g, dense_fmt):
        dev = self.dev
        if not self.shared_in_sparse:
            sh13 = torch.cat([g("ffn.shared_experts.w1.weight"), g("ffn.shared_experts.w3.weight")], 0).t()
            self.sh13 = tile(sh13, dev, dense_fmt, DR)
            self.sh2 = tile(g("ffn.shared_experts.w2.weight").t(), dev, dense_fmt, DR)
        self.limit = 10.0
        self.route_scale = 1.5

    def load_state(self, state, pos):
        """Window KV cache from the reference layer's state (as it is before the decode step at `pos`)."""
        win = state["attn.window_kv_cache"][0]            # [128, 512], slot t % 128 holds position t
        self.pos = pos
        if self.native:
            self.ring = self.attn.new_ring(win.float(), pos)
            self.pos_t = ttnn.from_torch(torch.full((1, 8), pos, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                         device=self.dev, memory_config=L1)
            self.prime()
            return
        # [1, 1, 160, 512]: 128 ring slots + 32 zero rows, so the sink column (128) has a zero value row and the
        # cache is both K and V of the attention without any concat (S14)
        self.kcache = tile(torch.cat([win.float(), torch.zeros(32, HD)]).view((self.win + 32) // 32, 1, 32, HD), self.dev,
                           ttnn.bfloat16, L1)
        self.pos = pos

    def step_tensors(self):
        """Device tensors a decode step reads that depend on the position (rope rows) or are constants. Built once
        per position on the host; a traced engine would index position tables on the card instead."""
        if getattr(self, "_st_pos", None) != self.pos:
            C, S, Ci, Si = self.rope_host
            p, dev = self.pos, self.dev
            sc = HD ** -0.5                           # softmax scale folded into q's rope rows (rope is linear)
            valid = min(p + 1, self.win)              # ring slots holding a position <= p
            mask = torch.zeros(NH, self.win + 32); mask[:, valid:self.win] = -1e30
            mask[:, self.win] = self.sink; mask[:, self.win + 1:] = -1e30
            Jh = self.J_host
            R = lambda c, s_: torch.diag(c) + Jh * s_.view(1, -1)        # diag(C) + J diag(S)
            st = dict(rope=(tile(R(C[p], S[p]) * sc, dev), tile(R(C[p], S[p]), dev), tile(R(Ci[p], Si[p]), dev)),
                      mask=tile(mask, dev),
                      pos=ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32, device=dev))
            if not hasattr(self, "_const"):
                core1 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
                self._const = dict(kv_shard=ttnn.create_sharded_memory_config((32, HD), core1, ttnn.ShardStrategy.HEIGHT,
                                                                               use_height_and_width_as_shard_shape=True),
                                   page_table=ttnn.from_torch(torch.arange(self.win // 32, dtype=torch.int32).view(1, -1),
                                                              dtype=ttnn.int32, device=dev),   # ring = 4 blocks of 32
                                   gate_bias=ttnn.slice(tile(pad_rows(self.gate_bias[None]), dev, ttnn.float32), (0, 0), (1, E)),
                                   sp=ttnn.from_torch(torch.zeros(1, 1, 1, self.n_experts + self.shared_in_sparse),
                                                      dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev),
                                   bias_tab=_bias_table(self.gate_bias, dev),
                                   ones2=tile(torch.cat([torch.ones(2, 32), torch.zeros(30, 32)]), dev, ttnn.float32),
                                   shared_idx=ttnn.from_torch(torch.full((1, 1, 1, 1), self.n_experts, dtype=torch.int32),
                                                              dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev),
                                   one_w=ttnn.from_torch(torch.ones(1, 1, 1, 1), dtype=ttnn.bfloat16,
                                                         layout=ttnn.ROW_MAJOR_LAYOUT, device=dev),
                                   sp8=ttnn.from_torch(torch.ones(1, 1, 1, OG), dtype=ttnn.bfloat16,
                                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=dev),
                                   idx8=ttnn.from_torch(torch.arange(OG).view(1, 1, 1, OG).int(), dtype=ttnn.uint16,
                                                        layout=ttnn.ROW_MAJOR_LAYOUT, device=dev))
            st.update(self._const)
            self._st, self._st_pos = st, p
        return self._st

    # ----------------------------------------------------------------------------------------------
    def rms(self, x, w, eps=1e-20):
        return w(x, eps)

    def mm(self, x, w, pc=None, ck=None):
        return ttnn.matmul(x, w, program_config=pc, memory_config=L1, compute_kernel_config=ck or self.cfg.ck_lofi)

    def hc_mix(self, H, s):
        """mixes -> (PRE tile, POST column tile, COMB^T tile) for sublayer s."""
        # rms(flat) @ fn^T with K split over HCNB cores: x [1, HCNB, 1, 512] @ fn3 [1, HCNB, 512, 24], then sum
        # (S16 M0b: bf16 x straight into the fp32 matmul, squares as fp32, one sum over both dims: 114 -> 98 us)
        x = ttnn.reshape(ttnn.slice(H, (0, 0), (HC, D)), (1, HCNB, 1, HC * D // HCNB))
        m = ttnn.sum(ttnn.matmul(x, self.hc[s]["fn3"], memory_config=L1, compute_kernel_config=self.cfg.ck_hifi,
                                 dtype=ttnn.float32), dim=1, keepdim=True)
        ss = ttnn.sum(ttnn.multiply(x, x, dtype=ttnn.float32), dim=[1, 3], keepdim=True, scalar=1.0 / (HC * D))
        mixes = ttnn.reshape(ttnn.multiply(m, ttnn.rsqrt(ttnn.add(ss, 1e-20))), (1, 24))
        pre, post, comb = ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn(mixes, self.hc[s]["consts"], HC, 20, 1e-6)
        return pre, post, comb

    def mm_hc(self, a, b):
        """[32, 32] @ [32, 5120] with a fixed 10-core config (S14)."""
        if not hasattr(self, "_pc_hc"):
            self._pc_hc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(10, 1), in0_block_w=1, out_subblock_h=1, out_subblock_w=4,
                per_core_M=1, per_core_N=16, fuse_batch=True, fused_activation=None, mcast_in0=True)
        return ttnn.matmul(a, b, program_config=self._pc_hc, memory_config=L1, compute_kernel_config=self.cfg.ck_hifi)

    def hc_pre(self, H, pre):
        """x = sum_i pre_i H_i as PRE[32x32] @ H."""
        P = ttnn.pad(ttnn.typecast(pre, ttnn.bfloat16), [(0, 31), (0, 32 - HC)], 0.0) if pre.shape[-1] != 32 else pre
        P = ttnn.slice(P, (0, 0), (32, 32))
        return self.mm_hc(P, H)

    def hc_post(self, X, H, post, comb):
        """H' [4 rows] = COMB^T @ H + post ⊗ X."""
        cm = ttnn.reshape(ttnn.typecast(comb, ttnn.bfloat16), (HC, HC))         # cm[i, j] = comb[i, j]
        cmT = ttnn.transpose(cm, 0, 1)                                          # [j, i]
        cmT = ttnn.pad(cmT, [(0, 32 - HC), (0, 32 - HC)], 0.0)
        pc = ttnn.transpose(ttnn.typecast(post, ttnn.bfloat16), 0, 1)           # [4, 1]
        pc = ttnn.pad(pc, [(0, 32 - HC), (0, 31)], 0.0)
        a = self.mm_hc(cmT, H)
        b = self.mm_hc(pc, X)
        return ttnn.add(a, b, memory_config=L1)

    def rope(self, x, R):
        """rope(x) = x @ R_p, R_p = diag(C_p) + J diag(S_p): one matmul instead of 4 ops (S17: 29 -> 16 us). R_p is built
        once per token (on the card: 21 us) and shared by every layer with the same rope table."""
        rows = x.shape[0]
        key = "_pc_rope%d" % rows
        if not hasattr(self, key):
            setattr(self, key, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(8, 1), in0_block_w=4, out_subblock_h=1, out_subblock_w=2,
                per_core_M=rows // 32, per_core_N=2, transpose_mcast=False, fused_activation=None))
        return ttnn.matmul(x, R, program_config=getattr(self, key), memory_config=L1, compute_kernel_config=self.cfg.ck_hifi)

    def set_pos(self, pos):
        """Native path: the only thing that changes between steps, so one trace serves all of them (S25)."""
        self.pos = pos
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 8), pos, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.pos_t)

    def enable_prefetch(self):
        """SRAM prefetch (S29): both HC ops start the next wq_b, the attention op starts wo_b, on the cores they leave idle. The
        hosts' own small tensors go to L1 (2 MB per HC op, 1 MB rope table): in DRAM their reads would queue behind the copy."""
        pf = self.pf
        for o, a in ((self.hc["attn"], "fn"), (self.hc["ffn"], "fn"), (self.attn, "table")):
            t = getattr(o, a); setattr(o, a, ttnn.to_memory_config(t, L1)); ttnn.deallocate(t)
        self.pf_mb = pf.plan(self.wq_b, HcMix.BUSY, 2 * pf.HCW), pf.plan(self.wo_b, self.attn.BUSY, pf.ATT)

    def carry(self, stage):
        """Extra kernels for an op of this layer: pages of the next dense matrix for the op's idle cores."""
        pf, n = self.pf, self.next
        if pf is None or (stage == "ffn" and n.pf is None):
            return ()
        return [dict(ffn=lambda: pf.kernel(n.wq_b, HcMix.BUSY, 0, pf.HCW), attn=lambda: pf.kernel(self.wq_b, HcMix.BUSY, pf.HCW, 2 * pf.HCW),
                     wo_b=lambda: pf.kernel(self.wo_b, self.attn.BUSY, 0, pf.ATT))[stage]()]

    def prime(self):
        """Before the first step: what the FFN half of the layer before would have prefetched for this one."""
        if self.pf is not None:
            H = tile(torch.zeros(32, D), self.dev)
            self.hc["ffn"](H, [self.pf.kernel(self.wq_b, HcMix.BUSY, 0, self.pf.HCW)])

    def attention_native(self, x):
        if self.more_rows is not None: x = ttnn.add(x, self.more_rows, memory_config=L1)
        qr, kv = self.qkv_norm(self.wqkv(x))
        q = self.wq_b(qr)
        if self.source is not None:           # an index source picks the rows for itself and the layers after it (they share `far`)
            self.far["idx"] = self.source(x, qr, self.pos_t)
        return self.wo_b(self.wo_a(self.attn(q, kv, self.ring, self.pos_t, self.carry("wo_b"), **self.far)))

    def attention(self, x):
        if self.native:
            return self.attention_native(x)
        st = self.step_tensors()
        p = self.pos
        Rq, Rk, Ri = st["rope"]
        kv = self.mm(x, self.wkv, self.pc["wkv"])
        qr = self.rms(self.mm(x, self.wq_a, self.pc["wq_a"]), self.q_norm)
        q = self.mm(qr, self.wq_b, self.pc["wq_b"])                   # [32(1), 32768]
        q = ttnn.reshape(ttnn.slice(q, (0, 0), (1, NH * HD)), (NH, HD))
        q = self.rope(q, Rq)
        kv = self.rms(kv, self.kv_norm)
        kv = self.rope(kv, Rk)                                       # row 0 = this position's KV
        # window ring: row 0 of kv -> slot pos % 128, position read from a device tensor (trace-safe, S14: 82 -> 12 us)
        kvs = ttnn.to_memory_config(ttnn.reshape(kv, (1, 1, 32, HD)), st["kv_shard"])
        ttnn.experimental.paged_update_cache(self.kcache, kvs, update_idxs_tensor=st["pos"],
                                             cache_position_modulo=self.win, page_table=st["page_table"], block_size=32)
        Kx = ttnn.reshape(self.kcache, (self.win + 32, HD))            # [160, 512], rows 128.. zero
        logits = ttnn.matmul(q, Kx, transpose_b=True, memory_config=L1, compute_kernel_config=self.cfg.ck_hifi)
        # mask: sink logit in column 128, -inf on 129.. and on ring slots not filled yet
        prob = ttnn.softmax(ttnn.add(logits, st["mask"]), dim=-1, memory_config=L1,
                            compute_kernel_config=self.cfg.ck_hifi, numeric_stable=True)
        V = Kx
        o = self.mm(prob, V, ck=self.cfg.ck_hifi)                      # [64, 512]
        o = self.rope(o, Ri)
        og = ttnn.reshape(o, (1, OG, 1, NH // OG * HD))                # [1, 8, 1, 4096]
        og = ttnn.pad(og, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0)
        y = ttnn.sparse_matmul(og, self.wo_a, sparsity=self._const["sp8"], indices=self._const["idx8"],
                               program_config=self.pc_woa, is_input_a_sparse=True, is_input_b_sparse=True,
                               memory_config=L1, compute_kernel_config=self.cfg.ck_lofi)
        y = ttnn.reshape(y, (1, OG, 32, OR_))
        y = ttnn.slice(y, (0, 0, 0, 0), (1, OG, 1, OR_))
        y = ttnn.reshape(y, (1, OG * OR_))
        y = ttnn.pad(y, [(0, 31), (0, 0)], 0.0)
        return self.mm(y, self.wo_b, self.pc["wo_b"])

    def exact_topk(self, v, k, cand=16):
        """Top-k of a fp32 row [1, n], exact: bf16 top-`cand` finds the candidates (bf16 rounding only reorders
        near-ties, which stay inside the top 16), then each candidate's rank among the others is counted in fp32
        (small integers, exact in bf16) and a second top-k on (cand - rank) picks the winners."""
        vc = ttnn.subtract(v, ttnn.max(v, dim=-1, keepdim=True))                   # near 0: bf16 is fine-grained there
        _, ci = ttnn.topk(ttnn.typecast(vc, ttnn.bfloat16), cand, dim=-1)          # [1, cand] uint16
        cv = ttnn.gather(v, -1, ci)                                                # fp32 candidate values [1, cand]
        col = ttnn.transpose(cv, -2, -1)                                           # [cand, 1]
        gt = ttnn.gt(cv, col)                                                      # [cand, cand]: v_j > v_i
        rank = ttnn.transpose(ttnn.sum(gt, dim=-1, keepdim=True), -2, -1)          # [1, cand]
        key = ttnn.typecast(ttnn.rsub(rank, float(cand)), ttnn.bfloat16)
        _, pos = ttnn.topk(key, k, dim=-1)
        return ttnn.gather(ci, -1, pos)

    def route(self, biased):
        """S10 R1c: exact fp32 top-6 (ttnn.topk on fp32), weights = value - bias[idx] with bias[idx] from a static
        hi/lo bf16 embedding table (no gather), normalised and scaled. 90 us vs 216 us for the old chain."""
        st = self.step_tensors()
        v, idx = ttnn.topk(biased, K, dim=-1)                                          # [1, K] fp32, uint32
        ir = ttnn.to_layout(ttnn.typecast(idx, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
        bi = ttnn.typecast(ttnn.embedding(ir, st["bias_tab"], layout=ttnn.TILE_LAYOUT), ttnn.float32)   # [1, K, 32]
        bi = ttnn.matmul(ttnn.reshape(bi, (K, 32)), st["ones2"], compute_kernel_config=self.cfg.ck_hifi)  # hi + lo
        bi = ttnn.transpose(ttnn.slice(bi, (0, 0), (K, 1)), -2, -1)                    # [1, K]
        w = ttnn.subtract(v, bi)
        w = ttnn.multiply(ttnn.divide(w, ttnn.sum(w, dim=-1, keepdim=True)), self.route_scale, dtype=ttnn.bfloat16)
        return idx, w

    def experts(self, x, idx16, wk, slots=False):
        """Routed + shared experts in the checkpoint's formats. wk [1, nk, 32, 1]: weight of each token row in each slot. slots: return [1, nk, 32, D],
        for HcWide.post to sum."""
        h = self.op13(x, self.W13, idx16, self.sh13)
        y = self.op2(self.act(h, wk), self.W2, idx16, self.sh2)
        return y if slots else ttnn.reshape(ttnn.sum(y, dim=1, keepdim=True), (32, D))

    def moe(self, x, slots=False):
        st = None if self.native else self.step_tensors()
        # gate: direct GEMV, fp32 accumulate + fp32 output (S18: 113 -> 31 us vs the K-split)
        if self.native:
            idx16, wk = self.gate_op(x)
            self._last_idx = idx16
            return self.experts(x, idx16, wk, slots)
        logits = ttnn.slice(ttnn.matmul(x, self.gate_w, program_config=self.pc["gate"], memory_config=L1,
                                        compute_kernel_config=self.cfg.ck_hifi, dtype=ttnn.float32), (0, 0), (1, E))
        scores = ttnn.sqrt(ttnn.softplus(logits, beta=1.0, threshold=20.0))
        idx, w = self.route(ttnn.add(scores, st["gate_bias"]))
        self._last_idx = idx
        idx16 = ttnn.reshape(ttnn.to_layout(ttnn.typecast(idx, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT), (1, 1, 1, K))
        wk = ttnn.reshape(ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT), (1, K, 1, 1))
        nk = K
        if self.shared_in_sparse:                                   # shared expert = expert n, weight 1
            idx16 = ttnn.concat([idx16, st["shared_idx"]], dim=-1)
            wk = ttnn.concat([wk, st["one_w"]], dim=1)
            nk = K + 1
        x4 = ttnn.reshape(x, (1, 1, 32, D))
        fp4 = self.expert_fmt == "fp4"
        h = self.op13(x, self.W13, idx16, self.sh13) if fp4 else ttnn.sparse_matmul(x4, self.W13, sparsity=st["sp"], indices=idx16, program_config=self.pc13,
                               is_input_a_sparse=False, is_input_b_sparse=True, memory_config=L1,
                               compute_kernel_config=self.cfg.ck_lofi)
        h = ttnn.reshape(h, (1, nk, 32, 2 * I))
        gt = ttnn.clamp(ttnn.slice(h, (0, 0, 0, 0), (1, nk, 32, I)), max=self.limit)
        up = ttnn.clamp(ttnn.slice(h, (0, 0, 0, I), (1, nk, 32, 2 * I)), min=-self.limit, max=self.limit)
        a = ttnn.multiply(gt, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])    # silu fused (S18)
        a = ttnn.multiply(a, ttnn.to_layout(wk, ttnn.TILE_LAYOUT))   # [1, nk, 1, 1] weights each expert's rows
        y = self.op2(a, self.W2, idx16, self.sh2) if fp4 else ttnn.sparse_matmul(a, self.W2, sparsity=st["sp"], indices=idx16, program_config=self.pc2,
                               is_input_a_sparse=True, is_input_b_sparse=True, memory_config=L1,
                               compute_kernel_config=self.cfg.ck_lofi)
        y = ttnn.reshape(y, (1, nk, 32, D))
        y = ttnn.reshape(ttnn.sum(y, dim=1, keepdim=True), (32, D))
        if self.shared_in_sparse:
            return y
        hs = self.mm(x, self.sh13, self.pc["sh13"])
        gs = ttnn.clamp(ttnn.slice(hs, (0, 0), (32, I)), max=self.limit)
        us = ttnn.clamp(ttnn.slice(hs, (0, I), (32, 2 * I)), min=-self.limit, max=self.limit)
        ys = self.mm(ttnn.multiply(ttnn.silu(gs), us), self.sh2, self.pc["sh2"])
        return ttnn.add(y, ys)

    def forward(self, H, pre_attn):
        """H: [32, 5120] (rows 0..3 streams); pre_attn: PRE coefficients for this layer's attention input."""
        if self.native:
            return self.forward_native(H, pre_attn)
        a_pre, a_post, a_comb = self.hc_mix(H, "attn")
        x = self.rms(self.hc_pre(H, pre_attn), self.attn_norm)
        X = self.attention(x)
        H = self.hc_post(X, H, a_post, a_comb)
        f_pre, f_post, f_comb = self.hc_mix(H, "ffn")
        x = self.rms(self.hc_pre(H, a_pre), self.ffn_norm)
        X = self.moe(x)
        H = self.hc_post(X, H, f_post, f_comb)
        self.pos += 1
        return H, f_pre

    def forward_native(self, H, pre):
        """The same with the fused ops. pre: tile 0 = PRE (bf16), i.e. the previous HcMix output or a [32, 32] tile."""
        if pre.dtype != ttnn.bfloat16:
            pre = ttnn.typecast(pre, ttnn.bfloat16)
        for s, sub in (("attn", self.attention), ("ffn", self.moe)):
            coef = self.hc[s](H, self.carry(s))
            x = self.pre_norm[s](H, pre); X = sub(x, slots=True) if s == "ffn" else sub(x)
            H, pre = self.hcw.post(X, H, coef), coef
        return H, pre


def _consts(scale, base):
    """mhc_split_sinkhorn constants (tt-metal models/demos/deepseek_v3_d_p/tt/mhc/tt_mhc.py build_consts)."""
    W, n = 32, HC
    a_pre, a_post, a_res = float(scale[0]), float(scale[1]), float(scale[2])
    sel_pre, sel_post, sel_comb = torch.zeros(W, W), torch.zeros(W, W), torch.zeros(W, W)
    for p in range(n):
        sel_pre[p, p] = a_pre
        sel_post[n + p, p] = a_post
    for p in range(n * n):
        sel_comb[2 * n + p, p] = a_res
    bp, bq, bc = torch.zeros(W, W), torch.zeros(W, W), torch.zeros(W, W)
    bp[:, :n] = base[0:n]; bq[:, :n] = base[n:2 * n]; bc[:, :n * n] = base[2 * n:]
    RB, CB = torch.zeros(W, W), torch.zeros(W, W)
    for p in range(n * n):
        pi, pj = divmod(p, n)
        for q in range(n * n):
            qi, qj = divmod(q, n)
            if qi == pi:
                RB[q, p] = 1.0
            if qj == pj:
                CB[q, p] = 1.0
    for p in range(n * n, W):
        RB[p, p] = 1.0; CB[p, p] = 1.0
    return torch.stack([sel_pre, sel_post, sel_comb, bp, bq, bc, RB, CB])


def _upload_experts(dev, get, n, fmt, chunk=32):
    """[1, n, k, m] expert stack on the card, converted and sent `chunk` experts at a time (host RAM stays small)."""
    parts = []
    for e0 in range(0, n, chunk):
        w = torch.stack([get(e) for e in range(e0, min(n, e0 + chunk))]).unsqueeze(0).bfloat16()
        parts.append(ttnn.from_torch(w, dtype=fmt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR))
        del w
    if len(parts) == 1:
        return parts[0]
    out = ttnn.concat(parts, dim=1, memory_config=DR)
    for p_ in parts:
        ttnn.deallocate(p_)
    return out


def _bias_table(bias, dev):
    """[E, 32] bf16 ROW_MAJOR embedding table: col 0 = bf16(bias), col 1 = bf16(bias - col 0); col0 + col1 = bias to
    ~16 mantissa bits (ttnn.embedding takes only bf16 tables)."""
    hi = bias.float().bfloat16().float(); lo = (bias.float() - hi).bfloat16().float()
    t = torch.zeros(bias.numel(), 32); t[:, 0] = hi; t[:, 1] = lo
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)


class _Norm:
    """RMSNorm over a [32 (row 0 real), n] vector, width-sharded over `nc` cores (S9b: 84 -> 10 us)."""

    def __init__(self, cfg, w, nc):
        n = w.numel()
        self.cores = ttnn.num_cores_to_corerangeset(nc, cfg.G, row_wise=True)
        self.mem = ttnn.create_sharded_memory_config((32, n // nc), self.cores, ttnn.ShardStrategy.WIDTH,
                                                     use_height_and_width_as_shard_shape=True)
        gx = min(nc, cfg.G.x)
        self.pc = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(gx, nc // gx),
                                                              subblock_w=1, block_h=1, block_w=n // nc // 32,
                                                              inplace=False)
        self.w = ttnn.from_torch(w.float().view(1, 1, n // 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                 device=cfg.dev, memory_config=DR)

    def __call__(self, x, eps):
        xs = ttnn.to_memory_config(x, self.mem)
        y = ttnn.rms_norm(xs, epsilon=eps, weight=self.w, program_config=self.pc, memory_config=self.mem)
        return ttnn.to_memory_config(y, L1)
