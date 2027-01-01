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
                 load_experts=True):
        dev = cfg.dev
        self.cfg, self.L, self.dev = cfg, L, dev
        p = f"layers.{L}."
        g = lambda n: ck.get(p + n)
        self.ratio = ref_blk.attn.compress_ratio
        assert self.ratio == 0, "draft: window-only layers first"
        # --- hyper-connections
        self.hc = {}
        for s in ("attn", "ffn"):
            fn, base, scale = g(f"hc_{s}_fn"), g(f"hc_{s}_base"), g(f"hc_{s}_scale")
            self.hc[s] = dict(fn3=tile(fn.t().reshape(HCNB, HC * D // HCNB, 24).unsqueeze(0), dev, ttnn.float32, DR),
                              consts=tile(_consts(scale, base), dev, ttnn.float32, DR))
        self.attn_norm = _Norm(cfg, g("attn_norm.weight"), 10)
        self.ffn_norm = _Norm(cfg, g("ffn_norm.weight"), 10)
        # --- attention
        self.wq_a = tile(g("attn.wq_a.weight").t(), dev, dense_fmt, DR)
        self.q_norm = _Norm(cfg, g("attn.q_norm.weight"), 10)
        self.wq_b = tile(g("attn.wq_b.weight").t(), dev, dense_fmt, DR)
        self.wkv = tile(g("attn.wkv.weight").t(), dev, dense_fmt, DR)
        self.kv_norm = _Norm(cfg, g("attn.kv_norm.weight"), 8)
        woa = g("attn.wo_a.weight").view(OG, OR_, NH * HD // OG)     # [8, 1024, 4096]
        self.wo_a = tile(woa.transpose(1, 2).unsqueeze(0), dev, dense_fmt, DR)   # [1, 8, 4096, 1024]
        self.wo_b = tile(g("attn.wo_b.weight").t(), dev, dense_fmt, DR)
        self.sink = g("attn.attn_sink")                               # [64]
        C, S, J = rope_tables(ref_blk.attn.freqs_cis)
        Ci, Si, _ = rope_tables(ref_blk.attn.freqs_cis, inverse=True)
        self.rope_host = (C, S, Ci, Si)
        self.J = tile(J, dev)
        self.win = ref_blk.attn.window_size
        # --- MoE
        self.gate3 = tile(g("ffn.gate.weight").t().reshape(HCNB, D // HCNB, E).unsqueeze(0), dev, ttnn.bfloat16, DR)  # exact: stored bf16
        self.gate_bias = g("ffn.gate.bias")
        self.n_experts = n_experts or E
        self.expert_fmt = expert_fmt
        self._get = g
        if load_experts:
            self.upload_experts()
        sh13 = None
        self._after_experts(g, dense_fmt)
        self.pc = {n: cfg.gemv(k, m) for n, (k, m) in dict(
            wq_a=(D, QR), wq_b=(QR, NH * HD), wkv=(D, HD), wo_b=(OG * OR_, D), sh13=(D, 2 * I), sh2=(I, D)).items()}
        self.pc13 = cfg.sparse(D, 2 * I, 9, 16)
        self.pc2 = cfg.sparse(I, D, 8, 8)
        self.pc_woa = cfg.sparse(NH * HD // OG, OR_, 2, 16)

    def upload_experts(self):
        g, dev, expert_fmt = self._get, self.dev, self.expert_fmt
        self.W13 = _upload_experts(dev, lambda e: torch.cat([g(f"ffn.experts.{e}.w1.weight"),
                                                             g(f"ffn.experts.{e}.w3.weight")], 0).t(),
                                   self.n_experts, expert_fmt)
        self.W2 = _upload_experts(dev, lambda e: g(f"ffn.experts.{e}.w2.weight").t(), self.n_experts, expert_fmt)

    def _after_experts(self, g, dense_fmt):
        dev = self.dev
        sh13 = torch.cat([g("ffn.shared_experts.w1.weight"), g("ffn.shared_experts.w3.weight")], 0).t()
        self.sh13 = tile(sh13, dev, dense_fmt, DR)
        self.sh2 = tile(g("ffn.shared_experts.w2.weight").t(), dev, dense_fmt, DR)
        self.limit = 10.0
        self.route_scale = 1.5

    def load_state(self, state, pos):
        """Window KV cache from the reference layer's state (as it is before the decode step at `pos`)."""
        win = state["attn.window_kv_cache"][0]            # [128, 512], slot t % 128 holds position t
        self.kcache = tile(win, self.dev, ttnn.bfloat16, L1)
        self.pos = pos

    def step_tensors(self):
        """Device tensors a decode step reads that depend on the position (rope rows) or are constants. Built once
        per position on the host; a traced engine would index position tables on the card instead."""
        if getattr(self, "_st_pos", None) != self.pos:
            C, S, Ci, Si = self.rope_host
            p, dev = self.pos, self.dev
            st = dict(rope=(tile(C[p:p + 1].expand(NH, HD), dev), tile(S[p:p + 1].expand(NH, HD), dev),
                            tile(pad_rows(C[p:p + 1]), dev), tile(pad_rows(S[p:p + 1]), dev),
                            tile(Ci[p:p + 1].expand(NH, HD), dev), tile(Si[p:p + 1].expand(NH, HD), dev)))
            if not hasattr(self, "_const"):
                sinkm = torch.full((NH, 32), -1e30); sinkm[:, 0] = self.sink
                self._const = dict(sink=tile(sinkm, dev), zeros_v=tile(torch.zeros(32, HD), dev),
                                   gate_bias=ttnn.slice(tile(pad_rows(self.gate_bias[None]), dev, ttnn.float32), (0, 0), (1, E)),
                                   sp=ttnn.to_layout(tile(torch.zeros(1, 1, 1, self.n_experts), dev),
                                                     ttnn.ROW_MAJOR_LAYOUT),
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
        x = ttnn.reshape(ttnn.slice(H, (0, 0), (HC, D)), (1, HCNB, 1, HC * D // HCNB))
        x = ttnn.typecast(x, ttnn.float32)
        m = ttnn.sum(ttnn.matmul(x, self.hc[s]["fn3"], memory_config=L1, compute_kernel_config=self.cfg.ck_hifi),
                     dim=1, keepdim=True)
        ss = ttnn.sum(ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True), dim=1, keepdim=True)
        mixes = ttnn.reshape(ttnn.multiply(m, ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / (HC * D)), 1e-20))), (1, 24))
        pre, post, comb = ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn(mixes, self.hc[s]["consts"], HC, 20, 1e-6)
        return pre, post, comb

    def hc_pre(self, H, pre):
        """x = sum_i pre_i H_i as PRE[32x32] @ H."""
        P = ttnn.pad(ttnn.typecast(pre, ttnn.bfloat16), [(0, 31), (0, 32 - HC)], 0.0) if pre.shape[-1] != 32 else pre
        P = ttnn.slice(P, (0, 0), (32, 32))
        return self.mm(P, H, ck=self.cfg.ck_hifi)

    def hc_post(self, X, H, post, comb):
        """H' [4 rows] = COMB^T @ H + post ⊗ X."""
        cm = ttnn.reshape(ttnn.typecast(comb, ttnn.bfloat16), (HC, HC))         # cm[i, j] = comb[i, j]
        cmT = ttnn.transpose(cm, 0, 1)                                          # [j, i]
        cmT = ttnn.pad(cmT, [(0, 32 - HC), (0, 32 - HC)], 0.0)
        pc = ttnn.transpose(ttnn.typecast(post, ttnn.bfloat16), 0, 1)           # [4, 1]
        pc = ttnn.pad(pc, [(0, 32 - HC), (0, 31)], 0.0)
        a = self.mm(cmT, H, ck=self.cfg.ck_hifi)
        b = self.mm(pc, X, ck=self.cfg.ck_hifi)
        return ttnn.add(a, b, memory_config=L1)

    def rope(self, x, C, S):
        return ttnn.add(ttnn.multiply(x, C), ttnn.multiply(self.mm(x, self.J, ck=self.cfg.ck_hifi), S))

    def attention(self, x):
        st = self.step_tensors()
        p = self.pos
        Cq, Sq, Ck, Sk, Cqi, Sqi = st["rope"]
        qr = self.rms(self.mm(x, self.wq_a, self.pc["wq_a"]), self.q_norm)
        q = self.mm(qr, self.wq_b, self.pc["wq_b"])                   # [32(1), 32768]
        q = ttnn.reshape(ttnn.slice(q, (0, 0), (1, NH * HD)), (NH, HD))
        q = self.rope(q, Cq, Sq)
        kv = self.rms(self.mm(x, self.wkv, self.pc["wkv"]), self.kv_norm)
        kv = self.rope(kv, Ck, Sk)                                    # row 0 = this position's KV
        # window ring: write row 0 of kv into slot pos % win (eager here; a trace uses update_cache)
        slot = p % self.win
        kv1 = ttnn.slice(kv, (0, 0), (1, HD))
        self.kcache = ttnn.concat([ttnn.slice(self.kcache, (0, 0), (slot, HD)), kv1,
                                   ttnn.slice(self.kcache, (slot + 1, 0), (self.win, HD))], dim=0) if slot else \
            ttnn.concat([kv1, ttnn.slice(self.kcache, (1, 0), (self.win, HD))], dim=0)
        Kx = self.kcache                                               # [128, 512]; all slots valid once pos >= 127
        logits = ttnn.matmul(q, Kx, transpose_b=True, memory_config=L1, compute_kernel_config=self.cfg.ck_hifi)
        logits = ttnn.multiply(logits, HD ** -0.5)
        logits = ttnn.concat([logits, st["sink"]], dim=1)              # [64, 160]
        prob = ttnn.softmax(logits, dim=-1, memory_config=L1)
        V = ttnn.concat([Kx, st["zeros_v"]], dim=0)                    # sink column has no value
        o = self.mm(prob, V, ck=self.cfg.ck_hifi)                      # [64, 512]
        o = self.rope(o, Cqi, Sqi)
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

    def moe(self, x):
        xf = ttnn.typecast(ttnn.reshape(ttnn.slice(x, (0, 0), (1, D)), (1, HCNB, 1, D // HCNB)), ttnn.float32)
        logits = ttnn.sum(ttnn.matmul(xf, self.gate3, memory_config=L1, compute_kernel_config=self.cfg.ck_hifi),
                          dim=1, keepdim=True)
        logits = ttnn.reshape(logits, (1, E))
        scores = ttnn.sqrt(ttnn.softplus(logits, beta=1.0, threshold=20.0))
        biased = ttnn.add(scores, self.step_tensors()["gate_bias"])
        b1, s1 = biased, scores
        idx = self.exact_topk(b1, K)
        # routing weights from the unbiased scores
        w = ttnn.gather(s1, -1, idx)
        w = ttnn.multiply(w, ttnn.reciprocal(ttnn.sum(w, dim=-1, keepdim=True)))
        w = ttnn.typecast(ttnn.multiply(w, self.route_scale), ttnn.bfloat16)
        self._last_idx = idx
        idx16 = ttnn.reshape(ttnn.to_layout(ttnn.typecast(idx, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT), (1, 1, 1, K))
        sp = self.step_tensors()["sp"]
        x4 = ttnn.reshape(x, (1, 1, 32, D))
        h = ttnn.sparse_matmul(x4, self.W13, sparsity=sp, indices=idx16, program_config=self.pc13,
                               is_input_a_sparse=False, is_input_b_sparse=True, memory_config=L1,
                               compute_kernel_config=self.cfg.ck_lofi)
        h = ttnn.reshape(h, (1, K, 32, 2 * I))
        gt = ttnn.clamp(ttnn.slice(h, (0, 0, 0, 0), (1, K, 32, I)), max=self.limit)
        up = ttnn.clamp(ttnn.slice(h, (0, 0, 0, I), (1, K, 32, 2 * I)), min=-self.limit, max=self.limit)
        a = ttnn.multiply(ttnn.silu(gt), up)
        # weights: [1, K] -> [1, K, 1, 1] multiplies each expert's rows
        wk = ttnn.reshape(ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT), (1, K, 1, 1))
        a = ttnn.multiply(a, ttnn.to_layout(wk, ttnn.TILE_LAYOUT))
        y = ttnn.sparse_matmul(a, self.W2, sparsity=sp, indices=idx16, program_config=self.pc2,
                               is_input_a_sparse=True, is_input_b_sparse=True, memory_config=L1,
                               compute_kernel_config=self.cfg.ck_lofi)
        y = ttnn.reshape(y, (1, K, 32, D))
        y = ttnn.reshape(ttnn.sum(y, dim=1, keepdim=True), (32, D))
        # shared expert
        hs = self.mm(x, self.sh13, self.pc["sh13"])
        gs = ttnn.clamp(ttnn.slice(hs, (0, 0), (32, I)), max=self.limit)
        us = ttnn.clamp(ttnn.slice(hs, (0, I), (32, 2 * I)), min=-self.limit, max=self.limit)
        ys = self.mm(ttnn.multiply(ttnn.silu(gs), us), self.sh2, self.pc["sh2"])
        return ttnn.add(y, ys)

    def forward(self, H, pre_attn):
        """H: [32, 5120] (rows 0..3 streams); pre_attn: PRE coefficients for this layer's attention input."""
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
