"""The output head as shortlist + exact rescoring (S38, S43, S45): a bfp4 copy of the head (a quarter of the bytes of the checkpoint's bf16) ranks the
vocabulary, and the bf16 rows of the K best candidates give the logits that count.
Is the winner sure to be among them? The copy's error is that of a random sum: over 1.6e8 real logits it follows |x| |W_i - Q_i| / sqrt(5120) with a
standard deviation of 1.000 and a largest value of 5.95. `margin` says how many such sigmas the best token outside the list would need; below 6
(no case in 1257 real states with K = 256) the caller should rank again with a larger K."""
import os
import torch
import ttnn
from hc_ops import L1, acc, KDIR, _cb
from native_ops import NativeGemv, upload_pages

DR, D = ttnn.DRAM_MEMORY_CONFIG, 5120


def pack_bfp4(w):
    """[out, in] floats -> (native bfp4 tiles, kept in [out, in] order, 8 to a 4608-byte page; each row's |w - copy|)."""
    O, N = w.shape; x = w.float().view(O, N // 16, 16)
    e = torch.frexp(x.abs().amax(-1, keepdim=True))[1]; q = torch.ldexp(x, 3 - e).round().clamp(-7, 7)
    err = (torch.ldexp(q, e - 3) - x).view(O, N).norm(dim=-1)
    c = (q.abs().to(torch.uint8) | ((q < 0).to(torch.uint8) << 3)).view(O, N)                                 # no -0: it unpacks to -inf
    nt, kt = O // 32, N // 32; f = c.view(nt, 2, 16, kt, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(nt * kt, 4, 16, 16)
    ex = torch.where(q.abs().amax(-1, keepdim=True) == 0, torch.zeros_like(e), e + 126).view(nt, 2, 16, kt, 2).permute(0, 3, 1, 4, 2).reshape(nt * kt, 64).to(torch.uint8)
    return torch.cat([ex, (f[..., 0::2] | (f[..., 1::2] << 4)).reshape(nt * kt, 512)], 1).reshape(nt * kt // 8, 4608).contiguous().view(torch.int32), err


def _pick(dev, g, x, w, fmt, tb, ids, cut, T, K, P, lg=None, base=None, shift=0):
    """The product x @ w^T (g: its NativeGemv) with the K best of each row picked on the way (kernels/head_writer.cpp)."""
    U = ttnn.uint32; half = ttnn.TileDescriptor(16, 32, False); KT, NT, nc, infl = g.KT, g.NT, len(g.work), g.inflight; up = lambda n: (n + 63) // 64 * 64; ref = next(t for t in (lg, base, cut) if t is not None)
    h16 = lambda i, n: ttnn.CBDescriptor(total_size=1024 * n, core_ranges=g.cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=1024, tile=half)])
    lb = (P * 8 + 15) // 16 * 16
    cbs = [h16(0, KT), h16(16, 2), h16(6, 1)] + [_cb(i, U, 64, 1, g.cores) for i in (8, 9)] + [_cb(7, fmt, tb, 16 * infl, g.cores),
           _cb(10, U, up(max(T * lb, 1024 + up(K * 4 + 12) + 64)), 1, g.cores), _cb(11, U, up(nc * lb), 1, g.cores)] + ([_cb(12, ttnn.bfloat16, 2048, -(-NT // nc), g.cores)] if base is not None else [])
    rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); roots = sum(([v.x, v.y] for v in (dev.worker_core_from_logical_core(g.work[-1 - t][0]) for t in range(T))), []); wa = w.buffer_address()
    for c, u0, m, sender, rect, ndest, xb, i, n in g.work:
        rr[c.x][c.y] = [x.buffer_address(), wa, wa, u0, m, 0 if sender else 255, *rect, wa, ndest, xb, i, n, 0, 0, 0, *g.vx]
        rw[c.x][c.y] = [ids.buffer_address(), cut.buffer_address(), ref.buffer_address(), i, *roots]
    cc = ttnn.ComputeConfigDescriptor(); cc.math_fidelity = g.fid; cc.fp32_dest_acc_en = True; cc.math_approx_mode = True
    kern = lambda f, ct, rt, c: ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=g.cores, compile_time_args=ct, runtime_args=rt, defines=g.defines, config=c, compiler_include_paths=[KDIR])
    ks = [kern("native_gemv_reader.cpp", [KT, NT, KT, 0, infl, 1, 1, 0, 1] + acc(x) + acc(w) * 3, rr, ttnn.ReaderConfigDescriptor()),
          kern("head_writer.cpp", [T, P, K, nc, int(lg is not None), int(base is not None), shift] + acc(ids) + acc(cut) + acc(ref), rw, ttnn.WriterConfigDescriptor()),
          kern("native_gemv_compute.cpp", [KT, NT, KT, 4, 0, 0], ttnn.RuntimeArgs(), cc)]
    ttnn.generic_op([x, w, cut] + ([base] if base is not None else []) + ([lg] if lg is not None else []) + [ids], ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=g.cores, initial_value=0) for i in (0, 1)]))


def _gemv(dev, k, n, tp, pb, fid, *defs):
    g = NativeGemv(dev, k, n, n8=1, scale=1.0, defines=(("W8_TP", str(tp)), ("W8_PB", str(pb)), *defs), fidelity=fid)
    g.defines = [d for d in g.defines if d[0] != "SCALE_BF16"] + [("SCALE_BF16", str(127 << 7))]                       # block floats carry their own exponent
    return g


class Head:
    def __init__(self, cfg, w, tokens=1, K=256, per_core=24, write=False):
        """w: [V, 5120] bf16 (host; cloned: from_torch hangs on a tensor that is mapped from a file)"""
        dev = cfg.dev; self.cfg, self.dev, self.T, self.K, self.P, self.V, self.write = cfg, dev, tokens, K, per_core, w.shape[0], write
        ps = [pack_bfp4(w[i:i + 8192]) for i in range(0, self.V, 8192)]
        self.w4 = upload_pages(dev, torch.cat([p for p, _ in ps])); self.err = max(float(e.max()) for _, e in ps) / D ** 0.5
        self.rows = ttnn.from_torch(w.clone(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR)
        self.g = _gemv(dev, D, self.V, 8, 4608, ttnn.MathFidelity.LoFi)

    def rank(self, x):
        """x [32, 5120], row t = token t -> ids [1, T * K] uint32, cut [1, 32] fp32 (entry 4 t) (and the logits [32, V] if `write`)"""
        al = lambda s, t, l: ttnn.allocate_tensor_on_device(ttnn.Shape(s), t, l, self.dev, L1); T, K = self.T, self.K
        ids, cut = al([1, T * K], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), al([1, 32], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT); lg = al([32, self.V], ttnn.bfloat16, ttnn.TILE_LAYOUT) if self.write else None
        _pick(self.dev, self.g, x, self.w4, ttnn.bfloat4_b, 576, ids, cut, T, K, self.P, lg)
        return (ids, cut, lg) if self.write else (ids, cut)

    def __call__(self, x):
        """-> candidates [1, T * K], their exact fp32 logits [T * K, 32] (row t * K + k, column t), cut"""
        ids, cut = self.rank(x)[:2]
        r = ttnn.reshape(ttnn.embedding(ids, self.rows, layout=ttnn.TILE_LAYOUT, memory_config=L1), (self.T * self.K, D))
        return ids, ttnn.matmul(r, x, transpose_b=True, memory_config=L1, compute_kernel_config=self.cfg.ck_hifi, dtype=ttnn.float32), cut

    def margin(self, best, cut, norm):
        """sigmas of the copy's error that separate the best token left out from the exact winner (host floats; norm = |x| of the token)"""
        return (best - cut) / (norm * self.err)


def pack_bfp8(w):
    """[out, in] floats -> native bfp8 tiles in [out, in] order, 4 to a 4352-byte page."""
    O, N = w.shape; x = w.float().view(O, N // 16, 16); e = torch.frexp(x.abs().amax(-1, keepdim=True))[1]; q = torch.ldexp(x, 7 - e).round().clamp(-127, 127)
    c = (q.abs().to(torch.uint8) | ((q < 0).to(torch.uint8) << 7)).view(O, N); nt, kt = O // 32, N // 32; z = q.abs().amax(-1, keepdim=True) == 0
    ex = torch.where(z, torch.zeros_like(e), e + 126).view(nt, 2, 16, kt, 2).permute(0, 3, 1, 4, 2).reshape(nt * kt, 64).to(torch.uint8)
    f = c.view(nt, 2, 16, kt, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(nt * kt, 1024)
    return torch.cat([ex, f], 1).reshape(nt * kt // 4, 4352).contiguous().view(torch.int32)


class DraftHead:
    """DSpark's draft tokens (S51): d_i = argmax(head h_i + markov(d_{i-1})), i = 0 .. B-1. The head's bfp4 copy gives all B rows of base logits once; the
    markov matrix (bfp8) then runs B times over the whole list of tokens: row i reads token i of `toks`, its winner becomes token i + 1, so after B
    rounds every row has seen its right predecessor. No slicing or concatenating in between."""

    def __init__(self, cfg, head, embed, markov, B=5, n=None):
        """head: a Head; embed, markov [V, 256]; n: how many of the B drafts are wanted"""
        dev = cfg.dev; self.n = n or B; self.dev, self.h, self.B, self.V = dev, head, B, head.V; R = markov.shape[1]
        self.w = upload_pages(dev, pack_bfp8(markov)); self.e = ttnn.from_torch(embed, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR)
        self.g = _gemv(dev, R, self.V, 4, 4352, ttnn.MathFidelity.HiFi2, ("ADD_BASE", "1"))
        self.toks = ttnn.from_torch(torch.zeros(1, 16).int(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)        # token 0: the last accepted one
        self.cut = ttnn.from_torch(torch.zeros(1, 32), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)

    def __call__(self, x):
        """x [32, 5120]: rows 0 .. B-1 the draft layers' normed output. Writes toks[1 .. B]."""
        h = self.h; T, K, P, w = h.T, h.K, h.P, h.write; h.T, h.K, h.P, h.write = self.B, 1, 1, True; base = h.rank(x)[2]; h.T, h.K, h.P, h.write = T, K, P, w
        for _ in range(self.n):
            e = ttnn.reshape(ttnn.embedding(self.toks, self.e, layout=ttnn.TILE_LAYOUT, memory_config=L1), ttnn.Shape([16, self.e.shape[-1]]), ttnn.Shape([32, self.e.shape[-1]]))
            _pick(self.dev, self.g, e, self.w, ttnn.bfloat8_b, 1088, self.toks, self.cut, self.B, 1, 1, base=base, shift=1)
        return self.toks
