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


class Head:
    def __init__(self, cfg, w, tokens=1, K=256, per_core=24, write=False):
        """w: [V, 5120] bf16 (host)"""
        dev = cfg.dev; self.cfg, self.dev, self.T, self.K, self.P, self.V, self.write = cfg, dev, tokens, K, per_core, w.shape[0], write
        ps = [pack_bfp4(w[i:i + 8192]) for i in range(0, self.V, 8192)]
        self.w4 = upload_pages(dev, torch.cat([p for p, _ in ps])); self.err = max(float(e.max()) for _, e in ps) / D ** 0.5
        self.rows = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR)
        self.g = NativeGemv(dev, D, self.V, n8=1, scale=1.0, defines=(("W8_BFP4", "1"),), fidelity=ttnn.MathFidelity.LoFi); self.g.defines = [d for d in self.g.defines if d[0] != "SCALE_BF16"] + [("SCALE_BF16", str(127 << 7))]

    def rank(self, x):
        """x [32, 5120], row t = token t -> ids [1, T * K] uint32, cut [1, 32] fp32 (entry 4 t) (and the logits [32, V] if `write`)"""
        g, dev, T, K, P, U = self.g, self.dev, self.T, self.K, self.P, ttnn.uint32; al = lambda s, t, l: ttnn.allocate_tensor_on_device(ttnn.Shape(s), t, l, dev, L1)
        ids, cut = al([1, T * K], U, ttnn.ROW_MAJOR_LAYOUT), al([1, 32], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT); lg = al([32, self.V], ttnn.bfloat16, ttnn.TILE_LAYOUT) if self.write else cut
        half = ttnn.TileDescriptor(16, 32, False); KT, NT, nc, infl = g.KT, g.NT, len(g.work), g.inflight; up = lambda n: (n + 63) // 64 * 64
        h16 = lambda i, n: ttnn.CBDescriptor(total_size=1024 * n, core_ranges=g.cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=1024, tile=half)])
        cbs = [h16(0, KT), h16(16, 2), h16(6, 1)] + [_cb(i, U, 64, 1, g.cores) for i in (8, 9)] + [_cb(7, ttnn.bfloat4_b, 576, 16 * infl, g.cores),
               _cb(10, U, up(max(T * P * 8, 1024 + up(K * 4) + 64)), 1, g.cores), _cb(11, U, up(nc * P * 8), 1, g.cores)]
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); roots = sum(([v.x, v.y] for v in (dev.worker_core_from_logical_core(g.work[-1 - t][0]) for t in range(T))), []); w = self.w4.buffer_address()
        for c, u0, m, sender, rect, ndest, xb, i, n in g.work:
            rr[c.x][c.y] = [x.buffer_address(), w, w, u0, m, 0 if sender else 255, *rect, w, ndest, xb, i, n, 0, 0, 0, *g.vx]
            rw[c.x][c.y] = [ids.buffer_address(), cut.buffer_address(), lg.buffer_address(), i, *roots]
        cc = ttnn.ComputeConfigDescriptor(); cc.math_fidelity = g.fid; cc.fp32_dest_acc_en = True; cc.math_approx_mode = True
        kern = lambda f, ct, rt, c: ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=g.cores, compile_time_args=ct, runtime_args=rt, defines=g.defines, config=c, compiler_include_paths=[KDIR])
        ks = [kern("native_gemv_reader.cpp", [KT, NT, KT, 0, infl, 1, 1, 0, 1] + acc(x) + acc(self.w4) * 3, rr, ttnn.ReaderConfigDescriptor()),
              kern("head_writer.cpp", [T, P, K, nc, int(self.write)] + acc(ids) + acc(cut) + acc(lg), rw, ttnn.WriterConfigDescriptor()),
              kern("native_gemv_compute.cpp", [KT, NT, KT, 4, 0, 0], ttnn.RuntimeArgs(), cc)]
        ttnn.generic_op([x, self.w4, cut, ids] + ([lg] if self.write else []), ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=g.cores, initial_value=0) for i in (0, 1)]))
        return (ids, cut, lg) if self.write else (ids, cut)

    def __call__(self, x):
        """-> candidates [1, T * K], their exact fp32 logits [T * K, 32] (row t * K + k, column t), cut"""
        ids, cut = self.rank(x)[:2]
        r = ttnn.reshape(ttnn.embedding(ids, self.rows, layout=ttnn.TILE_LAYOUT, memory_config=L1), (self.T * self.K, D))
        return ids, ttnn.matmul(r, x, transpose_b=True, memory_config=L1, compute_kernel_config=self.cfg.ck_hifi, dtype=ttnn.float32), cut

    def margin(self, best, cut, norm):
        """sigmas of the copy's error that separate the best token left out from the exact winner (host floats; norm = |x| of the token)"""
        return (best - cut) / (norm * self.err)
