"""Hyper-connections as fused ops (kernels/hc_*.cpp, ttnn.generic_op): the coefficients of up to 8 tokens in one op, and the
small-matrix x wide-row products hc_pre / hc_post.

H holds stream i of token t in row 4 t + i. coef = three bf16 tiles [1, 3, 32, 32]: PRE, POST, COMB^T, laid out so that
    x = PRE @ H  (row t = token t)          H' = COMB^T @ H + POST @ X
"""
import os
import struct
import torch
import ttnn

KDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "kernels"))
L1 = ttnn.L1_MEMORY_CONFIG
bits = lambda f: struct.unpack("<I", struct.pack("<f", float(f)))[0]
acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _cfg(fid=ttnn.MathFidelity.HiFi4, to_dest=()):
    c = ttnn.ComputeConfigDescriptor()
    c.math_fidelity = fid; c.fp32_dest_acc_en = True; c.math_approx_mode = False
    if to_dest:                                         # these CBs unpack to DEST in full fp32, not through srcA (10 mantissa bits)
        m = [ttnn.UnpackToDestMode.Default] * 64
        for i in to_dest:
            m[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        c.unpack_to_dest_mode = m
    return c


def _round_tf32(w):
    """fp32 -> nearest value with 10 stored mantissa bits: what srcA keeps of a fp32 weight (it would truncate: biased)."""
    m, e = torch.frexp(w)
    return torch.ldexp(torch.round(m * 2048) / 2048, e)


def _kern(f, cores, ct, rt, cfg):
    return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=cores, compile_time_args=ct, runtime_args=rt,
                                 config=cfg, compiler_include_paths=[KDIR])


def _cb(i, fmt, page, n, cores):
    return ttnn.CBDescriptor(total_size=page * n, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])


class HcMix:
    """coef = f(H) for one sublayer: fn [24, 4 D] float32, base [24], scale [3]."""
    NW = 32
    BUSY = NW + 1                                       # cores used, from (0, 0) row by row

    def __init__(self, dev, fn, base, scale, tokens=1, hc=4):
        self.dev, self.T, self.D = dev, tokens, fn.shape[1] // hc
        self.nt = fn.shape[1] // 32 // self.NW                      # tiles per worker
        self.fn = ttnn.from_torch(_round_tf32(fn.t()).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.consts = [bits(1.0 / fn.shape[1])] + [bits(v) for v in scale] + [bits(v) for v in base]
        G = dev.compute_with_storage_grid_size()
        self.xy = [ttnn.CoreCoord(i % G.x, i // G.x) for i in range(self.NW + 1)]
        self.workers = ttnn.num_cores_to_corerangeset(self.NW, G, row_wise=True)
        self.all = ttnn.num_cores_to_corerangeset(self.NW + 1, G, row_wise=True)
        r = self.xy[-1]
        self.root = ttnn.CoreRangeSet({ttnn.CoreRange(r, r)})
        self.root_noc = dev.worker_core_from_logical_core(r)

    def __call__(self, H, extra=()):
        """extra: kernels for the cores this op leaves idle (native_ops.Prefetch)."""
        T, N, F32, BF16 = self.T, self.nt, ttnn.float32, ttnn.bfloat16
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 3, 32, 32]), BF16, ttnn.TILE_LAYOUT, self.dev, L1)
        cbs = [_cb(3, F32, 4096, T, self.all), _cb(0, BF16, 2048, N, self.workers), _cb(1, F32, 4096, N, self.workers),
               _cb(2, F32, 4096, 2, self.workers), _cb(5, F32, 4096, T, self.root),
               _cb(6, F32, 4096, 1, self.root), _cb(7, F32, 4096, 1, self.root), _cb(8, BF16, 2048, 3, self.root)]
        rr, rw, ro = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for w, c in enumerate(self.xy[:-1]):
            rr[c.x][c.y] = [H.buffer_address(), self.fn.buffer_address(), w]
            rw[c.x][c.y] = [w, self.root_noc.x, self.root_noc.y]
        r = self.xy[-1]
        ro[r.x][r.y] = [out.buffer_address(), *self.consts]
        ks = [_kern("hc_mix_worker_reader.cpp", self.workers, [T, self.D // 32, N] + acc(H) + acc(self.fn), rr, ttnn.ReaderConfigDescriptor()),
              _kern("hc_mix_worker_writer.cpp", self.workers, [T], rw, ttnn.WriterConfigDescriptor()),
              _kern("hc_mix_worker_compute.cpp", self.workers, [N], ttnn.RuntimeArgs(), _cfg()),
              _kern("hc_mix_root.cpp", self.root, [T, self.NW] + acc(out), ro, ttnn.WriterConfigDescriptor()),
              _kern("hc_mix_root_compute.cpp", self.root, [T], ttnn.RuntimeArgs(), _cfg(to_dest=(3, 6)))]
        return ttnn.generic_op([H, self.fn, out], ttnn.ProgramDescriptor(kernels=ks + list(extra), cbs=cbs, semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_ranges=self.all, initial_value=0)]))


class HcWide:
    """pre: x = PRE @ H; post: H' = COMB^T @ H + POST @ X. nc cores, each a few tiles of the width."""

    def __init__(self, dev, width, nc=40):
        self.dev, self.n, self.nc = dev, width, nc
        G = dev.compute_with_storage_grid_size()
        self.xy = [ttnn.CoreCoord(i % G.x, i // G.x) for i in range(nc)]
        self.cores = ttnn.num_cores_to_corerangeset(nc, G, row_wise=True)

    def _run(self, coef, pa, pb, U, V):
        per = self.n // 32 // self.nc; V, two = (U, 0) if V is None else (V, V.shape[1] if len(V.shape) == 4 else 1)
        y = ttnn.allocate_tensor_on_device(ttnn.Shape([32, self.n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, L1)
        cbs = [_cb(0, ttnn.bfloat16, 2048, 1 + (two > 0), self.cores), _cb(1, ttnn.bfloat16, 2048, 2 * (1 + two), self.cores),
               _cb(16, ttnn.bfloat16, 2048, 2, self.cores)]
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.xy):
            rr[c.x][c.y] = [coef.buffer_address(), U.buffer_address(), V.buffer_address(), i * per, per, self.n // 32]
            rw[c.x][c.y] = [y.buffer_address(), i * per, per]
            rc[c.x][c.y] = [per]
        ks = [_kern("hc_wide_reader.cpp", self.cores, [pa, pb, two] + acc(coef) + acc(U) + acc(V), rr, ttnn.ReaderConfigDescriptor()),
              _kern("hc_wide_writer.cpp", self.cores, acc(y), rw, ttnn.WriterConfigDescriptor()),
              _kern("hc_wide_compute.cpp", self.cores, [two], rc, _cfg())]
        return ttnn.generic_op([coef, U] + ([V] if two else []) + [y], ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=[]))

    def pre(self, H, coef):
        return self._run(coef, 0, 0, H, None)

    def post(self, X, H, coef):
        """X [32, n], or [1, nk, 32, n]: the sum over the nk expert slots is formed here"""
        return self._run(coef, 2, 1, H, X)


class Act:
    """Between the experts' two products: silu(min(w1 x, lim)) * clamp(w3 x) * weight, one op for what took six (S48). h [1, nk, 32, 2 I] and
    wk [1, nk, 32, 1] -> [1, nk, 32, I], rows 0..15 only (the GEMV behind it reads no others)."""

    def __init__(self, dev, limit):
        self.dev, self.lim = dev, bits(limit)
        self.G = dev.compute_with_storage_grid_size()

    def __call__(self, h, wk):
        nk, NT = wk.shape[1], h.shape[-1] // 64; tot, G = nk * NT, self.G; nc = min(tot, G.x * G.y)
        y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nk, 32, NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, L1)
        cores = ttnn.num_cores_to_corerangeset(nc, G, row_wise=True); half, sl = ttnn.TileDescriptor(16, 32, False), (-(-tot // nc) + NT - 2) // NT + 1          # sl: most slots one core touches
        cb = lambda i, n: ttnn.CBDescriptor(total_size=1024 * n, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=1024, tile=half)])
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); u = 0
        for i in range(nc):
            x, yy = i % G.x, i // G.x; n = tot // nc + (i < tot % nc)
            rr[x][yy], rw[x][yy], rc[x][yy] = [h.buffer_address(), wk.buffer_address(), u, n], [y.buffer_address(), u, n], [u, n]; u += n
        ks = [_kern("act_reader.cpp", cores, [NT] + acc(h) + acc(wk), rr, ttnn.ReaderConfigDescriptor()), _kern("act_writer.cpp", cores, acc(y), rw, ttnn.WriterConfigDescriptor()),
              _kern("act_compute.cpp", cores, [NT, self.lim], rc, _cfg())]
        return ttnn.generic_op([h, wk, y], ttnn.ProgramDescriptor(kernels=ks, cbs=[cb(0, 16), cb(1, sl), _cb(2, ttnn.uint32, 512, sl, cores), cb(16, 4)], semaphores=[]))
