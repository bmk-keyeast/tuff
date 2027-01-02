"""Weights kept in the checkpoint's own formats on the card (FP4 experts, FP8 dense), and the fused op that reads, decodes
and multiplies them (kernels/native_gemv_*.cpp, through ttnn.generic_op).

FP8: e4m3 tiles, 1024 B, read by the unpacker directly. FP4: packed page (4608 B, 8 tiles): 8 x 512 B of codes + 8 x 64 B of the final bfp8 exponents = 576 B per 32x32 tile, against
1088 B for bfp8. Nothing is rounded: FP4's values and scales are exact in bfp8 when the 16-element exponent groups lie along
the checkpoint's `in` axis.
"""
import math
import os
import torch
import ttnn

KDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "kernels"))
_EXP_OF_CODE = torch.tensor([0, 126, 127, 127, 128, 128, 129, 129], dtype=torch.uint8)     # biased exponent of |value|


def rot_of(kt):
    """Pages of a column start on bank (column * KB) % 8; when KB shares a factor with 8 the columns are rotated by
    (column >> 1) % rot pages so that the cores do not all start on the same banks."""
    return {20: 4}.get(kt // 8, 1)


def pack_fp4(codes, sexp, unit0=0):
    """codes [out, in] uint8 (s | 3 bits), sexp [out, in/32] unbiased exponents -> [out/32 * in/256, 1152] int32 pages,
    column (out tile) major, 8 consecutive `in` tiles per page."""
    O, N = codes.shape
    nt, kt = O // 32, N // 32
    codes = torch.where(codes == 8, 0, codes)                                       # -0 -> +0
    f = codes.view(nt, 2, 16, kt, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(nt * kt, 4, 16, 16)      # faces
    by = (f[..., 0::2] | (f[..., 1::2] << 4)).reshape(nt * kt // 8, 8 * 512)
    m = (f & 7).amax(-1)                                                            # code order = magnitude order
    e = _EXP_OF_CODE[m.long()].to(torch.int16)                                      # [nt*kt, 4, 16]
    s = sexp.view(nt, 2, 16, kt).permute(0, 3, 1, 2).reshape(nt * kt, 2, 1, 16).expand(-1, -1, 2, -1).reshape(nt * kt, 4, 16)
    e = torch.where(m == 0, 0, e + s)
    assert int(e.min()) >= 0 and int(e.max()) < 255
    pages = torch.cat([by, e.to(torch.uint8).reshape(nt * kt // 8, 512)], 1).contiguous().view(torch.int32)
    kb, rot = kt // 8, rot_of(kt)
    if rot > 1:
        pages = pages.view(nt, kb, -1)
        pages = torch.stack([pages[c].roll(((unit0 + c) >> 1) % rot, 0) for c in range(nt)]).flatten(0, 1)
    return pages


def upload_fp4(dev, get_parts, n, chunk=16):
    """get_parts(e) -> (codes, sexp) of expert e. One interleaved DRAM tensor, page = packed page."""
    parts = []
    for e0 in range(0, n, chunk):
        for e in range(e0, min(n, e0 + chunk)):
            c, s = get_parts(e)
            parts.append(pack_fp4(c, s, unit0=e * (c.shape[0] // 32)))
    w = torch.cat(parts)
    return ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class NativeGemv:
    """y[slot] = x(or x[slot]) @ W[slot]^T over nk slots of a [n, k] matrix each: the first n4 slots are FP4 matrices picked by
    `idx` out of w4, the others are the FP8 matrices of w8 in order (scale: their common power-of-two scale).
    x [.., 32, k] bf16 in L1, rows 0..15 used; y [1, nk, 32, n] bf16 in L1, or [1, 1, 32, nk * n] with diag = nk (grouped
    matrix: group g's input is row g of x, every group's output goes to row 0)."""

    def __init__(self, dev, k, n, n4=0, n8=0, per_slot_x=False, scale=None, diag=0, fp32=True, fidelity=ttnn.MathFidelity.LoFi,
                 defines=(), inflight=4, senders=1, cost8=1.0):
        defines = [(d, "1") for d in defines]
        if n8:
            e = 127 - 112 + round(math.log2(scale))                 # bf16 bits of scale * 2^-112 (native_gemv_compute.cpp)
            assert 0 < e < 255 and 2.0 ** round(math.log2(scale)) == scale
            defines.append(("SCALE_BF16", str(e << 7)))
        self.defines, self.ns, self.inflight, self.diag, self.n4 = defines, senders, inflight, diag, n4
        nk = n4 + n8
        self.dev, self.KT, self.NT, self.nk, self.psx, self.fp32, self.fid = dev, k // 32, n // 32, nk, per_slot_x, fp32, fidelity
        G = dev.compute_with_storage_grid_size()
        nc = G.x * G.y                                              # x is multicast to the full grid
        # contiguous runs of units of about equal cost (an FP8 unit counts cost8 FP4 units); core 0 also sends x: short run
        cost = [1.0] * (n4 * self.NT) + [cost8] * (n8 * self.NT)
        if n4 and n8 and cost8 != 1.0:
            total, edges, acc, u = sum(cost), [0], 0.0, 0
            for i in range(nc):
                while u < len(cost) and acc + cost[u] / 2 < total * (i + 1) / nc:
                    acc += cost[u]; u += 1
                edges.append(u)
            edges[-1] = len(cost)
            runs = [(edges[i], edges[i + 1] - edges[i]) for i in range(nc)]
        else:
            q, r = divmod(len(cost), nc)
            runs, u = [], 0
            for i in range(nc):
                m = q + (i >= nc - r); runs.append((u, m)); u += m
        self.work = [(ttnn.CoreCoord(i % G.x, i // G.x), *r) for i, r in enumerate(runs)]
        self.cores = ttnn.num_cores_to_corerangeset(nc, G, row_wise=True)
        a, b = (dev.worker_core_from_logical_core(c) for c in (ttnn.CoreCoord(0, 0), ttnn.CoreCoord(G.x - 1, G.y - 1)))
        self.rect = [a.x, a.y, b.x, b.y]
        self.out_shape = ttnn.Shape([1, 1, 32, nk * n] if diag else [1, nk, 32, n])

    def __call__(self, x, w4=None, idx=None, w8=None):
        y = ttnn.allocate_tensor_on_device(self.out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.L1_MEMORY_CONFIG)
        KT, NT, n4, infl = self.KT, self.NT, self.n4, self.inflight
        XT = KT * (self.nk if self.psx else 1)
        cb = lambda i, fmt, page, n, extra=(): ttnn.CBDescriptor(total_size=page * n, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=j, data_format=fmt, page_size=page) for j in (i, *extra)])
        half = ttnn.TileDescriptor(16, 32, False)
        cb16 = lambda i, n: ttnn.CBDescriptor(total_size=1024 * n, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=1024, tile=half)])
        cbs = [cb16(0, XT), cb16(16, 2), cb16(6, 1)]
        if n4:
            cbs += [cb(1, ttnn.bfloat4_b, 512, 16 * infl), cb(2, ttnn.uint32, 512, 2 * infl), cb(4, ttnn.bfloat8_b, 1088, 2 * KT, (5,)),
                    cb(3, ttnn.uint16, idx.buffer_aligned_page_size(), 1)]
        if w8 is not None:
            cbs.append(cb(7, ttnn.fp8_e4m3, 1024, 8 * infl))
        t4, ti, t8 = w4 or w8, idx or w8, w8 or w4                  # absent inputs: any valid buffer, never read
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        step = len(self.work) // self.ns                            # senders spread over the grid
        for i, (c, u0, m) in enumerate(self.work):
            rr[c.x][c.y] = [x.buffer_address(), t4.buffer_address(), ti.buffer_address(), u0, m, i // step if i % step == 0 else 255,
                            *self.rect, t8.buffer_address()]
            rw[c.x][c.y] = [y.buffer_address(), u0, m]
            rc[c.x][c.y] = [u0, m]
        cfg = ttnn.ComputeConfigDescriptor()
        cfg.math_fidelity = self.fid; cfg.fp32_dest_acc_en = self.fp32; cfg.math_approx_mode = True
        kern = lambda f, ct, rt, c: ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=self.cores, compile_time_args=ct,
                                                          runtime_args=rt, defines=self.defines, config=c, compiler_include_paths=[KDIR])
        ks = [kern("native_gemv_reader.cpp", [KT, NT, XT, len(self.work) - 1, infl, rot_of(KT), self.ns, n4] + acc(x) + acc(t4) + acc(ti) + acc(t8),
                   rr, ttnn.ReaderConfigDescriptor()),
              kern("native_gemv_writer.cpp", [KT, NT, n4, self.diag] + acc(y), rw, ttnn.WriterConfigDescriptor()),
              kern("native_gemv_compute.cpp", [KT, NT, XT, 4 if self.fp32 else 8, n4], rc, cfg)]
        io = [x] + [t for t in (w4, idx, w8) if t is not None] + [y]
        return ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=ks, semaphores=[
            ttnn.SemaphoreDescriptor(id=g, core_ranges=self.cores, initial_value=0) for g in range(self.ns)], cbs=cbs))


class Fp8Dense:
    """A dense FP8 weight (or several with the same input, stacked along `out`; or a grouped one) with its op."""

    def __init__(self, dev, ck, names, groups=1, **kw):
        w, self.scale, self.snr = fp8_common_scale(ck, names)
        n, k = w.shape
        self.n, self.w = n, upload_pages(dev, pack_fp8(w))
        self.op = NativeGemv(dev, k, n // groups, n8=groups, scale=self.scale, diag=groups if groups > 1 else 0, **kw)

    def __call__(self, x):
        return ttnn.reshape(self.op(x, w8=self.w), (32, self.n))


def pack_fp8(w):
    """float8_e4m3 [out, in] -> [out/32 * in/128, 1024] int32 pages: 4 consecutive `in` tiles, faces in tile order."""
    O, N = w.shape
    nt, kt = O // 32, N // 32
    f = w.contiguous().view(torch.uint8).view(nt, 2, 16, kt, 2, 16).permute(0, 3, 1, 4, 2, 5)
    return f.reshape(nt * kt // 4, 4096).contiguous().view(torch.int32)


def upload_pages(dev, pages):
    return ttnn.from_torch(pages, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def fp8_common_scale(ck, names):
    """FP8 weights (stacked along `out`) with one scale for the whole matrix: (float8_e4m3 [out, in], scale, SNR dB). The
    checkpoint scales each 32x32 block by a power of two, at most 2^4 apart inside a matrix; block values are moved to the
    largest of those exponents, which is exact unless a value drops into e4m3's subnormals (0.02-0.04 % of them)."""
    names = [names] if isinstance(names, str) else names
    ws = [ck.raw(n).float() for n in names]
    ss = [ck.raw(n[: -len("weight")] + "scale").view(torch.uint8).int() - 127 for n in names]
    top = max(int(s.max()) for s in ss)
    out, err, tot = [], 0.0, 0.0
    for w, s in zip(ws, ss):
        bo, bi = w.shape[0] // s.shape[0], w.shape[1] // s.shape[1]
        v = w * torch.pow(2.0, (s - top).float()).repeat_interleave(bo, 0).repeat_interleave(bi, 1)
        q = v.to(torch.float8_e4m3fn)
        err += (q.float() - v).double().square().sum().item(); tot += v.double().square().sum().item()
        out.append(q.view(torch.uint8))
    snr = 10 * math.log10(tot / max(err, 1e-300))
    return torch.cat(out).view(torch.float8_e4m3fn), 2.0 ** top, snr
