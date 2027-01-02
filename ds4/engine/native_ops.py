"""Weights kept in the checkpoint's own formats on the card (FP4 experts, FP8 dense), and the fused op that reads, decodes
and multiplies them (kernels/native_gemv_*.cpp, through ttnn.generic_op).

FP8: e4m3 tiles, 1024 B, read by the unpacker directly. FP4: packed page (4608 B, 8 tiles): 8 x 512 B of codes + 8 x 64 B of the final bfp8 exponents = 576 B per 32x32 tile, against
1088 B for bfp8. Nothing is rounded: FP4's values and scales are exact in bfp8 when the 16-element exponent groups lie along
the checkpoint's `in` axis.
"""
import math
import os
import struct
import numpy as np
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


def upload_fp4(dev, get_parts, n, chunk=16, cache=None):
    """get_parts(e) -> (codes, sexp) of expert e. One interleaved DRAM tensor, page = packed page. With DS4_CACHE set, the
    packed pages are kept in $DS4_CACHE/<cache>.npy (packing 384 experts takes minutes)."""
    path = cache and os.environ.get("DS4_CACHE") and os.path.join(os.environ["DS4_CACHE"], f"{cache}_{n}.npy")
    if path and os.path.exists(path):
        return upload_pages(dev, torch.from_numpy(np.load(path)))
    parts = []
    for e0 in range(0, n, chunk):
        for e in range(e0, min(n, e0 + chunk)):
            c, s = get_parts(e)
            parts.append(pack_fp4(c, s, unit0=e * (c.shape[0] // 32)))
    w = torch.cat(parts)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path + ".tmp.npy", w.numpy()); os.replace(path + ".tmp.npy", path)
    return ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


XS = 16      # the native path feeds its GEMVs x * 2^-XS, see NativeGemv


def spread(pages, kb):
    """FP8 pages (pack_fp8) for a NativeGemv with parts > 1: inside every 8 pages of a column the order is turned, so that parts that start 8 pages apart start on different DRAM banks."""
    if kb % 8: return pages
    n = len(pages) // kb; c, q = torch.meshgrid(torch.arange(n), torch.arange(kb), indexing="ij"); at = c * kb + ((q & ~7) | ((q + 3 * c + (q >> 3)) & 7)); out = torch.empty_like(pages); out[at.flatten()] = pages; return out


def row_parts(dev, k, n):
    """How many cores should share an output tile of an FP8 matrix with n rows (S65): as many as the grid has for it, up to 8."""
    g = dev.compute_with_storage_grid_size(); return max(1, min(8, g.x * g.y // (n // 32), k // 128))


class NativeGemv:
    """y[slot] = x(or x[slot]) @ W[slot]^T over nk = n4 + n8 slots of a [n, k] matrix each: the first n4 slots are FP4 matrices
    picked by `idx` out of w4 (idx entries after the last used one may be 0xFFFF: skipped), the others are the FP8 matrices of
    w8 in order (scale: their common power-of-two scale). Rows 0..15 of x are used (one token per row).
      x     one input for all slots: [.., 32, k];   per_slot_x: [1, nk, 32, k]. bf16 tiles, interleaved L1
      y     [1, nk, 32, n] bf16 L1;   grouped: [1, 1, 32, nk * n];   heads = h: [tokens * n / (32 h), 32 h] per head rows
      grouped: slot g runs on grid row g, its x [g] is multicast along that row
      zero_skipped: skipped slots get zero output (else their output is undefined)
      xs, ys: x comes in as x * 2^-xs, y goes out as y * 2^-ys. With FP8 slots the sums run in DEST times 2^(112 - xs) / scale, and fp32
      ends at 2^128: with xs = 0 every |y| above 2^16 * scale (16 for layer 0's wq_a) is clipped or infinite (S41, S42)."""

    def __init__(self, dev, k, n, n4=0, n8=0, per_slot_x=False, scale=None, grouped=False, heads=0, tokens=1, zero_skipped=False,
                 fp32=True, fidelity=ttnn.MathFidelity.HiFi3, defines=(), inflight=4, xs=0, ys=0, parts=1, chunk=None):
        """parts > 1 (S63): one FP8 matrix with few rows. That many cores share an output tile, each takes a part of the input and the first adds up; w8 must come from `spread`.
        chunk: tiles of x per multicast (S65)."""
        defines = [d if isinstance(d, tuple) else (d, "1") for d in defines]
        if n8:
            e = 127 - 112 + round(math.log2(scale)) + xs - ys       # bf16 bits of scale * 2^(xs - ys - 112) (native_gemv_compute.cpp)
            assert 0 < e < 255 and 2.0 ** round(math.log2(scale)) == scale
            defines.append(("SCALE_BF16", str(e << 7)))
        if n4 and xs != ys:
            defines.append(("SCALE4_BF16", str((127 + xs - ys) << 7)))
        self.parts = parts
        chunk = chunk or (k // 32 if per_slot_x else max([c for c in range(8, 81 if parts > 1 else 33, 8) if k // 32 % c == 0], default=8)); assert per_slot_x or k // 32 % chunk == 0, (k, chunk); defines.append(("XCH", str(chunk)))
        if parts > 1:
            g = dev.compute_with_storage_grid_size(); assert n4 == 0 and n8 == 1 and not grouped and not per_slot_x and n // 32 * parts <= g.x * g.y and parts <= k // 128 and fp32; defines.append(("PARTS", str(parts)))
        self.defines, self.inflight, self.n4, self.n8, self.heads, self.tokens, self.zero = defines, inflight, n4, n8, heads, tokens, zero_skipped
        nk = n4 + n8
        self.pre = None                                             # {(x, y): (L1 address, first page, pages)}: see Prefetch
        self.dev, self.KT, self.NT, self.nk, self.psx, self.fp32, self.fid = dev, k // 32, n // 32, nk, per_slot_x, fp32, fidelity
        G = dev.compute_with_storage_grid_size()
        vc = lambda x, y: dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        rect = lambda y0, y1: [vc(0, y0).x, vc(0, y0).y, vc(G.x - 1, y1).x, vc(G.x - 1, y1).y]
        # per core: coordinates, static run (u0, nu), sender?, rectangle, receivers, first x page, (core number, cores) of the split
        self.work = []
        if grouped:
            assert nk <= G.y and not n4
            q, r = divmod(self.NT, G.x)
            for g in range(nk):
                u = g * self.NT
                for i in range(G.x):
                    m = q + (i >= G.x - r)
                    self.work.append((ttnn.CoreCoord(i, g), u, m, i == 0, rect(g, g), G.x - 1, g * self.KT, 0, 0)); u += m
            self.cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(G.x - 1, nk - 1))})
        else:
            nc = G.x * G.y
            for i in range(nc):
                self.work.append((ttnn.CoreCoord(i % G.x, i // G.x), 0, 0, i == 0, rect(0, G.y - 1), nc - 1, 0, i, nc))
            self.cores = ttnn.num_cores_to_corerangeset(nc, G, row_wise=True)
        # per_slot_x: x buffers per core = most slots one core works on
        self.nx = min(nk, (-(-nk * self.NT // (G.x * G.y)) - 1) // self.NT + 2) if per_slot_x else 0
        self.vx = [vc(x, 0).x for x in range(G.x)]
        r = rect(0, G.y - 1); assert r[3] - r[1] == G.y - 1, r
        self.defines.append(("GRID_X", str(G.x)))
        self.out_shape = ttnn.Shape([tokens * n // (32 * heads), 32 * heads] if heads else [1, 1, 32, nk * n] if grouped else [1, nk, 32, n])

    def __call__(self, x, w4=None, idx=None, w8=None, out=None):
        pre = self.pre or {}
        y = out if out is not None else ttnn.allocate_tensor_on_device(self.out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.L1_MEMORY_CONFIG)
        KT, NT, n4, infl = self.KT, self.NT, self.n4, self.inflight
        cb = lambda i, fmt, page, n, extra=(): ttnn.CBDescriptor(total_size=page * n, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=j, data_format=fmt, page_size=page) for j in (i, *extra)])
        half = ttnn.TileDescriptor(16, 32, False)
        cb16 = lambda i, n: ttnn.CBDescriptor(total_size=1024 * n, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=1024, tile=half)])
        cbs = [cb16(0, KT * max(1, self.nx)), cb16(16, 2), cb16(6, 1), cb(8, ttnn.uint32, 64, 1), cb(9, ttnn.uint32, 64, 1)]
        if n4:
            cbs += [cb(1, ttnn.bfloat4_b, 512, 16 * infl), cb(2, ttnn.uint32, 512, 2 * infl), cb(4, ttnn.bfloat8_b, 1088, 2 * KT, (5,)),
                    cb(3, ttnn.uint16, idx.buffer_aligned_page_size(), 1)]
        if w8 is not None:
            cbs.append(cb(7, ttnn.fp8_e4m3, 1024, 8 * infl))
        if self.parts > 1:
            cbs += [ttnn.CBDescriptor(total_size=2048 * n, core_ranges=self.cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=2048, tile=half)]) for i, n in ((10, self.parts - 1), (11, 1))]
        t4, ti, t8 = w4 or w8, idx or w8, w8 or w4                  # absent inputs: any valid buffer, never read
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, u0, m, sender, rect, ndest, xb, i, nc in self.work:
            rr[c.x][c.y] = [x.buffer_address(), t4.buffer_address(), ti.buffer_address(), u0, m, 0 if sender else 255, *rect, t8.buffer_address(),
                            ndest, xb, i, nc, *pre.get((c.x, c.y), (0, 0, 0)), *self.vx]
            rw[c.x][c.y] = [y.buffer_address(), i, nc] + ([rect[1], *self.vx] if self.parts > 1 else []); rc[c.x][c.y] = [i]
        cfg = ttnn.ComputeConfigDescriptor()
        cfg.math_fidelity = self.fid; cfg.fp32_dest_acc_en = self.fp32; cfg.math_approx_mode = True
        if self.parts > 1: um = [ttnn.UnpackToDestMode.Default] * 64; um[10] = ttnn.UnpackToDestMode.UnpackToDestFp32; cfg.unpack_to_dest_mode = um
        kern = lambda f, ct, rt, c: ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=self.cores, compile_time_args=ct,
                                                          runtime_args=rt, defines=self.defines, config=c, compiler_include_paths=[KDIR])
        own = self.nx
        ks = [kern("native_gemv_reader.cpp", [KT, NT, KT, own, infl, rot_of(KT), max(1, own), n4, self.n8] + acc(x) + acc(t4) + acc(ti) + acc(t8),
                   rr, ttnn.ReaderConfigDescriptor()),
              kern("native_gemv_writer.cpp", [KT, NT, n4, self.heads, self.tokens, int(self.zero)] + acc(y), rw, ttnn.WriterConfigDescriptor()),
              kern("native_gemv_compute.cpp", [KT, NT, KT, 4 if self.fp32 else 8, n4, own], rc if self.parts > 1 else ttnn.RuntimeArgs(), cfg)]
        io = [x] + [t for t in (w4, idx, w8) if t is not None] + [y]
        return ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=ks, semaphores=[
            ttnn.SemaphoreDescriptor(id=i, core_ranges=self.cores, initial_value=0) for i in range(max(1, own) + (self.parts > 1))], cbs=cbs))


class Prefetch:
    """SRAM as a prefetch buffer: while an op that leaves DRAM idle runs on some cores, the other cores copy the first pages of
    their share of the next FP8 matrix into their own L1. kernel() is that copy, passed to the op as `extra`; the GEMV
    (`target`, an Fp8Dense) then reads those pages locally and only the rest from DRAM. One buffer serves all layers and targets in
    turn. HCW / ATT: pages per idle core copied for wq_b in each HC op, for wo_b in the attention op (S29)."""
    HCW, ATT = 32, 32

    def __init__(self, dev, pages=64):
        self.dev, self.pages = dev, pages
        G = dev.compute_with_storage_grid_size(); nc = G.x * G.y
        self.grid = ttnn.num_cores_to_corerangeset(nc, G, row_wise=True)
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(self.grid, [pages, 1024], ttnn.ShardOrientation.ROW_MAJOR))
        self.buf = ttnn.allocate_tensor_on_device(ttnn.Shape([nc * pages, 1024]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, mem)

    def plan(self, target, busy, pages):
        """The first `busy` cores belong to the host ops; every other core holds up to `pages` pages of its share. Sets target.op.pre."""
        op, kb = target.op, target.op.KT // 4; plan = {}
        assert op.nk == 1 and op.n8 == 1
        for c, _u, _n, _s, _r, _nd, _xb, i, nc in op.work:          # the split native_gemv_reader.cpp makes
            q, r = divmod(op.NT, nc); sh = nc - r
            n = min((q + (i >= sh)) * kb, pages, self.pages)
            if n and i >= busy:
                plan[(c.x, c.y)] = (self.buf.buffer_address(), (i * q + max(0, i - sh)) * kb, n)
        op.pre = plan
        return sum(v[2] for v in plan.values()) * 4096 / 1e6        # MB

    def kernel(self, target, busy, lo, hi):
        """The copy of pages lo..hi-1 per core, to run inside a program that uses only the first `busy` cores."""
        G, op, C = self.dev.compute_with_storage_grid_size(), target.op, ttnn.CoreCoord
        y, x = divmod(busy, G.x); r = set()
        if y + (x > 0) < G.y:
            r.add(ttnn.CoreRange(C(0, y + (x > 0)), C(G.x - 1, G.y - 1)))
        if x:
            r.add(ttnn.CoreRange(C(x, y), C(G.x - 1, y)))
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "prefetch.cpp"), core_ranges=ttnn.CoreRangeSet(r),
                                     compile_time_args=[op.NT, op.KT // 4, G.x, G.x * G.y] + list(ttnn.TensorAccessorArgs(target.w).get_compile_time_args()),
                                     common_runtime_args=[target.w.buffer_address(), self.buf.buffer_address(), lo, hi],
                                     config=ttnn.ReaderConfigDescriptor(), compiler_include_paths=[KDIR])


class Route:
    """Top-K routing of T token rows in one single-core RISC-V kernel (kernels/route.cpp)."""

    def __init__(self, dev, tokens, k, n_experts, scale, xs=0):
        scale, self.one = scale * 2.0 ** -xs, (127 - xs) << 7          # the weights also carry W2's input shift
        self.dev, self.T, self.K, self.E, self.scale = dev, tokens, k, n_experts, scale
        self.nk = tokens * k + 1
        self.core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})

    def __call__(self, scores, biased):
        """scores, biased: fp32 tiles [32, E] (L1). -> idx [1, 1, 1, nk] uint16 row-major, w [1, nk, 32, 1] bf16 tiles."""
        al = lambda shape, dt, lay: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, lay, self.dev, ttnn.L1_MEMORY_CONFIG)
        idx, w = al([1, 1, 1, self.nk], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT), al([1, self.nk, 32, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        io, page = [scores, biased, idx, w], idx.buffer_aligned_page_size()
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [t.buffer_address() for t in io] + [struct.unpack("<I", struct.pack("<f", self.scale))[0]]
        size = self.T * self.E * 8 + 2048 + page
        size = (size + 63) // 64 * 64
        cb = ttnn.CBDescriptor(total_size=size, core_ranges=self.core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=size)])
        k = ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "route.cpp"), core_ranges=self.core,
                                  compile_time_args=[self.T, self.K, self.E, page, self.one] + sum((acc(t) for t in io), []), runtime_args=rt,
                                  config=ttnn.ReaderConfigDescriptor())
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
        return idx, w


class GateRoute:
    """Router in one op (S48): score = sqrt(softplus(x @ W)), exact fp32 top-K of score + bias, weights and expert list as Route makes them. One core per 32
    experts: streams its column of the bf16 weights, keeps its K best; one more core merges. Was a matmul, three eltwise ops and Route."""

    def __init__(self, dev, w, bias, tokens, k, scale, xs=0):
        """w [D, E] (float, divided by x's shift), bias [E]"""
        up = lambda t, dt: ttnn.from_torch(t.float(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.dev, self.T, self.K, self.KT, self.E, self.NE, self.nk = dev, tokens, k, w.shape[0] // 32, w.shape[1], w.shape[1] // 32, tokens * k + 1
        self.w = w if isinstance(w, ttnn.Tensor) else up(w, ttnn.bfloat16); self.b = up(bias[None].expand(32, -1), ttnn.float32)
        self.scale, self.one = struct.unpack("<I", struct.pack("<f", scale * 2.0 ** -xs))[0], (127 - xs) << 7
        self.map = self.idx = self.live = None                                  # map: [1, E] uint16 row-major L1, expert -> slot (expert_pool.py); idx: a fixed output [1, 1, 1, 2 nk]; live (with map): uint32 [1, 8], word 2 = rows that are real tokens, 0 for all
        G = dev.compute_with_storage_grid_size(); self.G = G
        self.workers = ttnn.num_cores_to_corerangeset(self.NE, G, row_wise=True); self.all = ttnn.num_cores_to_corerangeset(self.NE + 1, G, row_wise=True)
        r = ttnn.CoreCoord(self.NE % G.x, self.NE // G.x); self.root, self.rset, self.BUSY = r, ttnn.CoreRangeSet({ttnn.CoreRange(r, r)}), self.NE + 1

    def __call__(self, x, extra=()):
        """x [32, D] bf16 L1 -> idx [1, 1, 1, nk] uint16 row-major, w [1, nk, 32, 1] bf16 tiles."""
        al = lambda shape, dt, lay: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, lay, self.dev, ttnn.L1_MEMORY_CONFIG)
        mp = [self.map, self.live] if self.map is not None else []
        idx, w = self.idx if self.idx is not None else al([1, 1, 1, self.nk * (2 if mp else 1)], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT), al([1, self.nk, 32, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args()); T, K, page = self.T, self.K, idx.buffer_aligned_page_size(); up = lambda n: (n + 63) // 64 * 64
        half = ttnn.TileDescriptor(16, 32, False)
        def cb(i, fmt, size, n, tile=None):
            f = dict(tile=tile) if tile else {}
            return ttnn.CBDescriptor(total_size=size * n, core_ranges=self.all, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=size, **f)])
        cbs = [cb(0, ttnn.bfloat16, 1024, 16, half), cb(1, ttnn.bfloat16, 2048, 48), cb(2, ttnn.float32, 4096, 1), cb(16, ttnn.float32, 2048, 2, half),
               cb(3, ttnn.uint32, up(T * K * 12), 1), cb(4, ttnn.uint32, up(self.NE * ((T * K * 12 + 15) // 16 * 16)), 1)]
        rr, rw, rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); v = self.dev.worker_core_from_logical_core(self.root)
        for c in range(self.NE):
            i, j = c % self.G.x, c // self.G.x
            rr[i][j], rw[i][j] = [self.w.buffer_address(), self.b.buffer_address(), c], [x.buffer_address(), c, v.x, v.y]
        rt[self.root.x][self.root.y] = [0, 0, idx.buffer_address(), w.buffer_address(), self.scale] + [t.buffer_address() for t in mp]
        kern = lambda f, cores, ct, rt, cfg, d=(): ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=cores, compile_time_args=ct, runtime_args=rt, config=cfg, defines=list(d), compiler_include_paths=[KDIR])
        cc = ttnn.ComputeConfigDescriptor(); cc.math_fidelity = ttnn.MathFidelity.HiFi4; cc.fp32_dest_acc_en = True; cc.math_approx_mode = False
        m = [ttnn.UnpackToDestMode.Default] * 64; m[2] = ttnn.UnpackToDestMode.UnpackToDestFp32; cc.unpack_to_dest_mode = m
        ks = [kern("gate_reader.cpp", self.workers, [self.KT, self.NE] + acc(self.w) + acc(self.b), rr, ttnn.ReaderConfigDescriptor()),
              kern("gate_writer.cpp", self.workers, [self.KT, T, K] + acc(x), rw, ttnn.WriterConfigDescriptor()), kern("gate_compute.cpp", self.workers, [self.KT], ttnn.RuntimeArgs(), cc),
              kern("route.cpp", self.rset, [T, K, self.E, page, self.one] + acc(x) + acc(x) + acc(idx) + acc(w) + sum((acc(t) for t in mp), []), rt, ttnn.ReaderConfigDescriptor(), [("LISTS", "1")] + [("MAP", "1")] * bool(mp))]
        ttnn.generic_op([x, self.w, self.b] + mp + [idx, w], ttnn.ProgramDescriptor(kernels=ks + list(extra), cbs=cbs, semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=self.all, initial_value=0) for i in (0,)]))
        return idx, w


class Fp8Dense:
    """A dense FP8 weight (or several with the same input, stacked along `out`; or a grouped one: x [1, groups, 32, k]) with its op."""

    def __init__(self, dev, ck, names, groups=1, **kw):
        w, self.scale, self.snr = fp8_common_scale(ck, names)
        n, k = w.shape
        self.n, self.w = n, upload_pages(dev, pack_fp8(w))
        self.op = NativeGemv(dev, k, n // groups, n8=groups, scale=self.scale, grouped=groups > 1, **kw)

    def __call__(self, x, out=None):
        y = self.op(x, w8=self.w, out=out)
        return y if self.op.heads else ttnn.reshape(y, (32, self.n))


def pack_fp8(w):
    """float8_e4m3 [out, in] -> [out/32 * in/128, 1024] int32 pages: 4 consecutive `in` tiles, faces in tile order."""
    O, N = w.shape
    nt, kt = O // 32, N // 32
    f = w.contiguous().view(torch.uint8).view(nt, 2, 16, kt, 2, 16).permute(0, 3, 1, 4, 2, 5)
    return f.reshape(nt * kt // 4, 4096).contiguous().view(torch.int32)


def upload_pages(dev, pages, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(pages, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)


_ahead = {}


def prepare(pool, ck, *names):
    """fp8_common_scale of these matrices in a thread: the call that wants one finds it done"""
    for n in names:
        n = [n] if isinstance(n, str) else n; _ahead.setdefault((id(ck), *n), pool.submit(_common_scale, ck, n))


def fp8_common_scale(ck, names):
    """FP8 weights (stacked along `out`) with one scale for the whole matrix: (float8_e4m3 [out, in], scale, SNR dB). The
    checkpoint scales each 32x32 block by a power of two, at most 2^4 apart inside a matrix; block values are moved to the
    largest of those exponents, which is exact unless a value drops into e4m3's subnormals (0.02-0.04 % of them)."""
    names = [names] if isinstance(names, str) else names; f = _ahead.pop((id(ck), *names), None); return f.result() if f else _common_scale(ck, names)


def _common_scale(ck, names):
    ws = [ck.raw(n).view(torch.uint8) for n in names]
    ss = [ck.raw(n[: -len("weight")] + "scale").view(torch.uint8).int() - 127 for n in names]
    top = max(int(s.max()) for s in ss); every = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    out, err, tot = [], 0.0, 0.0
    for w, s in zip(ws, ss):
        bo, bi = w.shape[0] // s.shape[0], w.shape[1] // s.shape[1]; blocks = w.reshape(s.shape[0], bo, s.shape[1], bi).transpose(1, 2).contiguous()
        for e in s.unique().tolist():                            # a byte has 256 values: what each becomes is computed once per exponent, then looked up
            v = every * 2.0 ** (e - top); q = v.to(torch.float8_e4m3fn); at = s == e; x = blocks[at]; n = torch.bincount(x.flatten(), minlength=256).double(); ok = n > 0
            err += (n * (q.float() - v).double().square())[ok].sum().item(); tot += (n * v.double().square())[ok].sum().item()
            if e != top: blocks[at] = q.view(torch.uint8)[x.int()]
        out.append(blocks.transpose(1, 2).reshape(w.shape))
    snr = 10 * math.log10(tot / max(err, 1e-300))
    return torch.cat(out).view(torch.float8_e4m3fn), 2.0 ** top, snr


class WindowAttention:
    """Sliding-window attention of `tokens` consecutive tokens in one op (kernels/attn_*.cpp): the position comes from a device
    tensor, so one trace serves every step. ring [slots, 512]: KV rows at position % slots (slots >= window + tokens - 1: a
    draft token never overwrites a row an earlier one still needs, and rejected drafts are simply written over).
    far = NF > 0: also `NF * 128` rows of the compressed KV cache per token, picked by an index list: NF more cores per 16 heads, each
    with its own part of the softmax, joined exactly on the first core (S30)."""

    def __init__(self, dev, freqs, sink, scale, tokens=1, heads=64, dim=512, window=128, groups=8, far=0, ys=0, block=0):
        """block > 0 (DSpark's draft layers): rows 0 .. block - 1 are the drafts, which all see each other and the `window` main tokens before them; the other rows are main
        tokens, of which only the first a (word 1 of pos) count: their KV enters the ring at pos, pos + 1, .., the drafts' at pos + a on, where the next main tokens replace it."""
        self.block = block; self.NF, self.FST = far, 4                                  # far parts, tile rows per part
        self.dev, self.T, self.H, self.KT, self.win, self.hg = dev, tokens, heads, dim // 32, window, heads // groups
        self.slots = (window + tokens - 1 + 31) // 32 * 32 if tokens > 1 else window
        self.rt = 2 * freqs.shape[1] // 32
        t = torch.cat([freqs.real.float(), freqs.imag.float()], 1).contiguous()
        self.table = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        s = torch.full((heads, 32), -1e30); s[:, 0] = sink
        self.sink = ttnn.from_torch(s, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        b = struct.unpack("<I", struct.pack("<f", scale))[0]
        self.defines = [("SCALE_HI", str(b >> 16)), ("SCALE_LO", str(b & 0xFFFF))] + ([("OUT_BITS", str((127 - ys) << 23))] if ys else [])
        G = dev.compute_with_storage_grid_size()
        self.nb = heads // 16
        self.xy = [ttnn.CoreCoord(i % G.x, i // G.x) for i in range(tokens * self.nb * (1 + far))]      # hubs, then far cores
        self.BUSY = len(self.xy)
        self.cores = ttnn.num_cores_to_corerangeset(len(self.xy), G, row_wise=True)
        # written by the op, zero elsewhere for ever (rows of absent tokens must stay finite)
        self.out = ttnn.from_torch(torch.zeros(1, groups, 32, self.hg * dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

    def new_ring(self, kv, pos):
        """kv [window, dim]: rotated rows, slot q % window holds position q < pos."""
        r = torch.zeros(self.slots, kv.shape[1])
        for q in range(max(0, pos - self.win), pos):
            r[q % self.slots] = kv[q % self.win]
        return ttnn.from_torch(r, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=ttnn.L1_MEMORY_CONFIG)

    def __call__(self, q, kv, ring, pos, extra=(), cache=None, idx=None):
        """q [tokens * heads, dim] tiles, kv [32, dim] (row t), pos: uint32 [1, 8] row-major device tensor. extra: kernels for
        the cores this op leaves idle (Prefetch). far: cache [rows, dim] bf16 row-major (DRAM), idx [tokens, far * 128] uint32
        row-major (0xFFFFFFFF: no row)."""
        KT, T, ST, NF, FST = self.KT, self.T, self.slots // 32, self.NF, self.FST
        hubs, farc = self.xy[:T * self.nb], self.xy[T * self.nb:]
        G = self.dev.compute_with_storage_grid_size()
        hub_set = ttnn.num_cores_to_corerangeset(len(hubs), G, row_wise=True)
        half = ttnn.TileDescriptor(16, 32, False)
        def cb(i, fmt, page, n, h=True):
            f = dict(buffer_index=i, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=page * n, core_ranges=self.cores, format_descriptors=[ttnn.CBFormatDescriptor(**f, **(dict(tile=half) if h else {}))])
        B, F = ttnn.bfloat16, ttnn.float32
        cbs = [cb(0, B, 1024, KT), cb(1, B, 2048, 1 + 2 * self.rt, False), cb(2, B, 2048, ST * KT, False), cb(3, B, 2048, ST, False), cb(4, F, 2048, 1),
               cb(5, B, 1024, KT), cb(6, ttnn.uint32, 64 + 128 * self.rt, 1, False), cb(7, ttnn.uint32, 64, 1, False), cb(8, F, 2048, KT), cb(9, F, 2048, ST),
               cb(10, F, 2048, KT), cb(11, B, 1024, 1), cb(16, B, 1024, KT), cb(17, B, 1024, KT)]
        if NF:
            assert FST <= ST
            page = idx.buffer_aligned_page_size()
            cbs[7] = cb(7, ttnn.uint32, max(64, page), 1, False)
            cbs += [cb(12, F, 2048, 1), cb(13, F, 2048, NF), cb(14, F, 2048, NF * KT), cb(15, B, 2048, FST * KT, False), cb(18, F, 2048, 2), cb(19, F, 2048, KT)]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        nocs = []
        for c in hubs:
            v = self.dev.worker_core_from_logical_core(c); nocs += [v.x, v.y]
        rd = [q, kv, ring, self.table, self.sink, pos]; wr = [ring, self.out, pos]
        for i, c in enumerate(hubs):
            t, b = divmod(i, self.nb)
            rr[c.x][c.y] = [x.buffer_address() for x in rd] + [t, b]
            rw[c.x][c.y] = [x.buffer_address() for x in wr] + [t, b, len(hubs)] + (nocs if b == 0 else [])
            rc[c.x][c.y] = [int(b == 0)]
        cfg = ttnn.ComputeConfigDescriptor()
        cfg.math_fidelity = ttnn.MathFidelity.HiFi4; cfg.fp32_dest_acc_en = True; cfg.dst_full_sync_en = True; cfg.math_approx_mode = False
        m = [ttnn.UnpackToDestMode.Default] * 64
        for j in (4, 10, 12, 13, 14, 18) if NF else (4,):           # copied to DEST in full fp32
            m[j] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = m
        NFD = [("NF", str(NF))] + ([("BLOCK", str(self.block))] if self.block else [])
        kern = lambda f, ct, rt, c, cores=hub_set, d=(): ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=cores, compile_time_args=ct,
            runtime_args=rt, defines=self.defines + NFD + list(d), config=c, compiler_include_paths=[KDIR])
        ks = [kern("attn_reader.cpp", [T, self.slots, self.win, KT, self.rt] + sum((acc(x) for x in rd), []), rr, ttnn.ReaderConfigDescriptor()),
              kern("attn_writer.cpp", [T, self.slots, KT, self.hg] + sum((acc(x) for x in wr), []), rw, ttnn.WriterConfigDescriptor()),
              kern("attn_compute.cpp", [KT, ST, self.rt], rc, cfg)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.cores, initial_value=0)]
        if NF:
            fr, fw, fc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); fd = [q, self.table, pos, idx, cache]
            for i, c in enumerate(farc):
                h, part = divmod(i, NF); t, b = divmod(h, self.nb); v = self.dev.worker_core_from_logical_core(hubs[h])
                fr[c.x][c.y] = [x.buffer_address() for x in fd] + [t, b, part]
                fw[c.x][c.y] = [part, v.x, v.y]
                fc[c.x][c.y] = [0]
            far_set = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in farc})
            ks += [kern("attn_far_reader.cpp", [FST, KT, self.rt, page] + sum((acc(x) for x in fd), []), fr, ttnn.ReaderConfigDescriptor(), far_set),
                   kern("attn_far_writer.cpp", [KT], fw, ttnn.WriterConfigDescriptor(), far_set),
                   kern("attn_compute.cpp", [KT, FST, self.rt], fc, cfg, far_set, [("FAR", "1")])]
            sems.append(ttnn.SemaphoreDescriptor(id=1, core_ranges=self.cores, initial_value=0))
            rd = rd + [idx, cache]
        return ttnn.generic_op(rd + [self.out], ttnn.ProgramDescriptor(kernels=ks + list(extra), cbs=cbs, semaphores=sems))
