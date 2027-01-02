// Reader of the native-format GEMV. Every core streams the weight pages of its units from DRAM: packed FP4 pages (8 tiles: 8 x
// 512 B codes, then 8 x 64 B bfp8 exponents) for slots < S8, FP8 pages (4 e4m3 tiles) for the rest. unit = slot * NT + output
// column; slot -> expert by `idx` for FP4 (entries after the last used one are SKIP: the work is split over the used
// slots), FP8 slots are stored in slot order.
// x (rows 0..15 of every tile: 1 KB): one sender reads it from interleaved L1 and multicasts it to its rectangle in chunks
// (more senders are slower, S21). OWNX = NB > 0: one x per slot; the first core of a slot reads it and multicasts it to the slot's
// cores (a part of a grid row, full rows, a part of a row), into x buffer (slot % NB). (Every core reading its own x: 28 us of W2's 134, S34.)
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0), w_addr = get_arg_val<uint32_t>(1), idx_addr = get_arg_val<uint32_t>(2), w8_addr = get_arg_val<uint32_t>(10);
    const uint32_t NDEST = get_arg_val<uint32_t>(11), x_base = get_arg_val<uint32_t>(12), core = get_arg_val<uint32_t>(13), ncores = get_arg_val<uint32_t>(14);
    // FP8 pages [pre_first, pre_first + pre_n) are already in this core's L1 at pre_addr (Prefetch)
    const uint32_t pre_addr = get_arg_val<uint32_t>(15), pre_first = get_arg_val<uint32_t>(16), pre_n = get_arg_val<uint32_t>(17);
    uint32_t u0 = get_arg_val<uint32_t>(3), nu = get_arg_val<uint32_t>(4), me = get_arg_val<uint32_t>(5);   // me: sender number or >= NS
    const uint32_t x0 = get_arg_val<uint32_t>(6), y0 = get_arg_val<uint32_t>(7), x1 = get_arg_val<uint32_t>(8), y1 = get_arg_val<uint32_t>(9);
    constexpr uint32_t KT = get_compile_time_arg_val(0), NT = get_compile_time_arg_val(1), XT = get_compile_time_arg_val(2);
    constexpr uint32_t OWNX = get_compile_time_arg_val(3), INFLIGHT = get_compile_time_arg_val(4), ROT = get_compile_time_arg_val(5), NS = get_compile_time_arg_val(6);
    constexpr uint32_t S8 = get_compile_time_arg_val(7), N8 = get_compile_time_arg_val(8);
    constexpr uint32_t cb_x = 0, cb_w4 = 1, cb_hdr = 2, cb_idx = 3, cb_w8 = 7, HDR = 512, XB = 1024;
#ifdef XCH                                              // tiles of x per multicast
    constexpr uint32_t CH = XCH;
#else
    constexpr uint32_t CH = 8;
#endif
    constexpr auto ax = TensorAccessorArgs<9>();
    constexpr auto aw = TensorAccessorArgs<ax.next_compile_time_args_offset()>();
    constexpr auto ai = TensorAccessorArgs<aw.next_compile_time_args_offset()>();
    constexpr auto aw8 = TensorAccessorArgs<ai.next_compile_time_args_offset()>();
    const auto sw8 = TensorAccessor(aw8, w8_addr);
    const auto sx = TensorAccessor(ax, x_addr);
    const auto sw = TensorAccessor(aw, w_addr);
    const auto si = TensorAccessor(ai, idx_addr);
    constexpr uint32_t CHUNKS = XT / CH;
    volatile tt_l1_ptr uint32_t* sem[NS];                // sem[g]: chunks of sender g's part that have arrived
    for (uint32_t g = 0; g < NS; ++g) sem[g] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(g));

    const uint32_t l1i = get_write_ptr(cb_idx);
    if constexpr (S8 > 0) noc_async_read(si.get_noc_addr(0), l1i, get_local_cb_interface(cb_idx).fifo_page_size);
    if (!OWNX && me < NS) {
        const uint32_t base = get_write_ptr(cb_x), c0 = me * CHUNKS / NS, c1 = (me + 1) * CHUNKS / NS, sa = get_semaphore(me);
#ifndef NO_X
        for (uint32_t k = c0 * CH; k < c1 * CH; ++k) noc_async_read(sx.get_noc_addr(x_base + k), base + k * XB, XB);
#endif
        noc_async_read_barrier();
        for (uint32_t c = c0; c < c1; ++c) {
            const uint32_t p = base + c * CH * XB;
#ifndef NO_XMCAST
            noc_async_write_multicast(p, get_noc_multicast_addr(x0, y0, x1, y1, p), CH * XB, NDEST);
#endif
            *sem[me] = c - c0 + 1;
            noc_semaphore_set_multicast(sa, get_noc_multicast_addr(x0, y0, x1, y1, sa), NDEST);
            noc_async_writes_flushed();
        }
    }
    uint32_t got = OWNX ? CHUNKS : 0, grp = OWNX ? NS : 0, in_grp = 0;               // x chunks pushed to the compute kernel, in order over the parts
    auto poll_x = [&]() {
        invalidate_l1_cache();
        while (grp < NS) {
            const uint32_t size = (grp + 1) * CHUNKS / NS - grp * CHUNKS / NS, c = *sem[grp];
            if (c > in_grp) { cb_push_back(cb_x, (c - in_grp) * CH); got += c - in_grp; in_grp = c; }
            if (in_grp < size) break;
            ++grp; in_grp = 0;
        }
    };
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1i);
    invalidate_l1_cache();
    uint32_t used = 0;
    while (used < S8 && ids[used] != 0xFFFF) ++used;
#ifdef PARTS                                             // one FP8 matrix with few output tiles (S63): core c multiplies part c % PARTS of the input for tile c / PARTS
    const uint32_t part = core % PARTS;
    u0 = core / PARTS; nu = core < NT * PARTS;
    if (!nu) u0 = 0;
#else
    if (ncores) {                                        // contiguous, equal runs over the used slots; the short ones first
        const uint32_t tot = (used + N8) * NT, q = tot / ncores, shorts = ncores - tot % ncores;
        nu = q + (core >= shorts);
        u0 = core * q + (core > shorts ? core - shorts : 0);
    }
#endif
    for (uint32_t c = 8; c < 10; ++c) {                  // the plan, for the compute and the writer kernel
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(c));
        p[0] = u0; p[1] = nu; p[2] = used;
        cb_push_back(c, 1);
    }
    auto phys = [&](uint32_t l) { return l < used ? l : S8 + l - used; };
    auto stream = [&]<uint32_t TP, uint32_t R, uint32_t PB = 4096, bool HD = false>(const auto& sw, uint32_t unit, uint32_t cb) {     // one unit's KT tiles
        constexpr uint32_t KB = KT / TP;
        const uint32_t base = unit * KB;
        uint32_t rot = (unit >> 1) % R;              // page b of a unit is stored at (b + rot) % KB: spreads the DRAM banks
        for (uint32_t b = 0; b < KB;) {
            const uint32_t n = (KB - b) < INFLIGHT ? (KB - b) : INFLIGHT;      // pages in flight: half of the ring
            while (!cb_pages_reservable_at_back(cb, TP * n) || (HD && !cb_pages_reservable_at_back(cb_hdr, n))) poll_x();
            uint32_t wp = get_write_ptr(cb), hp = 0;
            const uint32_t we = get_local_cb_interface(cb).fifo_limit, ws = get_local_cb_interface(cb).fifo_size;
            if constexpr (HD) hp = get_write_ptr(cb_hdr);
            for (uint32_t i = 0; i < n; ++i, wp += PB) {
                if (wp >= we) wp -= ws;
#ifndef NO_DRAM
                uint64_t a;
                if (TP == 4 && base + rot - pre_first < pre_n) a = get_noc_addr(pre_addr + (base + rot - pre_first) * PB);
                else a = sw.get_noc_addr(base + rot);
                noc_async_read(a, wp, PB);
                if constexpr (HD) {
                    if (hp >= get_local_cb_interface(cb_hdr).fifo_limit) hp -= get_local_cb_interface(cb_hdr).fifo_size;
                    noc_async_read(a + PB, hp, HDR);
                    hp += HDR;
                }
#endif
                if (++rot == KB) rot = 0;
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < n; ++i) {       // one by one: the ring wraps
                cb_push_back(cb, TP);
                if constexpr (HD) cb_push_back(cb_hdr, 1);
            }
            poll_x();
            b += n;
        }
    };
#ifdef PARTS
    if (nu) {                                            // pages b0 .. b1 - 1 of the column, in blocks of 8 that start on different DRAM banks (native_ops.spread)
        constexpr uint32_t KB = KT / 4;
        const uint32_t b1 = (part + 1) * KB / PARTS;
        for (uint32_t b = part * KB / PARTS; b < b1;) {
            const uint32_t n = b1 - b < INFLIGHT ? b1 - b : INFLIGHT;
            while (!cb_pages_reservable_at_back(cb_w8, 4 * n)) poll_x();
            uint32_t wp = get_write_ptr(cb_w8);
            const uint32_t we = get_local_cb_interface(cb_w8).fifo_limit, ws = get_local_cb_interface(cb_w8).fifo_size;
            for (uint32_t i = 0; i < n; ++i, wp += 4096) {
                if (wp >= we) wp -= ws;
                const uint32_t q = b + i, at = KB % 8 ? q : (q & ~7u) | ((q + 3 * u0 + (q >> 3)) & 7);
                noc_async_read(sw8.get_noc_addr(u0 * KB + at), wp, 4096);
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < n; ++i) cb_push_back(cb_w8, 4);
            poll_x();
            b += n;
        }
    }
    const uint32_t left = 0;
#else
    const uint32_t left = nu;
#endif
    uint32_t l = u0 / NT, col = u0 % NT, slot = phys(l), loaded = 0;
    const uint32_t tot = (used + N8) * NT, qq = ncores ? tot / ncores : 0, sh = ncores ? ncores - tot % ncores : 0;
    constexpr uint32_t GX = GRID_X;                      // logical grid width (the NoC x coordinates have a gap, the rows do not)
    auto core_of = [&](uint32_t u) { return u < sh * qq ? u / qq : sh + (u - sh * qq) / (qq + 1); };       // the core that makes unit u
    auto arrived = [&](uint32_t s) { while (!*sem[s % NS]) invalidate_l1_cache(); };
    if constexpr (OWNX) {
        // The sender reads x into its own buffer and sends it on from there. It is never part of a rectangle, and one receiver gets a plain
        // write: a multicast whose only destination is the sender hangs the NoC (dataflow_api.h), and that took the whole PC down once.
        auto vx = [](uint32_t c) { return get_arg_val<uint32_t>(18 + c); };
        for (uint32_t s = 0; s < used + N8; ++s) {
            const uint32_t c0 = core_of(s * NT), c1 = core_of((s + 1) * NT - 1);
            if (c0 != core) continue;
            const uint32_t dst = get_write_ptr(cb_x) + (s % NS) * KT * XB, sa = get_semaphore(s % NS);
            for (uint32_t k = 0; k < KT; ++k) noc_async_read(sx.get_noc_addr(phys(s) * KT + k), dst + k * XB, XB);
            noc_async_read_barrier();
            auto parts = [&](auto f) {                   // f(column 0, row 0, column 1, row 1, cores) over the cores c0 + 1 .. c1
                if (c1 == c0) return;
                const uint32_t b = c0 + 1, ra = b / GX, rb = c1 / GX, ca = b % GX, cb = c1 % GX;
                if (ra == rb) { f(ca, ra, cb, ra, c1 - b + 1); return; }
                f(ca, ra, GX - 1, ra, GX - ca);
                if (rb > ra + 1) f(0, ra + 1, GX - 1, rb - 1, (rb - ra - 1) * GX);
                f(0, rb, cb, rb, cb + 1);
            };
            parts([&](uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1, uint32_t n) {
                for (uint32_t k = 0; k < KT; k += CH) {
                    const uint32_t p = dst + k * XB, bytes = (KT - k < CH ? KT - k : CH) * XB;
                    if (n == 1) noc_async_write(p, get_noc_addr(vx(a0), y0 + b0, p), bytes);
                    else noc_async_write_multicast(p, get_noc_multicast_addr(vx(a0), y0 + b0, vx(a1), y0 + b1, p), bytes, n);
                }
            });
            noc_async_write_barrier();
            *sem[s % NS] = 1;
            parts([&](uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1, uint32_t n) {
                if (n == 1) noc_semaphore_set_remote(sa, get_noc_addr(vx(a0), y0 + b0, sa));
                else noc_semaphore_set_multicast(sa, get_noc_multicast_addr(vx(a0), y0 + b0, vx(a1), y0 + b1, sa), n);
            });
            noc_async_write_barrier();
        }
    }
    auto load_x = [&]() { if constexpr (OWNX) { arrived(l); cb_push_back(cb_x, KT); ++loaded; } };
    if (left) load_x();
    for (uint32_t u = 0; u < left; ++u) {
#ifdef W8_TP                                             // head_ops.py: block-float tiles, W8_TP of them to a page of W8_PB bytes
        if (slot >= S8) stream.template operator()<W8_TP, 1, W8_PB>(sw8, (slot - S8) * NT + col, cb_w8);
#else
        if (slot >= S8) stream.template operator()<4, 1>(sw8, (slot - S8) * NT + col, cb_w8);
#endif
        else if constexpr (S8 > 0) stream.template operator()<8, ROT, 4096, true>(sw, ids[slot] * NT + col, cb_w4);
        if (++col == NT) {
            col = 0; slot = phys(++l);
            if (u + 1 < left) load_x();
        }
    }
    while (got < CHUNKS) poll_x();
    if constexpr (OWNX) cb_push_back(cb_x, (NS - loaded) * KT);          // the ring ends where it began
    noc_async_write_barrier();
    for (uint32_t g = 0; g < NS; ++g) *sem[g] = 0;                                           // ready for the next run of this (cached, traced) program
}
