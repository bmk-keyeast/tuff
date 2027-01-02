// Reader of the native-format GEMV. Every core streams the weight pages of its units from DRAM: packed FP4 pages (8 tiles: 8 x
// 512 B codes, then 8 x 64 B bfp8 exponents) for slots < S8, FP8 pages (4 e4m3 tiles) for the rest. unit = slot * NT + output
// column; slot -> expert by `idx` for FP4 (entries after the last used one are SKIP: the work is split over the used
// slots), FP8 slots are stored in slot order.
// x (rows 0..15 of every tile: 1 KB): one sender reads it from interleaved L1 and multicasts it to its rectangle in chunks
// (more senders are slower, S21); OWNX: one x per slot, every core reads the x of the slots it works on.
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
    constexpr uint32_t cb_x = 0, cb_w4 = 1, cb_hdr = 2, cb_idx = 3, cb_w8 = 7, PB = 4096, HDR = 512, CH = 8, XB = 1024;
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
    if (ncores) {                                        // contiguous, equal runs over the used slots; the short ones first
        const uint32_t tot = (used + N8) * NT, q = tot / ncores, shorts = ncores - tot % ncores;
        nu = q + (core >= shorts);
        u0 = core * q + (core > shorts ? core - shorts : 0);
    }
    for (uint32_t c = 8; c < 10; ++c) {                  // the plan, for the compute and the writer kernel
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(c));
        p[0] = u0; p[1] = nu; p[2] = used;
        cb_push_back(c, 1);
    }
    auto phys = [&](uint32_t l) { return l < used ? l : S8 + l - used; };
    auto stream = [&]<uint32_t TP, uint32_t R>(const auto& sw, uint32_t unit, uint32_t cb) {     // one unit's KT tiles
        constexpr uint32_t KB = KT / TP;
        const uint32_t base = unit * KB;
        uint32_t rot = (unit >> 1) % R;              // page b of a unit is stored at (b + rot) % KB: spreads the DRAM banks
        for (uint32_t b = 0; b < KB;) {
            const uint32_t n = (KB - b) < INFLIGHT ? (KB - b) : INFLIGHT;      // pages in flight: half of the ring
            while (!cb_pages_reservable_at_back(cb, TP * n) || (TP == 8 && !cb_pages_reservable_at_back(cb_hdr, n))) poll_x();
            uint32_t wp = get_write_ptr(cb), hp = 0;
            const uint32_t we = get_local_cb_interface(cb).fifo_limit, ws = get_local_cb_interface(cb).fifo_size;
            if constexpr (TP == 8) hp = get_write_ptr(cb_hdr);
            for (uint32_t i = 0; i < n; ++i, wp += PB) {
                if (wp >= we) wp -= ws;
#ifndef NO_DRAM
                uint64_t a;
                if (TP == 4 && base + rot - pre_first < pre_n) a = get_noc_addr(pre_addr + (base + rot - pre_first) * PB);
                else a = sw.get_noc_addr(base + rot);
                noc_async_read(a, wp, PB);
                if constexpr (TP == 8) {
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
                if constexpr (TP == 8) cb_push_back(cb_hdr, 1);
            }
            poll_x();
            b += n;
        }
    };
    uint32_t l = u0 / NT, col = u0 % NT, slot = phys(l);
    auto load_x = [&]() {
        if constexpr (OWNX) {
            cb_reserve_back(cb_x, KT);
            const uint32_t wp = get_write_ptr(cb_x);
            for (uint32_t k = 0; k < KT; ++k) noc_async_read(sx.get_noc_addr(slot * KT + k), wp + k * XB, XB);
            noc_async_read_barrier();
            cb_push_back(cb_x, KT);
        }
    };
    if (nu) load_x();
    for (uint32_t u = 0; u < nu; ++u) {
        if (slot >= S8) stream.template operator()<4, 1>(sw8, (slot - S8) * NT + col, cb_w8);
        else if constexpr (S8 > 0) stream.template operator()<8, ROT>(sw, ids[slot] * NT + col, cb_w4);
        if (++col == NT) {
            col = 0; slot = phys(++l);
            if (u + 1 < nu) load_x();
        }
    }
    while (got < CHUNKS) poll_x();
    noc_async_write_barrier();
    for (uint32_t g = 0; g < NS; ++g) *sem[g] = 0;                                           // ready for the next run of this (cached, traced) program
}
