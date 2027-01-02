// Writer of the native-format GEMV. (1) FP4 slots: drops the real bfp8 exponents over the ones the packer wrote for the
// unscaled values: 64 bytes per tile, a local NoC write; cb_raw (packer -> here) and cb_dec (here -> matmul) are the same L1.
// (2) sends each finished output tile to its page. HEADS > 0: the output row of token t is cut into heads of HEADS tiles, head
// h going to row h % 32 of tile row t * (heads / 32) + h / 32. ZERO: slots that were skipped get zero tiles.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), core = get_arg_val<uint32_t>(1), ncores = get_arg_val<uint32_t>(2);
    constexpr uint32_t KT = get_compile_time_arg_val(0), NT = get_compile_time_arg_val(1), S8 = get_compile_time_arg_val(2), HEADS = get_compile_time_arg_val(3), TOK = get_compile_time_arg_val(4), ZERO = get_compile_time_arg_val(5);
    constexpr uint32_t cb_hdr = 2, cb_raw = 4, cb_dec = 5, cb_out = 16, cb_zero = 6, KB = KT / 8;
    constexpr auto ao = TensorAccessorArgs<6>();
    const auto so = TensorAccessor(ao, out_addr);
    const uint32_t tb = 1088, ob = get_tile_size(cb_out);
    const uint32_t zeros = get_write_ptr(cb_zero);
    for (uint32_t i = 0; i < ob / 4; ++i) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zeros)[i] = 0;
    cb_wait_front(9, 1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(9));
    const uint32_t u0 = plan[0], nu = plan[1], used = plan[2];
    cb_pop_front(9, 1);
#ifdef PARTS                                             // the partial sums of one output tile meet on the core of its part 0
    if (nu) {
        const uint32_t part = core % PARTS;
        constexpr uint32_t PT = 2048;                    // 16 x 32 fp32
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        if (part) {
            const uint32_t c0 = core - part, x = get_arg_val<uint32_t>(4 + c0 % GRID_X), y = get_arg_val<uint32_t>(3) + c0 / GRID_X;
            cb_wait_front(11, 1);
            noc_async_write(get_read_ptr(11), get_noc_addr(x, y, get_write_ptr(10) + (part - 1) * PT), PT);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(1)), 1);
            noc_async_atomic_barrier();
            cb_pop_front(11, 1);
            return;
        }
        cb_reserve_back(10, PARTS - 1);
        noc_semaphore_wait(sem, PARTS - 1); *sem = 0;
        cb_push_back(10, PARTS - 1);
    }
#endif
    for (uint32_t u = 0; u < nu; ++u) {
        const uint32_t page = u0 + u < used * NT ? u0 + u : u0 + u + (S8 - used) * NT;
        if (page < S8 * NT) {
        uint32_t t = get_read_ptr(cb_raw);
        for (uint32_t b = 0; b < KB; ++b) {
            cb_wait_front(cb_raw, 8 * (b + 1));
            cb_wait_front(cb_hdr, 1);
            uint32_t h = get_read_ptr(cb_hdr);
#ifndef NO_PATCH
            for (uint32_t i = 0; i < 8; ++i, h += 64, t += tb) noc_async_write(h, get_noc_addr(t), 64);
            noc_async_write_barrier();
#endif
            cb_pop_front(cb_hdr, 1);
            cb_push_back(cb_dec, 8);
        }
        cb_reserve_back(cb_dec, 2 * KT);      // the matmul is done with this unit
        cb_pop_front(cb_raw, KT);
        }
        cb_wait_front(cb_out, 1);
        const uint32_t o = get_read_ptr(cb_out);
        if constexpr (HEADS > 0) {
            const uint32_t h = page / HEADS, k = page % HEADS, r = h % 32, off = (r < 16 ? r : r + 16) * 32;
            for (uint32_t t = 0; t < TOK; ++t) {
                const uint64_t d = so.get_noc_addr((t * (NT / HEADS / 32) + h / 32) * HEADS + k, off);
                noc_async_write(o + t * 32, d, 32);
                noc_async_write(o + t * 32 + 512, d + 512, 32);
            }
        } else {
            const uint64_t oa = so.get_noc_addr(page);
            noc_async_write(o, oa, ob);                             // rows 0..15
            noc_async_write(zeros, oa + ob, ob);                    // rows 16..31 are not computed: zero
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    if constexpr (ZERO) {
        for (uint32_t p = used * NT + core; p < S8 * NT; p += ncores) {
            noc_async_write(zeros, so.get_noc_addr(p), ob);
            noc_async_write(zeros, so.get_noc_addr(p, ob), ob);
        }
    }
    noc_async_write_barrier();
}
