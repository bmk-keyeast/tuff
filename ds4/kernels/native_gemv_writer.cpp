// Writer of the native-format GEMV. (1) FP4 slots: drops the real bfp8 exponents over the ones the packer wrote for the
// unscaled values: 64 bytes per tile, a local NoC write; cb_raw (packer -> here) and cb_dec (here -> matmul) are the same L1.
// (2) sends each finished output tile to its page. DIAG (grouped matrix, x row g = group g's input): slot g keeps only row
// g of its tile and stores it as row 0.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), u0 = get_arg_val<uint32_t>(1), nu = get_arg_val<uint32_t>(2);
    constexpr uint32_t KT = get_compile_time_arg_val(0), NT = get_compile_time_arg_val(1), S8 = get_compile_time_arg_val(2), DIAG = get_compile_time_arg_val(3);
    constexpr uint32_t cb_hdr = 2, cb_raw = 4, cb_dec = 5, cb_out = 16, cb_zero = 6, KB = KT / 8;
    constexpr auto ao = TensorAccessorArgs<4>();
    const auto so = TensorAccessor(ao, out_addr);
    const uint32_t tb = 1088, ob = get_tile_size(cb_out);
    const uint32_t zeros = get_write_ptr(cb_zero);
    for (uint32_t i = 0; i < ob / 4; ++i) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zeros)[i] = 0;
    for (uint32_t u = 0; u < nu; ++u) {
        if (u0 + u < S8 * NT) {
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
        const uint64_t oa = so.get_noc_addr(u0 + u);
        const uint32_t o = get_read_ptr(cb_out);
        if constexpr (DIAG) {
            invalidate_l1_cache();
            const uint32_t g = (u0 + u) / NT;
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o);
            for (uint32_t f = 0; f < 256; f += 128) {
                for (uint32_t i = 0; i < 8; ++i) t[f + i] = t[f + 8 * g + i];
                for (uint32_t i = 8; i < 8 * DIAG; ++i) t[f + i] = 0;
            }
        }
        noc_async_write(o, oa, ob);                             // rows 0..15
        noc_async_write(zeros, oa + ob, ob);                    // rows 16..31 are not computed: zero
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
