// Expert activation, reader: for output tiles u0 .. u0 + n of [slot][column] the rows 0..15 of the w1 and the w3 tile; and for every slot
// touched its weight column, spread over the tile's width.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t h_addr = get_arg_val<uint32_t>(0), w_addr = get_arg_val<uint32_t>(1), u0 = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(3);
    constexpr uint32_t NT = get_compile_time_arg_val(0), B = 4;
    constexpr auto ah = TensorAccessorArgs<1>();
    constexpr auto aw = TensorAccessorArgs<ah.next_compile_time_args_offset()>();
    const auto sh = TensorAccessor(ah, h_addr); const auto sw = TensorAccessor(aw, w_addr);
    const uint32_t s0 = u0 / NT, s1 = (u0 + n - 1) / NT, tmp = get_write_ptr(2);
    for (uint32_t s = s0; s <= s1; ++s) noc_async_read(sw.get_noc_addr(s), tmp + (s - s0) * 512, 512);
    bool first = true;
    for (uint32_t i = 0; i < n;) {
        const uint32_t m = n - i < B ? n - i : B;
        cb_reserve_back(0, 2 * B);
        const uint32_t a = get_write_ptr(0);
        for (uint32_t j = 0; j < m; ++j) {
            const uint32_t s = (u0 + i + j) / NT, c = (u0 + i + j) % NT;
            noc_async_read(sh.get_noc_addr(2 * s * NT + c), a + 2048 * j, 1024);
            noc_async_read(sh.get_noc_addr((2 * s + 1) * NT + c), a + 2048 * j + 1024, 1024);
        }
        noc_async_read_barrier();
        cb_push_back(0, 2 * B);                                // always whole batches: the ring never splits one
        if (first) {
            first = false; invalidate_l1_cache();
            cb_reserve_back(1, s1 - s0 + 1);
            volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
            for (uint32_t s = s0; s <= s1; ++s, o += 256) {
                const volatile tt_l1_ptr uint16_t* w = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(tmp + (s - s0) * 512);
                for (uint32_t r = 0; r < 16; ++r) {
                    const uint32_t v = w[r * 16] * 0x10001u;
                    for (uint32_t k = 0; k < 8; ++k) { o[r * 8 + k] = v; o[128 + r * 8 + k] = v; }
                }
            }
            cb_push_back(1, s1 - s0 + 1);
        }
        i += m;
    }
}
