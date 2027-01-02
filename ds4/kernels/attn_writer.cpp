// Window attention core (t, b), output side: token t's rotated KV row into the ring (b = 0), then the 16 heads' outputs into
// the grouped-projection input [1, G, 32, ..]: head h -> group h / HG, tiles (h % HG) KT .., row t.
#include "attn_common.h"
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), NS = get_compile_time_arg_val(1), KT = get_compile_time_arg_val(2), HG = get_compile_time_arg_val(3);
    const uint32_t a_ring = get_arg_val<uint32_t>(0), a_out = get_arg_val<uint32_t>(1), a_pos = get_arg_val<uint32_t>(2);
    const uint32_t t = get_arg_val<uint32_t>(3), b = get_arg_val<uint32_t>(4), ncores = get_arg_val<uint32_t>(5);
    constexpr auto c0 = TensorAccessorArgs<4>();
    constexpr auto c1 = TensorAccessorArgs<c0.next_compile_time_args_offset()>();
    constexpr auto c2 = TensorAccessorArgs<c1.next_compile_time_args_offset()>();
    const auto sr = TensorAccessor(c0, a_ring);
    const auto so = TensorAccessor(c1, a_out);
    const auto sp = TensorAccessor(c2, a_pos);
    constexpr uint32_t cb_kvr = 16, cb_o = 17, cb_scr = 7;
    if (b == 0) {
        const uint32_t scr = get_write_ptr(cb_scr);
        noc_async_read(sp.get_noc_addr(0), scr, 32);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* pa = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr);
        const uint32_t slot = position(pa[0], pa[1], t) % NS, r = slot % 32, off = (r < 16 ? r : r + 16) * 32;
        cb_wait_front(cb_kvr, KT);
        const uint32_t s = get_read_ptr(cb_kvr) + t * 32;
#ifdef BLOCK
        const bool keep = t < BLOCK || t - BLOCK < pa[1];                // rejected main tokens leave no row
#else
        constexpr bool keep = true;
#endif
        for (uint32_t k = 0; keep && k < KT; ++k) {
            const uint64_t d = sr.get_noc_addr(slot / 32 * KT + k, off);
            noc_async_write(s + k * 1024, d, 32);
            noc_async_write(s + k * 1024 + 512, d + 512, 32);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_kvr, KT);
        for (uint32_t i = 0; i < ncores; ++i)
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(6 + 2 * i), get_arg_val<uint32_t>(7 + 2 * i), get_semaphore(0)), 1);
        noc_async_atomic_barrier();
    }
    for (uint32_t k = 0; k < KT; ++k) {
        cb_wait_front(cb_o, k + 1);
        const uint32_t s = get_read_ptr(cb_o) + k * 1024;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t h = b * 16 + i;
            const uint64_t d = so.get_noc_addr(h / HG * (HG * KT) + (h % HG) * KT + k, t * 32);
            noc_async_write(s + i * 32, d, 32);
            noc_async_write(s + i * 32 + 512, d + 512, 32);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_o, KT);
}
