// Far core (token t, head block b, part c) of the sparse attention: reads its 16 heads' q and ROWS = 32 ST rows of the compressed KV
// cache (row-major bf16 pages of 1 KB in DRAM, rotated when they were stored) picked by the index list; 0xFFFFFFFF = no row.
#include "attn_common.h"
void kernel_main() {
    constexpr uint32_t ST = get_compile_time_arg_val(0), KT = get_compile_time_arg_val(1), RT = get_compile_time_arg_val(2), LIST = get_compile_time_arg_val(3);
    const uint32_t a_q = get_arg_val<uint32_t>(0), a_tab = get_arg_val<uint32_t>(1), a_pos = get_arg_val<uint32_t>(2), a_idx = get_arg_val<uint32_t>(3), a_far = get_arg_val<uint32_t>(4);
    const uint32_t t = get_arg_val<uint32_t>(5), b = get_arg_val<uint32_t>(6), c = get_arg_val<uint32_t>(7);
    constexpr auto c0 = TensorAccessorArgs<4>();
    constexpr auto c1 = TensorAccessorArgs<c0.next_compile_time_args_offset()>();
    constexpr auto c2 = TensorAccessorArgs<c1.next_compile_time_args_offset()>();
    constexpr auto c3 = TensorAccessorArgs<c2.next_compile_time_args_offset()>();
    constexpr auto c4 = TensorAccessorArgs<c3.next_compile_time_args_offset()>();
    const auto sq = TensorAccessor(c0, a_q);
    const auto st = TensorAccessor(c1, a_tab);
    const auto sp = TensorAccessor(c2, a_pos);
    const auto si = TensorAccessor(c3, a_idx);
    const auto sf = TensorAccessor(c4, a_far);
    constexpr uint32_t cb_q = 0, cb_r = 1, cb_m = 3, cb_scr = 6, cb_sel = 11, cb_rm = 15, HALF = 1024, ROWS = 32 * ST;
    const uint32_t scr = get_write_ptr(cb_scr), list = get_write_ptr(7), rb = get_write_ptr(cb_r), mb = get_write_ptr(cb_m), qb = get_write_ptr(cb_q), rm = get_write_ptr(cb_rm);
    noc_async_read(sp.get_noc_addr(0), scr, 32);
    noc_async_read(si.get_noc_addr(t), list, LIST);                  // one page per token
    const uint32_t row = t * 2 + b / 2, half = (b & 1) * HALF;
    for (uint32_t k = 0; k < KT; ++k) noc_async_read(sq.get_noc_addr(row * KT + k, half), qb + k * HALF, HALF);
    zero(rb, (1 + 2 * RT) * 2048);
    zero(mb, ST * 2048);
    zero(get_write_ptr(cb_sel), HALF);
    noc_async_read_barrier();
    cb_push_back(cb_q, KT);
    invalidate_l1_cache();
    const uint32_t p = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr) + t;
    noc_async_read(st.get_noc_addr(p), scr + 64, RT * 128);
    const volatile tt_l1_ptr uint32_t* id = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(list) + c * ROWS;
    for (uint32_t i = 0; i < ROWS; ++i) {
        const uint32_t r = id[i];
        if (r == 0xFFFFFFFF) {
            zero(rm + i * 1024, 1024);
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mb)[(i / 32) * 1024 + (i % 32) * 16 + (i % 32 >= 16 ? 256 : 0)] = 0xF149;     // -1e30
        } else {
            noc_async_read(sf.get_noc_addr(r), rm + i * 1024, 1024);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_rm, ST * KT);
    invalidate_l1_cache();
    rotation_tiles<RT>(rb, scr + 64);
    cb_push_back(cb_r, 1 + 2 * RT);
    volatile tt_l1_ptr uint16_t* one = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_sel));
    for (uint32_t i = 0; i < 16; ++i) one[i * 16] = 0x3F80;
    cb_push_back(cb_m, ST); cb_push_back(cb_sel, 1);
}
