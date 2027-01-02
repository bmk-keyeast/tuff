// src_rope.cpp for T tokens: one 128 x 128 rotation matrix per token in each of two standing tensors [T, 128, 128]. Rq[t] rotates to position pos + t,
// Rk[t] to the first token of the group that pos + t completes. table page p: cos0 sin0 cos1 sin1 .. (bf16).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t RATIO = get_compile_time_arg_val(0), T = get_compile_time_arg_val(1), TILE = 2048;
    constexpr auto ap = TensorAccessorArgs<2>();
    constexpr auto at = TensorAccessorArgs<ap.next_compile_time_args_offset()>();
    constexpr auto ar = TensorAccessorArgs<at.next_compile_time_args_offset()>();
    const auto sp = TensorAccessor(ap, get_arg_val<uint32_t>(0)); const auto st = TensorAccessor(at, get_arg_val<uint32_t>(1));
    const uint32_t buf = get_write_ptr(0), til = buf + 256;             // 256 B: position, table page; then two tiles
    noc_async_read(sp.get_noc_addr(0), buf, 32); noc_async_read_barrier(); invalidate_l1_cache();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    volatile tt_l1_ptr uint16_t* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(til);
    for (uint32_t i = 0; i < 2 * 1024; ++i) t[i] = 0;
    for (uint32_t m = 0; m < 2 * T; ++m) {
        const auto sr = TensorAccessor(ar, get_arg_val<uint32_t>(2 + m % 2));
        const uint32_t q = pos + m / 2, p = m % 2 == 0 ? q : (q + 1 >= RATIO ? q + 1 - RATIO : 0);
        noc_async_read(st.get_noc_addr(p), buf + 64, 128); noc_async_read_barrier(); invalidate_l1_cache();
        volatile tt_l1_ptr uint16_t* cs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf + 64);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint16_t c = cs[2 * i], s = cs[2 * i + 1];
            const uint32_t e = 2 * i % 32, f = e / 16 * 3 * 256 + e % 16 * 17;    // (e, e) lies in face 0 or 3
            volatile tt_l1_ptr uint16_t* d = t + i / 16 * 1024 + f;
            d[0] = c; d[1] = s; d[16] = s ^ 0x8000; d[17] = c;
        }
        for (uint32_t k = 0; k < 2; ++k) noc_async_write(til + k * TILE, sr.get_noc_addr(m / 2 * 16 + 10 + 5 * k), TILE);   // tiles (2, 2) and (3, 3)
        noc_async_write_barrier();
    }
}
