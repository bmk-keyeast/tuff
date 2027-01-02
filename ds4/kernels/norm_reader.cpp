// RMS norm, worker (engine/hc_ops.py: Norm): inputs, weights, a tile whose column 0 is one; later the scales the root multicasts, spread over the width.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0), c_addr = get_arg_val<uint32_t>(1), w_addr = get_arg_val<uint32_t>(2), x0 = get_arg_val<uint32_t>(3), w0 = get_arg_val<uint32_t>(4), n = get_arg_val<uint32_t>(5), seg = get_arg_val<uint32_t>(6);
    constexpr uint32_t PRE = get_compile_time_arg_val(0), T = get_compile_time_arg_val(1);
    constexpr auto ax = TensorAccessorArgs<2>();
    constexpr auto ac = TensorAccessorArgs<ax.next_compile_time_args_offset()>();
    constexpr auto aw = TensorAccessorArgs<ac.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(ax, x_addr); const auto sc = TensorAccessor(ac, c_addr); const auto sw = TensorAccessor(aw, w_addr);
    constexpr uint32_t XB = PRE ? 2048 : 1024;                // with PRE all 32 rows of H enter the product
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    cb_reserve_back(1, n); cb_reserve_back(2, n);
    const uint32_t x = get_write_ptr(1), w = get_write_ptr(2);
    if constexpr (PRE) noc_async_read(sc.get_noc_addr(0), get_write_ptr(0), 1024);
    for (uint32_t i = 0; i < n; ++i) noc_async_read(sx.get_noc_addr(x0 + i), x + i * XB, XB);
    for (uint32_t i = 0; i < n; ++i) noc_async_read(sw.get_noc_addr(w0 + i), w + i * 2048, 2048);
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    for (uint32_t i = 0; i < 512; ++i) o[i] = 0;              // bf16: words of two columns
    for (uint32_t r = 0; r < 16; ++r) { o[r * 8] = 0x3F80; o[256 + r * 8] = 0x3F80; }
    cb_push_back(4, 1);
    noc_async_read_barrier();
    if constexpr (PRE) cb_push_back(0, 1);
    cb_push_back(1, n); cb_push_back(2, n);
    cb_reserve_back(3, 1);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
    for (uint32_t i = T * 16; i < 256; ++i) { s[i] = 0; s[256 + i] = 0; }          // rows without a token: zero
    noc_semaphore_wait(sem, 1); *sem = 0;
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* v = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_write_ptr(6)) + seg * 16;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t f = v[t];
        for (uint32_t i = 0; i < 16; ++i) { s[t * 16 + i] = f; s[256 + t * 16 + i] = f; }
    }
    cb_push_back(3, 1);
}
