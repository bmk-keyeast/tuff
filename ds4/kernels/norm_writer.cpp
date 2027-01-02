// RMS norm, worker: its sum of squares per token -> row g of the root's gather tiles; then the finished tiles (rows 16..31: zero).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0), y0 = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2), dst = get_arg_val<uint32_t>(3), rx = get_arg_val<uint32_t>(4), ry = get_arg_val<uint32_t>(5);
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr auto ay = TensorAccessorArgs<1>();
    const auto sy = TensorAccessor(ay, y_addr);
    const uint32_t z = get_write_ptr(7);
    for (uint32_t i = 0; i < 256; ++i) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z)[i] = 0;
    cb_wait_front(26, 1); invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(26));
    for (uint32_t t = 1; t < T; ++t) s[t] = s[t * 16];        // column 0 -> one row
    noc_async_write(get_read_ptr(26), get_noc_addr(rx, ry, dst), (T * 4 + 15) / 16 * 16);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
    cb_pop_front(26, 1);
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(16, 1);
        noc_async_write(get_read_ptr(16), sy.get_noc_addr(y0 + i), 1024);
        noc_async_write(z, sy.get_noc_addr(y0 + i, 1024), 1024);
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
