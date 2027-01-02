// HC coefficients, worker w: sends its partial sums of token t to row w of the root core's tile P[t]: columns 0..23 the
// mixes, column 24 the sum of squares.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t w = get_arg_val<uint32_t>(0), rx = get_arg_val<uint32_t>(1), ry = get_arg_val<uint32_t>(2);
    constexpr uint32_t T = get_compile_time_arg_val(0);
    const uint32_t root = get_write_ptr(3);              // same CB, same address on every core
    const uint32_t off = (w < 16 ? w : w + 16) * 64;
    cb_wait_front(2, 2);
    invalidate_l1_cache();
    const uint32_t m = get_read_ptr(2);
    volatile tt_l1_ptr uint32_t* mi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(m);
    for (uint32_t t = 0; t < T; ++t) mi[256 + t * 16 + 8] = mi[1024 + t * 16 + t];
    for (uint32_t t = 0; t < T; ++t) {
        noc_async_write(m + t * 64, get_noc_addr(rx, ry, root + t * 4096 + off), 64);
        noc_async_write(m + 1024 + t * 64, get_noc_addr(rx, ry, root + t * 4096 + off + 1024), 64);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
    cb_pop_front(2, 2);
}
