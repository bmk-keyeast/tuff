// Far core, output side: its (max, sum) tile and its 16 unnormalized output tiles go into the hub core's rings (same L1 addresses on
// every core of the program), part c at place c.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t cb_or = 10, cb_ms = 12, cb_msf = 13, cb_orf = 14;
    const uint32_t c = get_arg_val<uint32_t>(0), hx = get_arg_val<uint32_t>(1), hy = get_arg_val<uint32_t>(2);
    cb_wait_front(cb_ms, 1);
    noc_async_write(get_read_ptr(cb_ms), get_noc_addr(hx, hy, get_write_ptr(cb_msf) + c * 2048), 2048);
    for (uint32_t k = 0; k < KT; k += 8) {
        cb_wait_front(cb_or, k + 8);
        noc_async_write(get_read_ptr(cb_or) + k * 2048, get_noc_addr(hx, hy, get_write_ptr(cb_orf) + (c * KT + k) * 2048), 8 * 2048);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(1)), 1);
    noc_async_atomic_barrier();
    cb_pop_front(cb_ms, 1); cb_pop_front(cb_or, KT);
}
