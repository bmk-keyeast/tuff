// RMS norm, root: the workers' sums (one row per worker in tiles that were zeroed once; rows nobody writes stay zero) -> compute -> the scales, one
// 64-byte row per segment, multicast to the workers' rectangle (the root is not in it).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t g = get_arg_val<uint32_t>(0), x0 = get_arg_val<uint32_t>(1), y0 = get_arg_val<uint32_t>(2), x1 = get_arg_val<uint32_t>(3), y1 = get_arg_val<uint32_t>(4);
    constexpr uint32_t NW = get_compile_time_arg_val(0), NG = get_compile_time_arg_val(1), NS = get_compile_time_arg_val(2), T = get_compile_time_arg_val(3);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(8));
    for (uint32_t i = 0; i < 256; ++i) o[i] = 0;              // a bf16 half tile whose row 0 is one
    for (uint32_t i = 0; i < 8; ++i) { o[i] = 0x3F803F80; o[128 + i] = 0x3F803F80; }
    cb_push_back(8, 1);
    noc_semaphore_wait(sem, NW); *sem = 0;
    cb_reserve_back(9, NG * NS);
    noc_async_read(get_noc_addr(g), get_write_ptr(9), NG * NS * 4096);
    noc_async_read_barrier();
    cb_push_back(9, NG * NS);
    cb_wait_front(10, NS); invalidate_l1_cache();
    const uint32_t out = get_write_ptr(6), s1 = get_semaphore(1);
    for (uint32_t s = 0; s < NS; ++s)
        for (uint32_t t = 0; t < T; ++t)
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out)[s * 16 + t] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(10))[s * 512 + t];
    noc_async_write_multicast(out, get_noc_multicast_addr(x0, y0, x1, y1, out), NS * 64, NW);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s1) = 1;
    noc_semaphore_set_multicast(s1, get_noc_multicast_addr(x0, y0, x1, y1, s1), NW);
    noc_async_write_barrier();
    cb_pop_front(10, NS);
}
