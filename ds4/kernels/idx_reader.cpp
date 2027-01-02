// Indexer worker, input side: q [T, 32 heads, 128] and the head weights [T, 32], then this core's run of key tiles [rows / 32, 4] from DRAM.
// The number of keys follows from the position (rows = (p + 1) / RATIO), and so does the split over the cores.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), RATIO = get_compile_time_arg_val(1), DT = get_compile_time_arg_val(2), W = get_compile_time_arg_val(3);
    const uint32_t a_q = get_arg_val<uint32_t>(0), a_w = get_arg_val<uint32_t>(1), a_k = get_arg_val<uint32_t>(2), a_pos = get_arg_val<uint32_t>(3), core = get_arg_val<uint32_t>(4);
    constexpr auto c0 = TensorAccessorArgs<4>();
    constexpr auto c1 = TensorAccessorArgs<c0.next_compile_time_args_offset()>();
    constexpr auto c2 = TensorAccessorArgs<c1.next_compile_time_args_offset()>();
    constexpr auto c3 = TensorAccessorArgs<c2.next_compile_time_args_offset()>();
    const auto sq = TensorAccessor(c0, a_q);
    const auto sw = TensorAccessor(c1, a_w);
    const auto sk = TensorAccessor(c2, a_k);
    const auto sp = TensorAccessor(c3, a_pos);
    constexpr uint32_t cb_q = 0, cb_w = 1, cb_k = 2, TB = 2048;
    const uint32_t scr = get_write_ptr(4);
    noc_async_read(sp.get_noc_addr(0), scr, 32);
    for (uint32_t i = 0; i < T * DT; ++i) noc_async_read(sq.get_noc_addr(i), get_write_ptr(cb_q) + i * TB, TB);
    for (uint32_t i = 0; i < T; ++i) noc_async_read(sw.get_noc_addr(i), get_write_ptr(cb_w) + i * TB, TB);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr), cols = ((p + T) / RATIO + 31) / 32;
    const uint32_t q = cols / W, r = cols % W, n = q + (core < r), first = core * q + (core < r ? core : r);
    volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
    plan[0] = first; plan[1] = n; plan[2] = p;
    cb_push_back(5, 1);
    volatile tt_l1_ptr uint32_t* plan2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    plan2[0] = n;
    cb_push_back(6, 1);
    cb_push_back(cb_q, T * DT); cb_push_back(cb_w, T);
    for (uint32_t c = 0; c < n; ++c) {
        cb_reserve_back(cb_k, DT);
        const uint32_t wp = get_write_ptr(cb_k);
        for (uint32_t i = 0; i < DT; ++i) noc_async_read(sk.get_noc_addr((first + c) * DT + i), wp + i * TB, TB);
        if (!(c & 1) && c + 1 < n) {                                 // two columns per barrier when there is room
            cb_reserve_back(cb_k, 2 * DT);
            ++c;
            uint32_t w2 = wp + DT * TB;
            if (w2 >= get_local_cb_interface(cb_k).fifo_limit) w2 -= get_local_cb_interface(cb_k).fifo_size;
            for (uint32_t i = 0; i < DT; ++i) noc_async_read(sk.get_noc_addr((first + c) * DT + i), w2 + i * TB, TB);
            noc_async_read_barrier();
            cb_push_back(cb_k, DT); cb_push_back(cb_k, DT);
        } else {
            noc_async_read_barrier();
            cb_push_back(cb_k, DT);
        }
    }
}
