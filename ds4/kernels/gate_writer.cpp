// Gate, worker c: feeds x (rows 0..15 of each tile) on the second NoC; then the K best of its 32 experts for every token row, in IEEE order
// (ties: the lower expert number first), as {key, expert, score} to the root.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0), c = get_arg_val<uint32_t>(1), rx = get_arg_val<uint32_t>(2), ry = get_arg_val<uint32_t>(3);
    constexpr uint32_t KT = get_compile_time_arg_val(0), T = get_compile_time_arg_val(1), K = get_compile_time_arg_val(2), B = 8, LB = (T * K * 12 + 15) / 16 * 16;     // list size: NoC writes keep the address mod 16
    constexpr auto ax = TensorAccessorArgs<3>();
    const auto sx = TensorAccessor(ax, x_addr);
    // small batches: the product starts at once. (Sharing x among the workers by multicast: 45 us instead of 31, the product then waits for all of x.)
    for (uint32_t k = 0; k < KT; k += B) {
        cb_reserve_back(0, B);
        const uint32_t p = get_write_ptr(0);
        for (uint32_t i = 0; i < B; ++i) noc_async_read(sx.get_noc_addr(k + i), p + i * 1024, 1024);
        noc_async_read_barrier();
        cb_push_back(0, B);
    }
    cb_wait_front(16, 2); invalidate_l1_cache();
    const uint32_t s = get_read_ptr(16), b = s + 2048, out = get_write_ptr(3), dst = get_write_ptr(4) + c * LB;      // CB 4: the same address on every core
    volatile tt_l1_ptr int32_t* o = reinterpret_cast<volatile tt_l1_ptr int32_t*>(out);
    for (uint32_t t = 0; t < T; ++t) {
        int32_t top[K]; uint32_t at[K];
        for (uint32_t k = 0; k < K; ++k) { top[k] = INT32_MIN; at[k] = 0; }
        for (uint32_t e = 0; e < 32; ++e) {
            const uint32_t off = (e < 16 ? 0 : 1024) + t * 64 + (e & 15) * 4;
            int32_t v = *reinterpret_cast<const volatile tt_l1_ptr int32_t*>(b + off);
            if (v < 0) v ^= 0x7FFFFFFF;
            if (v <= top[K - 1]) continue;
            uint32_t k = K - 1;
            for (; k > 0 && top[k - 1] < v; --k) { top[k] = top[k - 1]; at[k] = at[k - 1]; }
            top[k] = v; at[k] = e;
        }
        for (uint32_t k = 0; k < K; ++k) {
            *o++ = top[k]; *o++ = c * 32 + at[k];
            *o++ = *reinterpret_cast<const volatile tt_l1_ptr int32_t*>(s + (at[k] < 16 ? 0 : 1024) + t * 64 + (at[k] & 15) * 4);
        }
    }
    cb_pop_front(16, 2);
    noc_async_write(out, get_noc_addr(rx, ry, dst), T * K * 12);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
}
