// A program that stays on the card (S61), worker: wait for round r's flag, (the work would be here), write this core's piece of the output to the root and say so.
#include "api/dataflow/dataflow_api.h"
constexpr uint32_t ROUNDS = get_compile_time_arg_val(0), PIECE = get_compile_time_arg_val(1), LIMIT = get_compile_time_arg_val(2);
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
void kernel_main() {
    const uint32_t buf = get_arg_val<uint32_t>(0), rx = get_arg_val<uint32_t>(1), ry = get_arg_val<uint32_t>(2), i = get_arg_val<uint32_t>(3);
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint64_t to = get_noc_addr(rx, ry, buf + 16384 + i * PIECE), done = get_noc_addr(rx, ry, get_semaphore(0));
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        const uint32_t t = now();
        do { invalidate_l1_cache(); } while (*go < r + 1 && now() - t < LIMIT);
        if (*go < r + 1) break;
        noc_async_write(buf, to, PIECE);
        noc_async_write_barrier();
        noc_semaphore_inc(done, 1);
    }
    noc_async_atomic_barrier();
}
