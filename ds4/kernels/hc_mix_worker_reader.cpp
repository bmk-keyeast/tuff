// HC coefficients, worker w of 32: its 20 tiles of the flattened stream (stream i = u / DT, width tile k = u % DT), row t of a
// tile = token t (row 4 t + i of H), and the matching 20 tiles of fn^T.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t h_addr = get_arg_val<uint32_t>(0), fn_addr = get_arg_val<uint32_t>(1), w = get_arg_val<uint32_t>(2);
    constexpr uint32_t T = get_compile_time_arg_val(0), DT = get_compile_time_arg_val(1), N = get_compile_time_arg_val(2);
    constexpr auto ah = TensorAccessorArgs<3>();
    constexpr auto af = TensorAccessorArgs<ah.next_compile_time_args_offset()>();
    const auto sh = TensorAccessor(ah, h_addr);
    const auto sf = TensorAccessor(af, fn_addr);
    cb_reserve_back(0, N); cb_reserve_back(1, N);
    uint32_t x = get_write_ptr(0), f = get_write_ptr(1);
    for (uint32_t j = 0; j < N; ++j, x += 2048, f += 4096) {
        const uint32_t u = w * N + j;
        noc_async_read(sf.get_noc_addr(u), f, 4096);
        const uint64_t h = sh.get_noc_addr(u % DT);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t r = 4 * t + u / DT, off = (r < 16 ? r : r + 16) * 32;
            noc_async_read(h + off, x + t * 32, 32);
            noc_async_read(h + off + 512, x + 512 + t * 32, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(0, N); cb_push_back(1, N);
}
