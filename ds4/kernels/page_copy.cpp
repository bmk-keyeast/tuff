// Copies pages [first, first + n) of one interleaved tensor to pages dst0 + ... of another with the same page size (an expert from the staging
// tensor into its slot of the pool).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0), dst = get_arg_val<uint32_t>(1), first = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(3), dst0 = get_arg_val<uint32_t>(4);
    constexpr uint32_t PAGE = get_compile_time_arg_val(0), BATCH = get_compile_time_arg_val(1);
    constexpr auto ta = TensorAccessorArgs<2>();
    constexpr auto tb = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    const auto a = TensorAccessor(ta, src);
    const auto b = TensorAccessor(tb, dst);
    const uint32_t buf = get_write_ptr(0);
    for (uint32_t i = 0; i < n; i += BATCH) {
        const uint32_t m = n - i < BATCH ? n - i : BATCH;
        for (uint32_t k = 0; k < m; ++k) noc_async_read(a.get_noc_addr(first + i + k), buf + k * PAGE, PAGE);
        noc_async_read_barrier();
        for (uint32_t k = 0; k < m; ++k) noc_async_write(buf + k * PAGE, b.get_noc_addr(dst0 + first + i + k), PAGE);
        noc_async_write_barrier();
    }
}
