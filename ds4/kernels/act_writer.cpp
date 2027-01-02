// Writes rows 0..15 of each output tile: the only rows W2's GEMV reads. Rows 16..31 of the tensor stay undefined.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0), u0 = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    constexpr auto ay = TensorAccessorArgs<0>();
    const auto sy = TensorAccessor(ay, y_addr);
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(16, 1);
        noc_async_write(get_read_ptr(16), sy.get_noc_addr(u0 + i), 1024);
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    }
    noc_async_write_barrier();
}
