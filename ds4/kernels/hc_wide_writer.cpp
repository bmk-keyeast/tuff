#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0), k0 = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    constexpr auto ay = TensorAccessorArgs<0>();
    const auto sy = TensorAccessor(ay, y_addr);
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(16, 1);
        noc_async_write(get_read_ptr(16), sy.get_noc_addr(k0 + i), 2048);
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    }
    noc_async_write_barrier();
}
