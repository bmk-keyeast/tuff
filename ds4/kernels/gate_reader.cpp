// Gate, worker c: streams column c of the router weights [KT x NE tiles, bf16, DRAM], then the bias tile.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t w_addr = get_arg_val<uint32_t>(0), b_addr = get_arg_val<uint32_t>(1), c = get_arg_val<uint32_t>(2);
    constexpr uint32_t KT = get_compile_time_arg_val(0), NE = get_compile_time_arg_val(1), B = 16;
    constexpr auto aw = TensorAccessorArgs<2>();
    constexpr auto ab = TensorAccessorArgs<aw.next_compile_time_args_offset()>();
    const auto sw = TensorAccessor(aw, w_addr); const auto sb = TensorAccessor(ab, b_addr);
    cb_reserve_back(2, 1);
    noc_async_read(sb.get_noc_addr(c), get_write_ptr(2), 4096);
    for (uint32_t k = 0; k < KT; k += B) {
        cb_reserve_back(1, B);
        const uint32_t p = get_write_ptr(1);
        for (uint32_t i = 0; i < B; ++i) noc_async_read(sw.get_noc_addr((k + i) * NE + c), p + i * 2048, 2048);
        noc_async_read_barrier();
        if (k == 0) cb_push_back(2, 1);
        cb_push_back(1, B);
    }
}
