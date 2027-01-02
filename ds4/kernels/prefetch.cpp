// Prefetch: copy pages lo..hi-1 of this core's share of an FP8 matrix (4 KB pages, native_gemv_reader.cpp's split over all cores)
// from DRAM into this core's own L1, while another op runs on other cores. Same arguments for every core: one multicast to launch.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t w_addr = get_common_arg_val<uint32_t>(0), dst = get_common_arg_val<uint32_t>(1), lo = get_common_arg_val<uint32_t>(2), hi = get_common_arg_val<uint32_t>(3);
    constexpr uint32_t UNITS = get_compile_time_arg_val(0), KB = get_compile_time_arg_val(1), GX = get_compile_time_arg_val(2), NC = get_compile_time_arg_val(3);
    constexpr auto aw = TensorAccessorArgs<4>();
    const auto sw = TensorAccessor(aw, w_addr);
    constexpr uint32_t q = UNITS / NC, shorts = NC - UNITS % NC;
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    const uint32_t first = (core * q + (core > shorts ? core - shorts : 0)) * KB, have = (q + (core >= shorts)) * KB;
    for (uint32_t i = lo; i < hi && i < have; ++i) {
        noc_async_read(sw.get_noc_addr(first + i), dst + i * 4096, 4096);
        if ((i & 7) == 7) noc_async_read_barrier();
    }
    noc_async_read_barrier();
}
