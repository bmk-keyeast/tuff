// y = A @ U (+ B @ (V_0 + .. + V_{TWO-1})) with A, B one 32x32 tile each and U, V, y one tile row of NT tiles: this core does tiles k0 .. k0 + n.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t c_addr = get_arg_val<uint32_t>(0), u_addr = get_arg_val<uint32_t>(1), v_addr = get_arg_val<uint32_t>(2);
    const uint32_t k0 = get_arg_val<uint32_t>(3), n = get_arg_val<uint32_t>(4);
    constexpr uint32_t PA = get_compile_time_arg_val(0), PB = get_compile_time_arg_val(1), TWO = get_compile_time_arg_val(2);
    constexpr auto ac = TensorAccessorArgs<3>();
    constexpr auto au = TensorAccessorArgs<ac.next_compile_time_args_offset()>();
    constexpr auto av = TensorAccessorArgs<au.next_compile_time_args_offset()>();
    const auto sc = TensorAccessor(ac, c_addr);
    const auto su = TensorAccessor(au, u_addr);
    const auto sv = TensorAccessor(av, v_addr);
    const uint32_t NT = get_arg_val<uint32_t>(5);
    cb_reserve_back(0, 1 + (TWO > 0));
    const uint32_t c = get_write_ptr(0);
    noc_async_read(sc.get_noc_addr(PA), c, 2048);
    if constexpr (TWO > 0) noc_async_read(sc.get_noc_addr(PB), c + 2048, 2048);
    for (uint32_t i = 0; i < n; ++i) {
        cb_reserve_back(1, 1 + TWO);
        const uint32_t w = get_write_ptr(1);
        noc_async_read(su.get_noc_addr(k0 + i), w, 2048);
        for (uint32_t s = 0; s < TWO; ++s) noc_async_read(sv.get_noc_addr(s * NT + k0 + i), w + (1 + s) * 2048, 2048);
        noc_async_read_barrier();
        if (i == 0) cb_push_back(0, 1 + (TWO > 0));
        cb_push_back(1, 1 + TWO);
    }
}
