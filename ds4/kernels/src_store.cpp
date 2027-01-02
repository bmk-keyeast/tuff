// Appends one token group to the compressed KV cache (row-major page) and to the index keys (one row of 4 tiles), row pos / RATIO. While the
// group is still filling the row is written too: no reader sees it before (pos + 1) / RATIO has passed it, and the next step overwrites it.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t RATIO = get_compile_time_arg_val(0);
    constexpr auto a0 = TensorAccessorArgs<1>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    const auto spos = TensorAccessor(a0, get_arg_val<uint32_t>(0)); const auto slat = TensorAccessor(a1, get_arg_val<uint32_t>(1));   // latent, 16 tiles
    const auto stail = TensorAccessor(a2, get_arg_val<uint32_t>(2)); const auto skey = TensorAccessor(a3, get_arg_val<uint32_t>(3));  // its rotated last 4; key, 4
    const auto scache = TensorAccessor(a4, get_arg_val<uint32_t>(4)); const auto skeys = TensorAccessor(a5, get_arg_val<uint32_t>(5));
    const uint32_t buf = get_write_ptr(0), row = buf + 64, key = row + 1024;
    noc_async_read(spos.get_noc_addr(0), buf, 32);
    auto row0 = [](uint64_t tile, uint32_t to) { noc_async_read(tile, to, 32); noc_async_read(tile + 512, to + 32, 32); };            // row 0 of faces 0 and 1
    for (uint32_t t = 0; t < 12; ++t) row0(slat.get_noc_addr(t), row + 64 * t);
    for (uint32_t t = 0; t < 4; ++t) { row0(stail.get_noc_addr(t), row + 64 * (12 + t)); row0(skey.get_noc_addr(t), key + 64 * t); }
    noc_async_read_barrier(); invalidate_l1_cache();
    const uint32_t r = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf) / RATIO, e = r % 32, off = e / 16 * 1024 + e % 16 * 32;
    noc_async_write(row, scache.get_noc_addr(r), 1024);
    for (uint32_t t = 0; t < 4; ++t) {
        const uint64_t d = skeys.get_noc_addr(r / 32 * 4 + t) + off;
        noc_async_write(key + 64 * t, d, 32); noc_async_write(key + 64 * t + 32, d + 512, 32);
    }
    noc_async_write_barrier();
}
