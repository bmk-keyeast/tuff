// src_store.cpp for T tokens: row (pos + t) / RATIO of the compressed cache and of the index keys from token t. Two tokens of one group write the same row:
// only the later one does, its pair is the group. A group still filling is written too: no reader sees it, a later step overwrites it, as it does rejected drafts.
// latent: row t of 16 tiles; tail (its rotated last 4) and key: [T, 4 tiles], row 0 of tile row t.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t RATIO = get_compile_time_arg_val(0), T = get_compile_time_arg_val(1);
    constexpr auto a0 = TensorAccessorArgs<2>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    const auto spos = TensorAccessor(a0, get_arg_val<uint32_t>(0)); const auto slat = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto stail = TensorAccessor(a2, get_arg_val<uint32_t>(2)); const auto skey = TensorAccessor(a3, get_arg_val<uint32_t>(3));
    const auto scache = TensorAccessor(a4, get_arg_val<uint32_t>(4)); const auto skeys = TensorAccessor(a5, get_arg_val<uint32_t>(5));
    const uint32_t buf = get_write_ptr(0);
    noc_async_read(spos.get_noc_addr(0), buf, 32); noc_async_read_barrier(); invalidate_l1_cache();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t r = (pos + t) / RATIO;
        if (t + 1 < T && (pos + t + 1) / RATIO == r) continue;
        const uint32_t row = buf + 64, key = row + 1024;
        auto get = [](uint64_t tile, uint32_t i, uint32_t to) { noc_async_read(tile + i * 32, to, 32); noc_async_read(tile + 512 + i * 32, to + 32, 32); };       // row i < 16
        for (uint32_t w = 0; w < 12; ++w) get(slat.get_noc_addr(w), t, row + 64 * w);
        for (uint32_t w = 0; w < 4; ++w) { get(stail.get_noc_addr(4 * t + w), 0, row + 64 * (12 + w)); get(skey.get_noc_addr(4 * t + w), 0, key + 64 * w); }
        noc_async_read_barrier();
        const uint32_t e = r % 32, off = e / 16 * 1024 + e % 16 * 32;
        noc_async_write(row, scache.get_noc_addr(r), 1024);
        for (uint32_t w = 0; w < 4; ++w) {
            const uint64_t d = skeys.get_noc_addr(r / 32 * 4 + w) + off;
            noc_async_write(key + 64 * w, d, 32); noc_async_write(key + 64 * w + 32, d + 512, 32);
        }
        noc_async_write_barrier();
    }
}
