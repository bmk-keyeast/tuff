// The token before each token of the step: row t of `prev` = row t - 1 of `cur`; row 0 = row a - 1 of `last`, what the step before left, where a (word 1 of pos) is how
// many of its tokens were kept. So rejected drafts need no undoing. All [32, WT tiles] fp32; rows of a tile: 16 values in face 0 (rows 0..15), 16 in face 1.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), WT = get_compile_time_arg_val(1);
    constexpr auto a0 = TensorAccessorArgs<2>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    const auto spos = TensorAccessor(a0, get_arg_val<uint32_t>(0)), slast = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto scur = TensorAccessor(a2, get_arg_val<uint32_t>(2)), sprev = TensorAccessor(a3, get_arg_val<uint32_t>(3));
    const uint32_t buf = get_write_ptr(0), rows = buf + 64;             // rows: [WT][2 faces][T rows][64 B]
    noc_async_read(spos.get_noc_addr(0), buf, 32); noc_async_read_barrier(); invalidate_l1_cache();
    const uint32_t a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf)[1] - 1;
    for (uint32_t w = 0; w < WT; ++w) {
        const uint64_t l = slast.get_noc_addr(w), c = scur.get_noc_addr(w);
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t to = rows + (w * 2 + f) * T * 64;
            noc_async_read(l + f * 1024 + a * 64, to, 64);
            if constexpr (T > 1) noc_async_read(c + f * 1024, to + 64, (T - 1) * 64);
        }
    }
    noc_async_read_barrier();
    for (uint32_t w = 0; w < WT; ++w) {
        const uint64_t p = sprev.get_noc_addr(w);
        for (uint32_t f = 0; f < 2; ++f) noc_async_write(rows + (w * 2 + f) * T * 64, p + f * 1024, T * 64);
    }
    noc_async_write_barrier();
}
