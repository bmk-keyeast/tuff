// Shortlist of the output head, worker: the PER best logits of this core's share of the vocabulary for each of T rows, sent to the root.
// logits: bf16 tiles [32, V], interleaved L1; this core scans tiles first, first + 1 .. An entry is key << 32 | token, key ordered as the value.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2), me = get_arg_val<uint32_t>(3), rx = get_arg_val<uint32_t>(4), ry = get_arg_val<uint32_t>(5);
    constexpr uint32_t T = get_compile_time_arg_val(0), PER = get_compile_time_arg_val(1), BYTES = T * PER * 8;
    constexpr auto as = TensorAccessorArgs<2>();
    const auto s = TensorAccessor(as, src);
    const uint32_t buf = get_write_ptr(0), lst = get_write_ptr(1), root = get_write_ptr(2);
    int32_t key[T][PER]; uint32_t tok[T][PER];
    for (uint32_t t = 0; t < T; ++t) for (uint32_t k = 0; k < PER; ++k) { key[t][k] = INT32_MIN; tok[t][k] = 0; }
    constexpr uint32_t B = 8;                                          // tiles per batch; only faces 0 and 1 (rows 0..15) are read
    for (uint32_t i = 0; i < n; i += B) {
        const uint32_t m = n - i < B ? n - i : B;
        for (uint32_t j = 0; j < m; ++j) noc_async_read(s.get_noc_addr(first + i + j), buf + j * 1024, 1024);
        noc_async_read_barrier(); invalidate_l1_cache();
        for (uint32_t t = 0; t < T; ++t) {
            int32_t* kk = key[t]; uint32_t* tt = tok[t]; int32_t low = kk[PER - 1];
            for (uint32_t j = 0; j < m; ++j)
                for (uint32_t f = 0; f < 2; ++f) {
                    const volatile tt_l1_ptr int16_t* v = reinterpret_cast<const volatile tt_l1_ptr int16_t*>(buf + j * 1024 + f * 512 + t * 32);
                    for (uint32_t c = 0; c < 16; ++c) {
                        int32_t x = v[c]; if (x < 0) x ^= 0x7FFF;      // sign-magnitude -> ordered integer
                        if (x <= low) continue;
                        uint32_t k = PER - 1;
                        for (; k > 0 && kk[k - 1] < x; --k) { kk[k] = kk[k - 1]; tt[k] = tt[k - 1]; }
                        kk[k] = x; tt[k] = (first + i + j) * 32 + f * 16 + c; low = kk[PER - 1];
                    }
                }
        }
    }
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lst);
    for (uint32_t t = 0; t < T; ++t) for (uint32_t k = 0; k < PER; ++k) { *o++ = tok[t][k]; *o++ = key[t][k]; }
    noc_async_write(lst, get_noc_addr(rx, ry, root + me * BYTES), BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
}
