// Shortlist of the output head, root: the K best of all cores' entries for each row -> one uint32 row-major page [T * K], best first.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t dst = get_arg_val<uint32_t>(0);
    constexpr uint32_t T = get_compile_time_arg_val(0), PER = get_compile_time_arg_val(1), K = get_compile_time_arg_val(2), W = get_compile_time_arg_val(3);
    constexpr auto ad = TensorAccessorArgs<4>();
    const auto d = TensorAccessor(ad, dst);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(sem, W); *sem = 0; invalidate_l1_cache();
    const volatile tt_l1_ptr int32_t* in = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(get_write_ptr(2));
    const uint32_t out = get_write_ptr(1);
    for (uint32_t t = 0; t < T; ++t) {
        int32_t key[K]; uint32_t tok[K];
        for (uint32_t k = 0; k < K; ++k) { key[k] = INT32_MIN; tok[k] = 0; }
        for (uint32_t w = 0; w < W; ++w)
            for (uint32_t p = 0; p < PER; ++p) {
                const volatile tt_l1_ptr int32_t* e = in + (w * T * PER + t * PER + p) * 2; const int32_t x = e[1];
                if (x <= key[K - 1]) break;                            // a core's entries come best first
                uint32_t k = K - 1;
                for (; k > 0 && key[k - 1] < x; --k) { key[k] = key[k - 1]; tok[k] = tok[k - 1]; }
                key[k] = x; tok[k] = e[0];
            }
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
        for (uint32_t k = 0; k < K; ++k) o[k] = tok[k];
        noc_async_write(out, d.get_noc_addr(0) + t * K * 4, K * 4); noc_async_write_barrier();
    }
}
