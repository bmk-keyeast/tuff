// Indexer worker, selection side: its scores as sortable integers, the counting rounds with the root, then its picked row numbers go
// straight to their place in the index list.
#include "idx_common.h"
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), RATIO = get_compile_time_arg_val(1), K = get_compile_time_arg_val(2);
    const uint32_t a_out = get_arg_val<uint32_t>(0), core = get_arg_val<uint32_t>(1), rx = get_arg_val<uint32_t>(2), ry = get_arg_val<uint32_t>(3);
    constexpr auto ao = TensorAccessorArgs<3>();
    const auto so = TensorAccessor(ao, a_out);
    constexpr uint32_t cb_out = 16, cb_bins = 8, cb_mail = 9, cb_keys = 10, cb_list = 11;
    cb_wait_front(5, 1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    const uint32_t first = plan[0] * 32, n = plan[1], p = plan[2];
    cb_pop_front(5, 1);
    uint32_t* keys = reinterpret_cast<uint32_t*>(get_write_ptr(cb_keys));
    const uint32_t stride = n * 32;
    for (uint32_t c = 0; c < n; ++c) {
        cb_wait_front(cb_out, T);
        invalidate_l1_cache();
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t* f = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_out) + t * 4096);
            uint32_t* d = keys + t * stride + c * 32;
            for (uint32_t i = 0; i < 16; ++i) {                      // row 0: face 0, then face 1. Larger score -> larger key
                const uint32_t a = f[i], b = f[256 + i];
                d[i] = a ^ (static_cast<uint32_t>(static_cast<int32_t>(a) >> 31) | 0x80000000);
                d[16 + i] = b ^ (static_cast<uint32_t>(static_cast<int32_t>(b) >> 31) | 0x80000000);
            }
        }
        cb_pop_front(cb_out, T);
    }
    volatile tt_l1_ptr uint32_t* seq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr Mail* mail = reinterpret_cast<volatile tt_l1_ptr Mail*>(get_write_ptr(cb_mail));
    const uint64_t done = get_noc_addr(rx, ry, get_semaphore(1));
    const uint32_t bins = get_write_ptr(cb_bins);
    uint32_t* list = reinterpret_cast<uint32_t*>(get_write_ptr(cb_list));
    uint32_t step = 0;
    noc_semaphore_wait_min(seq, ++step);                             // the root's counters are zero
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t rows = (p + t + 1) / RATIO;                   // rows this token may see
        const uint32_t m = rows <= first ? 0 : (rows - first < stride ? rows - first : stride);
        uint32_t* key = keys + t * stride;
        uint32_t prefix = 0, live = m, thr = 0;
        uint32_t* idx = list;                                        // positions still matching the prefix: compacted each round
        for (uint32_t r = 0;; ++r) {
            uint32_t h[BINS] = {};
            const uint32_t s = shift_of(r), dm = digit_mask(r);
            if (r == 0) {
                for (uint32_t i = 0; i < m; ++i) ++h[key[i] >> 27];
            } else {
                const uint32_t ps = shift_of(r - 1), want = prefix >> ps; uint32_t w = 0;
                if (r == 1) { for (uint32_t i = 0; i < m; ++i) if ((key[i] >> ps) == want) { idx[w++] = i; ++h[(key[i] >> s) & dm]; } }
                else { for (uint32_t j = 0; j < live; ++j) { const uint32_t i = idx[j]; if ((key[i] >> ps) == want) { idx[w++] = i; ++h[(key[i] >> s) & dm]; } } }
                live = w;
            }
            for (uint32_t b = 0; b < BINS; ++b) if (h[b]) noc_semaphore_inc(get_noc_addr(rx, ry, bins + (r * BINS + b) * 4), h[b]);
            noc_async_atomic_barrier();
            noc_semaphore_inc(done, 1);
            noc_semaphore_wait_min(seq, ++step);
            invalidate_l1_cache();
            prefix = mail->prefix;
            if (mail->final_) { thr = prefix; break; }
        }
        uint32_t c = 0;
        for (uint32_t i = 0; i < m; ++i) if (key[i] >= thr) list[c++] = i;
        // number of picks -> root -> where this core's picks go
        noc_semaphore_inc(get_noc_addr(rx, ry, bins + (ROUNDS * BINS + core) * 4), c);
        noc_async_atomic_barrier();
        noc_semaphore_inc(done, 1);
        noc_semaphore_wait_min(seq, ++step);
        invalidate_l1_cache();
        const uint32_t o = mail->offset[core];
        uint32_t* out = list + (o & 3);                              // NoC writes need source and target aligned alike (16 bytes)
        for (uint32_t i = c; i-- > 0;) out[i] = first + list[i];
        if (o < K && c) { noc_async_write(reinterpret_cast<uint32_t>(out), so.get_noc_addr(t, o * 4), (o + c > K ? K - o : c) * 4); noc_async_write_barrier(); }
        noc_semaphore_inc(done, 1);
        noc_semaphore_wait_min(seq, ++step);                         // the root has reset its counters
    }
    noc_async_atomic_barrier();
    *seq = 0;
}
