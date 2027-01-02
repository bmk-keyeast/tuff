// Indexer root: fills the index lists with "no row", then leads the counting rounds (idx_common.h) for one token after the other.
#include "idx_common.h"
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), K = get_compile_time_arg_val(1), W = get_compile_time_arg_val(2);
    const uint32_t a_out = get_arg_val<uint32_t>(0), x0 = get_arg_val<uint32_t>(1), y0 = get_arg_val<uint32_t>(2), x1 = get_arg_val<uint32_t>(3), y1 = get_arg_val<uint32_t>(4);
    constexpr auto ao = TensorAccessorArgs<3>();
    const auto so = TensorAccessor(ao, a_out);
    constexpr uint32_t cb_bins = 8, cb_mail = 9, cb_list = 11, NB = ROUNDS * BINS + W;
    volatile tt_l1_ptr uint32_t* bins = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_bins));
    volatile tt_l1_ptr Mail* mail = reinterpret_cast<volatile tt_l1_ptr Mail*>(get_write_ptr(cb_mail));
    volatile tt_l1_ptr uint32_t* seq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* none = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_list));
    for (uint32_t i = 0; i < K; ++i) none[i] = 0xFFFFFFFF;
    for (uint32_t t = 0; t < T; ++t) noc_async_write(get_write_ptr(cb_list), so.get_noc_addr(t), K * 4);
    noc_async_write_barrier();
    uint32_t step = 0;
    auto wait_all = [&]() { noc_semaphore_wait(done, W); *done = 0; invalidate_l1_cache(); };
    auto send = [&](uint32_t bytes) {
        const uint32_t a = reinterpret_cast<uint32_t>(mail), s = reinterpret_cast<uint32_t>(seq);
        if (bytes) noc_async_write_multicast(a, get_noc_multicast_addr(x0, y0, x1, y1, a), bytes, W);
        *seq = ++step;
        noc_semaphore_set_multicast(s, get_noc_multicast_addr(x0, y0, x1, y1, s), W);
        noc_async_writes_flushed();
    };
    for (uint32_t i = 0; i < NB; ++i) bins[i] = 0;
    send(0);
    for (uint32_t t = 0; t < T; ++t) {
        uint32_t prefix = 0, above = 0;
        for (uint32_t r = 0;; ++r) {
            wait_all();
            const volatile tt_l1_ptr uint32_t* h = bins + r * BINS;
            int32_t b = digit_mask(r);
            uint32_t c = above;                                      // keys above the digit b
            while (b >= 0 && c + h[b] < K) c += h[b--];
            if (b < 0) { mail->prefix = prefix; mail->final_ = 1; send(8); break; }       // fewer than K keys: all of them
            above = c;
            prefix |= static_cast<uint32_t>(b) << shift_of(r);
            const bool fin = c + h[b] == K || r + 1 == ROUNDS;
            mail->prefix = prefix; mail->final_ = fin;
            send(8);
            if (fin) break;
        }
        wait_all();
        uint32_t o = 0;
        for (uint32_t w = 0; w < W; ++w) { mail->offset[w] = o; o += bins[ROUNDS * BINS + w]; }
        send(8 + W * 4);
        wait_all();
        for (uint32_t i = 0; i < NB; ++i) bins[i] = 0;
        send(0);
    }
    noc_async_write_barrier();
    *seq = 0;
}
