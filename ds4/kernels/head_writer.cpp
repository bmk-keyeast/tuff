// Writer of the output head's GEMV: while the weights stream in, every core keeps the PER best logits of its own output tiles for each of T rows.
// Core NC - 1 - t joins the lists of row t: the K best tokens (in no order) -> `ids` [1, T * K], and the highest logit a token left out can
// have -> `cut` [1, 4 T] fp32, entry 4 t. WRITE: the logits go out too. BASE: instead, the logits tensor is an input
// that the compute kernel adds to its product (DraftHead). SHIFT: the list of row t goes to place t + SHIFT of `ids`.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t a_ids = get_arg_val<uint32_t>(0), a_cut = get_arg_val<uint32_t>(1), a_lg = get_arg_val<uint32_t>(2), me = get_arg_val<uint32_t>(3);
    constexpr uint32_t T = get_compile_time_arg_val(0), PER = get_compile_time_arg_val(1), K = get_compile_time_arg_val(2), NC = get_compile_time_arg_val(3), WRITE = get_compile_time_arg_val(4), BASE = get_compile_time_arg_val(5), SHIFT = get_compile_time_arg_val(6);
    constexpr uint32_t cb_out = 16, cb_zero = 6, cb_list = 10, cb_all = 11, LB = (PER * 8 + 15) / 16 * 16;       // NoC writes keep the address mod 16
    constexpr auto ai = TensorAccessorArgs<7>();
    constexpr auto ac = TensorAccessorArgs<ai.next_compile_time_args_offset()>();
    constexpr auto al = TensorAccessorArgs<ac.next_compile_time_args_offset()>();
    const auto si = TensorAccessor(ai, a_ids); const auto sc = TensorAccessor(ac, a_cut); const auto sl = TensorAccessor(al, a_lg);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t zeros = get_write_ptr(cb_zero);
    if constexpr (WRITE) for (uint32_t i = 0; i < 256; ++i) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zeros)[i] = 0;
    cb_wait_front(9, 1); invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(9));
    const uint32_t u0 = plan[0], nu = plan[1];
    cb_pop_front(9, 1);
    int32_t key[T][PER]; uint32_t tok[T][PER];
    for (uint32_t t = 0; t < T; ++t) for (uint32_t k = 0; k < PER; ++k) { key[t][k] = -32768; tok[t][k] = 0; }
    if constexpr (BASE) {                                 // all at once. Whole tiles: the unpacker switches between these and the weights without a change of tile shape
        cb_reserve_back(12, nu);
        for (uint32_t u = 0; u < nu; ++u) noc_async_read(sl.get_noc_addr(u0 + u), get_write_ptr(12) + u * 2048, 2048);
        noc_async_read_barrier();
        cb_push_back(12, nu);
    }
    for (uint32_t u = 0; u < nu; ++u) {
        cb_wait_front(cb_out, 1); invalidate_l1_cache();
        const uint32_t o = get_read_ptr(cb_out);
        if constexpr (WRITE) { noc_async_write(o, sl.get_noc_addr(u0 + u), 1024); noc_async_write(zeros, sl.get_noc_addr(u0 + u, 1024), 1024); }
        for (uint32_t t = 0; t < T; ++t) {
            int32_t* kk = key[t]; uint32_t* tt = tok[t]; int32_t low = kk[PER - 1];
            for (uint32_t f = 0; f < 2; ++f) {
                const volatile tt_l1_ptr int16_t* v = reinterpret_cast<const volatile tt_l1_ptr int16_t*>(o + f * 512 + t * 32);
                for (uint32_t c = 0; c < 16; ++c) {
                    int32_t x = v[c]; if (x < 0) x ^= 0x7FFF;           // sign-magnitude -> ordered integer
                    if (x <= low) continue;
                    uint32_t k = PER - 1;
                    for (; k > 0 && kk[k - 1] < x; --k) { kk[k] = kk[k - 1]; tt[k] = tt[k - 1]; }
                    kk[k] = x; tt[k] = (u0 + u) * 32 + f * 16 + c; low = kk[PER - 1];
                }
            }
        }
        if constexpr (WRITE) noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
    const uint32_t lst = get_write_ptr(cb_list), all = get_write_ptr(cb_all);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t root = NC - 1 - t, src = lst + t * LB, to = all + me * LB;
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(me == root ? to : src);
        for (uint32_t k = 0; k < PER; ++k) { *o++ = tok[t][k]; *o++ = key[t][k]; }
        if (me == root) continue;
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * t), y = get_arg_val<uint32_t>(5 + 2 * t);
        noc_async_write(src, get_noc_addr(x, y, to), LB);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    if (me + T < NC) return;
    const uint32_t t = NC - 1 - me;
    noc_semaphore_wait(sem, NC - 1); *sem = 0; invalidate_l1_cache();
    const volatile tt_l1_ptr int32_t* in = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(all);
    volatile tt_l1_ptr uint32_t* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lst);          // 256 counters, then the id page, then the cuts
    volatile tt_l1_ptr uint32_t* ids = h + 256 + ((t + SHIFT) * K & 3);      // the same address mod 16 as its destination
    volatile tt_l1_ptr uint32_t* cut = h + 256 + (K + 3 + 15) / 16 * 16;
    {
        int32_t floor = -32768;                                          // no token a core dropped lies above this
        auto each = [&](auto f) { for (uint32_t w = 0; w < NC; ++w) for (uint32_t p = 0; p < PER; ++p) { const volatile tt_l1_ptr int32_t* e = in + w * (LB / 4) + p * 2; if (!f(e[1], e[0], p)) break; } };
        uint32_t hi = 255, lo = 255, above = 0;                          // the K-th largest key = hi : lo, by counting its two bytes
        for (uint32_t i = 0; i < 256; ++i) h[i] = 0;
        each([&](int32_t x, uint32_t, uint32_t p) { h[(x + 32768) >> 8]++; if (p == PER - 1 && x > floor) floor = x; return true; });
        while (hi > 0 && above + h[hi] < K) above += h[hi--];
        for (uint32_t i = 0; i < 256; ++i) h[i] = 0;
        each([&](int32_t x, uint32_t, uint32_t) { const uint32_t v = x + 32768; if (v >> 8 == hi) h[v & 255]++; return v >> 8 >= hi; });
        while (lo > 0 && above + h[lo] < K) above += h[lo--];
        const int32_t kth = static_cast<int32_t>(hi << 8 | lo) - 32768;
        uint32_t n = 0, ties = K - above;
        each([&](int32_t x, uint32_t id, uint32_t) {
            if (x < kth) return false;
            if (x == kth) { if (!ties) return false; --ties; }
            ids[n++] = id; return true;
        });
        const int32_t c = kth > floor ? kth : floor;
        cut[0] = static_cast<uint32_t>((c < 0 ? c ^ 0x7FFF : c) & 0xFFFF) << 16;
    }
    noc_async_write(reinterpret_cast<uint32_t>(ids), si.get_noc_addr(0) + (t + SHIFT) * K * 4, K * 4);
    noc_async_write(reinterpret_cast<uint32_t>(cut), sc.get_noc_addr(0) + t * 16, 16);
    noc_async_write_barrier();
}
