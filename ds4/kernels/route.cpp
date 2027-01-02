// Routing tail on one data-movement RISC-V core: for each token row t, the exact fp32 top-K of `biased` and the weights
// scale * score / sum(score) (score = without the bias). Output: slot -> expert list (uint16) and, per slot, a tile whose
// column 0 holds the weight of every token row (bf16). An expert picked by several tokens gets one slot (the slots after it
// move up); slots left over are marked SKIP, weight 0. The last slot is the shared expert, weight 1 for every token.
// MAP: the card holds only some experts. A table [E] uint16 turns expert -> slot of the pool (0xFFFF: not on the card); the list then has the slots first and
// the experts after them ([S + 1] each). One that is missing reads slot 0 with weight 0 and the host, which sees the experts, loads it and repeats the layer.
// LISTS: the gate's workers (gate_writer.cpp) send the K best of 32 experts each; this core only merges them.
#include "api/dataflow/dataflow_api.h"
#include <cstring>
constexpr uint32_t SKIP = 0xFFFF;                  // a slot no token needs
inline uint32_t bf16(float f) {                      // round to nearest even
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return u >> 16;
}
void kernel_main() {
    const uint32_t a_score = get_arg_val<uint32_t>(0), a_biased = get_arg_val<uint32_t>(1), a_idx = get_arg_val<uint32_t>(2), a_w = get_arg_val<uint32_t>(3);
    constexpr uint16_t ONE = get_compile_time_arg_val(4);        // weight of the shared expert: 1, times W2's input shift
    const uint32_t scale_bits = get_arg_val<uint32_t>(4);
    constexpr uint32_t T = get_compile_time_arg_val(0), K = get_compile_time_arg_val(1), E = get_compile_time_arg_val(2), IDX_PAGE = get_compile_time_arg_val(3);
    constexpr uint32_t NT = E / 32, S = T * K;
    constexpr auto t0 = TensorAccessorArgs<5>();
    constexpr auto t1 = TensorAccessorArgs<t0.next_compile_time_args_offset()>();
    constexpr auto t2 = TensorAccessorArgs<t1.next_compile_time_args_offset()>();
    constexpr auto t3 = TensorAccessorArgs<t2.next_compile_time_args_offset()>();
    const auto ss = TensorAccessor(t0, a_score);
    const auto sb = TensorAccessor(t1, a_biased);
    const auto si = TensorAccessor(t2, a_idx);
    const auto sw = TensorAccessor(t3, a_w);
    float scale; std::memcpy(&scale, &scale_bits, 4);
    const uint32_t buf = get_write_ptr(0);           // [T][E] scores, [T][E] biased, one weight tile, the index page
#ifdef LISTS
    const uint32_t l_w = buf, l_i = l_w + 2048;
#ifdef MAP
    constexpr auto t4 = TensorAccessorArgs<t3.next_compile_time_args_offset()>();
    const uint32_t l_m = l_i + 2048;
    noc_async_read(TensorAccessor(t4, get_arg_val<uint32_t>(5)).get_noc_addr(0), l_m, E * 2);
    constexpr auto t5 = TensorAccessorArgs<t4.next_compile_time_args_offset()>();
    noc_async_read(TensorAccessor(t5, get_arg_val<uint32_t>(6)).get_noc_addr(0), l_w, 32);
    noc_async_read_barrier();
#endif
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(sem, NT); *sem = 0;
    const volatile tt_l1_ptr int32_t* lists = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(get_write_ptr(4));
#else
    const uint32_t l_b = buf + T * E * 4, l_w = l_b + T * E * 4, l_i = l_w + 2048;
    for (uint32_t t = 0; t < T; ++t) {               // row t of a tile: 16 values in face 0 (or 2), 16 in the next face
        const uint32_t off = (t < 16 ? t : t + 16) * 64;
        for (uint32_t n = 0; n < NT; ++n) {
            const uint32_t d = (t * E + n * 32) * 4;
            const uint64_t s = ss.get_noc_addr(n, off), b = sb.get_noc_addr(n, off);
            noc_async_read(s, buf + d, 64); noc_async_read(s + 1024, buf + d + 64, 64);
            noc_async_read(b, l_b + d, 64); noc_async_read(b + 1024, l_b + d + 64, 64);
        }
    }
    noc_async_read_barrier();
#endif
    invalidate_l1_cache();
    uint32_t slot_expert[S], used = 0, live = T;
#ifdef MAP                                           // word 2 of the position tensor: how many rows are real tokens (0: all); the others pick no expert
    const uint32_t n_live = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l_w)[2];
    if (n_live && n_live < T) live = n_live;
#endif
    static uint16_t wt[S][T];
    for (uint32_t i = 0; i < S; ++i) for (uint32_t t = 0; t < T; ++t) wt[i][t] = 0;
    for (uint32_t t = 0; t < live; ++t) {
#ifdef LISTS
        int32_t top[K]; uint32_t at[K]; float s[K], sum = 0;
        for (uint32_t k = 0; k < K; ++k) { top[k] = INT32_MIN; at[k] = 0; s[k] = 0; }
        for (uint32_t c = 0; c < NT; ++c) {
            const volatile tt_l1_ptr int32_t* l = lists + c * ((T * K * 12 + 15) / 16 * 4) + t * K * 3;
            for (uint32_t j = 0; j < K; ++j, l += 3) {
                const int32_t v = l[0];
                if (v <= top[K - 1]) break;              // the lists are sorted
                uint32_t k = K - 1;
                for (; k > 0 && top[k - 1] < v; --k) { top[k] = top[k - 1]; at[k] = at[k - 1]; s[k] = s[k - 1]; }
                const int32_t sb = l[2];
                top[k] = v; at[k] = l[1]; std::memcpy(&s[k], &sb, 4);
            }
        }
        for (uint32_t k = 0; k < K; ++k) sum += s[k];
#else
        const volatile tt_l1_ptr int32_t* b = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(l_b + t * E * 4);
        const volatile tt_l1_ptr float* sc = reinterpret_cast<const volatile tt_l1_ptr float*>(buf + t * E * 4);
        int32_t top[K]; uint32_t at[K];
        for (uint32_t k = 0; k < K; ++k) { top[k] = INT32_MIN; at[k] = 0; }
        for (uint32_t e = 0; e < E; ++e) {           // insertion into a sorted list; IEEE order as integers
            int32_t v = b[e];
            if (v < 0) v ^= 0x7FFFFFFF;
            if (v <= top[K - 1]) continue;
            uint32_t k = K - 1;
            for (; k > 0 && top[k - 1] < v; --k) { top[k] = top[k - 1]; at[k] = at[k - 1]; }
            top[k] = v; at[k] = e;
        }
        float s[K], sum = 0;
        for (uint32_t k = 0; k < K; ++k) { s[k] = sc[at[k]]; sum += s[k]; }
#endif
        const float f = scale / sum;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t i = 0;
            while (i < used && slot_expert[i] != at[k]) ++i;
            if (i == used) slot_expert[used++] = at[k];
            wt[i][t] = bf16(s[k] * f);
        }
    }
    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l_i);
    for (uint32_t i = 0; i < S; ++i) ids[i] = i < used ? slot_expert[i] : SKIP;
    ids[S] = 0;                                      // the FP8 slot does not read its index
#ifdef MAP
    const volatile tt_l1_ptr uint16_t* map = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(l_m);
    for (uint32_t i = 0; i < S; ++i) {
        ids[S + 1 + i] = ids[i];
        if (i >= used) continue;
        ids[i] = map[slot_expert[i]];
        if (ids[i] == SKIP) { ids[i] = 0; for (uint32_t t = 0; t < T; ++t) wt[i][t] = 0; }
    }
#endif
    noc_async_write(l_i, si.get_noc_addr(0), IDX_PAGE);
    volatile tt_l1_ptr uint16_t* w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l_w);
    for (uint32_t i = 0; i < 1024; ++i) w[i] = 0;
    for (uint32_t i = 0; i <= S; ++i) {
        for (uint32_t t = 0; t < T; ++t) w[(t < 16 ? t : t + 16) * 16] = i < S ? wt[i][t] : ONE;
        noc_async_write(l_w, sw.get_noc_addr(i), 2048);
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
