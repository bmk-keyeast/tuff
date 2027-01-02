// Window attention core (token t, head block b of 16 heads). Builds everything that depends on the position on the card: the
// rotation tiles from a cos/sin table, the ring slots and the window mask. Core (t, 0) also rotates token t's new KV row and
// stores it in the ring; the other cores wait for all T rows before they read the ring.
#include "api/dataflow/dataflow_api.h"
#include <cstring>
inline uint32_t bf16(uint32_t u) { return (u + 0x7FFF + ((u >> 16) & 1)) >> 16; }
inline void zero(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t i = 0; i < bytes; i += MEM_ZEROS_SIZE) noc_async_read(z, addr + i, MEM_ZEROS_SIZE);
}
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), NS = get_compile_time_arg_val(1), WIN = get_compile_time_arg_val(2), KT = get_compile_time_arg_val(3);
    constexpr uint32_t RT = get_compile_time_arg_val(4);      // tiles of the rotated part (the last RT of KT)
    const uint32_t a_q = get_arg_val<uint32_t>(0), a_kv = get_arg_val<uint32_t>(1), a_ring = get_arg_val<uint32_t>(2), a_tab = get_arg_val<uint32_t>(3);
    const uint32_t a_sink = get_arg_val<uint32_t>(4), a_pos = get_arg_val<uint32_t>(5), t = get_arg_val<uint32_t>(6), b = get_arg_val<uint32_t>(7);
    constexpr auto c0 = TensorAccessorArgs<5>();
    constexpr auto c1 = TensorAccessorArgs<c0.next_compile_time_args_offset()>();
    constexpr auto c2 = TensorAccessorArgs<c1.next_compile_time_args_offset()>();
    constexpr auto c3 = TensorAccessorArgs<c2.next_compile_time_args_offset()>();
    constexpr auto c4 = TensorAccessorArgs<c3.next_compile_time_args_offset()>();
    constexpr auto c5 = TensorAccessorArgs<c4.next_compile_time_args_offset()>();
    const auto sq = TensorAccessor(c0, a_q);
    const auto sk = TensorAccessor(c1, a_kv);
    const auto sr = TensorAccessor(c2, a_ring);
    const auto st = TensorAccessor(c3, a_tab);
    const auto ss = TensorAccessor(c4, a_sink);
    const auto sp = TensorAccessor(c5, a_pos);
    constexpr uint32_t cb_q = 0, cb_r = 1, cb_k = 2, cb_m = 3, cb_s = 4, cb_kv = 5, cb_scr = 6, cb_sel = 11, HALF = 1024, ST = NS / 32;
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read(sp.get_noc_addr(0), scr, 32);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p0 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr), p = p0 + t;
    noc_async_read(st.get_noc_addr(p), scr + 64, RT * 128);        // 16 RT cos (fp32), then 16 RT sin
    const uint32_t qb = get_write_ptr(cb_q), rb = get_write_ptr(cb_r), mb = get_write_ptr(cb_m);
    const uint32_t row = t * 2 + b / 2, half = (b & 1) * HALF;
    for (uint32_t k = 0; k < KT; ++k) noc_async_read(sq.get_noc_addr(row * KT + k, half), qb + k * HALF, HALF);
    noc_async_read(ss.get_noc_addr(b / 2, half * 2), get_write_ptr(cb_s), 2048);      // fp32 half tile: sink logits in column 0
    if (b == 0) for (uint32_t k = 0; k < KT; ++k) noc_async_read(sk.get_noc_addr(k), get_write_ptr(cb_kv) + k * HALF, HALF);
    zero(rb, (1 + 2 * RT) * 2048);
    zero(mb, ST * 2048);
    zero(get_write_ptr(cb_sel), HALF);
    noc_async_read_barrier();
    cb_push_back(cb_q, KT); cb_push_back(cb_s, 1);
    invalidate_l1_cache();
    // rotation tiles: [0] identity, [1..RT] R(p), [RT + 1 ..] R(p)^-1; x' = x @ R, 2x2 blocks [[c, s], [-s, c]]
    volatile tt_l1_ptr uint16_t* R = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rb);
    const volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr + 64);
    for (uint32_t i = 0; i < 16; ++i) { R[i * 17] = 0x3F80; R[768 + i * 17] = 0x3F80; }
    for (uint32_t r = 0; r < RT; ++r) {
        volatile tt_l1_ptr uint16_t* f = R + (1 + r) * 1024;
        volatile tt_l1_ptr uint16_t* v = R + (1 + RT + r) * 1024;
        for (uint32_t i = 0; i < 16; ++i) {                          // pair i: columns 2 i, 2 i + 1, inside face 0 or 3
            const uint32_t c = bf16(cs[r * 16 + i]), s = bf16(cs[RT * 16 + r * 16 + i]), n = s ^ 0x8000;
            const uint32_t j = (i & 7) * 2, o = (i < 8 ? 0 : 768) + j * 17;
            f[o] = c; f[o + 17] = c; f[o + 1] = s; f[o + 16] = n;
            v[o] = c; v[o + 17] = c; v[o + 1] = n; v[o + 16] = s;
        }
    }
    cb_push_back(cb_r, 1 + 2 * RT);
    if (b == 0) cb_push_back(cb_kv, KT);
    // window mask: column 0 of tile j holds, per ring slot, 0 or -1e30; cb_sel is [1, 0, ..] per row
    const uint32_t last = p0 + T - 1;
    uint32_t slot = last % NS;
    for (uint32_t i = 0; i < NS; ++i) {                              // slot holds position last - i (if that is >= 0)
        const bool ok = last >= i && last - i <= p && last - i + WIN > p;
        if (!ok) reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mb)[(slot / 32) * 1024 + (slot % 32) * 16 + (slot % 32 >= 16 ? 256 : 0)] = 0xF149;
        slot = slot ? slot - 1 : NS - 1;
    }
    volatile tt_l1_ptr uint16_t* one = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_sel));
    for (uint32_t i = 0; i < 16; ++i) one[i * 16] = 0x3F80;
    cb_push_back(cb_m, ST); cb_push_back(cb_sel, 1);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(sem, T);
    *sem = 0;
    const uint32_t kb = get_write_ptr(cb_k);
    for (uint32_t i = 0; i < ST * KT; ++i) noc_async_read(sr.get_noc_addr(i), kb + i * 2048, 2048);
    noc_async_read_barrier();
    cb_push_back(cb_k, ST * KT);
}
