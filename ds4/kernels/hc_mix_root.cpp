// HC coefficients, root data movement: waits for the 32 partial sums, scales them (mixes * rsqrt(mean square) * scale + base),
// and turns the SFPU's coefficients into the three small matrices the HC matmuls use (bf16 tiles, tokens t, streams i, j):
//   PRE [t, 4 t + i] = pre_i     POST [4 t + i, t] = post_i     COMB^T [4 t + j, 4 t + i] = comb[i, j]
#include "api/dataflow/dataflow_api.h"
#include <cstring>
inline float f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t u32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline uint32_t bf16(uint32_t u) { return (u + 0x7FFF + ((u >> 16) & 1)) >> 16; }
inline float rsqrt(float x) {
    float y = f32(0x5F3759DF - (u32(x) >> 1));
    for (uint32_t i = 0; i < 3; ++i) y = y * (1.5f - 0.5f * x * y * y);
    return y;
}
inline uint32_t at(uint32_t r, uint32_t c) {             // element index in a 32x32 tile
    return (r & 15) * 16 + (c & 15) + (r >= 16 ? 512 : 0) + (c >= 16 ? 256 : 0);
}
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), NW = get_compile_time_arg_val(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(0), inv_n = get_arg_val<uint32_t>(1);
    const float scale[3] = {f32(get_arg_val<uint32_t>(2)), f32(get_arg_val<uint32_t>(3)), f32(get_arg_val<uint32_t>(4))};
    constexpr auto ao = TensorAccessorArgs<2>();
    const auto so = TensorAccessor(ao, out_addr);
    volatile tt_l1_ptr uint16_t* o = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(8));
    for (uint32_t i = 0; i < 3 * 512; ++i) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o)[i] = 0;
    volatile tt_l1_ptr uint32_t* L = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(sem, NW);
    *sem = 0;
    cb_push_back(3, T);
    for (uint32_t t = 0; t < T; ++t) {
        cb_wait_front(5, t + 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(5) + t * 4096);
        const float r = rsqrt(f32(s[at(0, 24)]) * f32(inv_n) + 1e-20f);
        const float k[3] = {r * scale[0], r * scale[1], r * scale[2]};
        auto logit = [&](uint32_t i, uint32_t g) { return f32(s[at(0, i)]) * k[g] + f32(get_arg_val<uint32_t>(5 + i)); };
        for (uint32_t i = 0; i < 4; ++i) {
            L[at(i, 16 + 2 * t)] = u32(logit(i, 0)) ^ 0x80000000;
            L[at(4 + i, 16 + 2 * t)] = u32(logit(4 + i, 1)) ^ 0x80000000;
            float v[4], mx;
            for (uint32_t j = 0; j < 4; ++j) { v[j] = logit(8 + 4 * i + j, 2); if (j == 0 || v[j] > mx) mx = v[j]; }
            for (uint32_t j = 0; j < 4; ++j) L[at(4 * i + j, 2 * t)] = u32(v[j] - mx);
        }
    }
    cb_push_back(6, 1);
    cb_pop_front(5, T);
    cb_wait_front(7, 1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* R = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(7));
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t i = 0; i < 4; ++i) {
            o[at(t, 4 * t + i)] = bf16(R[at(i, 16 + 2 * t)]);
            o[1024 + at(4 * t + i, t)] = bf16(R[at(4 + i, 16 + 2 * t)]);
            for (uint32_t j = 0; j < 4; ++j) o[2048 + at(4 * t + j, 4 * t + i)] = bf16(R[at(4 * i + j, 2 * t)]);
        }
    for (uint32_t p = 0; p < 3; ++p) noc_async_write(get_write_ptr(8) + p * 2048, so.get_noc_addr(p), 2048);
    noc_async_write_barrier();
    cb_pop_front(7, 1);
}
