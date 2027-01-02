// y = silu(min(w1 x, LIM)) * clamp(w3 x, -LIM, LIM) * (the slot's weight of the row), one pass in the SFPU over rows 0..15.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef TRISC_MATH
inline void gate(float lim) {                          // one face: tile 0 = w1 x, 1 = w3 x, 2 = weight
    using namespace sfpi;
    for (int d = 0; d < 8; ++d) {
        vFloat a = dst_reg[0];
        v_if (a > lim) { a = lim; } v_endif;
        a = a * ckernel::sfpu::_sfpu_sigmoid_<true>(a);
        vFloat b = dst_reg[32];
        v_if (b > lim) { b = lim; } v_endif;
        v_if (b < -lim) { b = -lim; } v_endif;
        a = a * b;
        dst_reg[0] = a * dst_reg[64];
        dst_reg++;
    }
}
#endif
void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    constexpr uint32_t NT = get_compile_time_arg_val(0), B = 4;
    constexpr float LIMF = __builtin_bit_cast(float, get_compile_time_arg_val(1));
    const uint32_t s0 = u0 / NT, s1 = (u0 + n - 1) / NT;
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    silu_tile_init();
    uint32_t s = s0, col = u0 % NT;
    for (uint32_t i = 0; i < n;) {
        cb_wait_front(0, 2 * B);
        if (i == 0) cb_wait_front(1, s1 - s0 + 1);
        for (uint32_t j = 0; j < B && i < n; ++j, ++i) {
            tile_regs_acquire();
            copy_tile(0, 2 * j, 0); copy_tile(0, 2 * j + 1, 1); copy_tile(1, s - s0, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(gate, 0, VectorMode::R, LIMF)));
            tile_regs_commit();
            cb_reserve_back(16, 1);
            tile_regs_wait(); pack_tile(0, 16); tile_regs_release();
            cb_push_back(16, 1);
            if (++col == NT) { col = 0; ++s; }
        }
        cb_pop_front(0, 2 * B);
    }
    cb_pop_front(1, s1 - s0 + 1);
}
