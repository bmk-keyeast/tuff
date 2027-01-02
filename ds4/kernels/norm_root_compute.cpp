// RMS norm, root: per segment 1 / sqrt(sum of its rows / n + eps), token t in column t of row 0.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef TRISC_MATH
inline void mean(float inv, float eps) { using namespace sfpi; for (int d = 0; d < 8; ++d) { dst_reg[0] = dst_reg[0] * inv + eps; dst_reg++; } }
#endif
void kernel_main() {
    constexpr uint32_t NG = get_compile_time_arg_val(0), NS = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(9, 8, 10);
    cb_wait_front(8, 1); cb_wait_front(9, NG * NS);
    for (uint32_t s = 0; s < NS; ++s) {
        const uint32_t inv_b = get_arg_val<uint32_t>(2 * s), eps_b = get_arg_val<uint32_t>(2 * s + 1);
        matmul_init(8, 9, 0);
        tile_regs_acquire();
        for (uint32_t i = 0; i < NG; ++i) matmul_tiles(8, 9, 0, s * NG + i, 0);
        rsqrt_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(mean, 0, VectorMode::R, __builtin_bit_cast(float, inv_b), __builtin_bit_cast(float, eps_b))));
        rsqrt_tile(0);
        tile_regs_commit();
        cb_reserve_back(10, 1);
        tile_regs_wait(); pack_tile(0, 10); tile_regs_release();
        cb_push_back(10, 1);
    }
    cb_pop_front(8, 1); cb_pop_front(9, NG * NS);
}
