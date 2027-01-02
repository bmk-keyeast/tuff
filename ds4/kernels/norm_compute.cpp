// RMS norm, worker: y = PRE @ H (or the input itself); the sum of y^2 over its tiles, per row; y * weight * scale.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef TRISC_MATH
inline void square() { using namespace sfpi; for (int d = 0; d < 8; ++d) { vFloat a = dst_reg[0]; dst_reg[32] = a * a; dst_reg++; } }
inline void scale() { using namespace sfpi; for (int d = 0; d < 8; ++d) { vFloat a = dst_reg[0]; a = a * dst_reg[32]; dst_reg[0] = a * dst_reg[64]; dst_reg++; } }
#endif
void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    constexpr uint32_t PRE = get_compile_time_arg_val(0);
    if constexpr (PRE) compute_kernel_hw_startup(1, 0, 24); else compute_kernel_hw_startup(1, 24);
    rsqrt_tile_init();                                  // sets the SFPU up (address modes)
    if constexpr (PRE) cb_wait_front(0, 1);
    cb_wait_front(1, n);
    cb_reserve_back(24, n); cb_reserve_back(25, n);
    for (uint32_t i = 0; i < n; ++i) {
        if constexpr (PRE) matmul_init(0, 1, 0); else copy_init(1);
        tile_regs_acquire();
        if constexpr (PRE) matmul_tiles(0, 1, 0, i, 0); else copy_tile(1, i, 0);
        MATH((_llk_math_eltwise_unary_sfpu_params_(square, 0, VectorMode::R)));
        tile_regs_commit();
        tile_regs_wait(); pack_tile(0, 24); pack_tile(1, 25); tile_regs_release();
        cb_push_back(24, 1); cb_push_back(25, 1);
    }
    cb_wait_front(4, 1); cb_wait_front(25, n);
    reconfig_data_format(4, 25);
    matmul_init(25, 4, 0);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) matmul_tiles(25, 4, i, 0, 0);
    tile_regs_commit();
    cb_reserve_back(26, 1);
    tile_regs_wait(); pack_tile(0, 26); tile_regs_release();
    cb_push_back(26, 1);
    cb_pop_front(25, n);
    cb_wait_front(3, 1); cb_wait_front(2, n); cb_wait_front(24, n);
    reconfig_data_format_srca(4, 24);
    copy_init(24);
    pack_reconfig_data_format(16);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        copy_tile(24, i, 0); copy_tile(2, i, 1); copy_tile(3, 0, 2);
        MATH((_llk_math_eltwise_unary_sfpu_params_(scale, 0, VectorMode::R)));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait(); pack_tile(0, 16); tile_regs_release();
        cb_push_back(16, 1);
    }
    cb_pop_front(24, n); cb_pop_front(2, n); cb_pop_front(3, 1); cb_pop_front(4, 1); cb_pop_front(1, n);
    if constexpr (PRE) cb_pop_front(0, 1);
}
