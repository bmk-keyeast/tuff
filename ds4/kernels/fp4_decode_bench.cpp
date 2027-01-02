#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "fp4_lut.h"
#ifdef TRISC_UNPACK
// unpacker 0 takes one constant exponent for every datum group and ignores the tile's exponent header
inline void force_exp(uint32_t on) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(127);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(on);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
}
#endif
// decode N tiles of raw FP4 codes (BFP4 layout, constant exponents) to cb_out, REPS times
void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0), REPS = get_compile_time_arg_val(1), LUT = get_compile_time_arg_val(2);
    constexpr uint32_t in = 0, out = 16, B = 8;
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(LUT == 2 ? fp4::lut_macro_init : fp4::lut_init)));
    UNPACK((force_exp(1)));
    for (uint32_t r = 0; r < REPS; ++r) {
        for (uint32_t b = 0; b < N; b += B) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < B; ++i) copy_tile(in, b + i, i);
            if constexpr (LUT == 2) MATH((_llk_math_eltwise_unary_sfpu_params_(fp4::lut_macro_body<B>, 0, VectorMode::RC_custom)));
            if constexpr (LUT == 1) for (uint32_t i = 0; i < B; ++i)
                MATH((_llk_math_eltwise_unary_sfpu_params_(fp4::lut_body, i, VectorMode::RC_custom)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < B; ++i) pack_tile<true>(i, out, b + i);
            tile_regs_release();
        }
    }
    UNPACK((force_exp(0)));
}
