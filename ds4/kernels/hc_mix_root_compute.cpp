// HC coefficients, root: (1) per token the sum over the 32 workers, summed in the SFPU; (2) exp, sigmoid and Sinkhorn (hc_sinkhorn.h).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "hc_sinkhorn.h"
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(3, 5);                     // CBs 3 and 6 unpack straight to DEST as fp32
    copy_init(3);
    exp_tile_init<false>();
    cb_wait_front(3, T);
    for (uint32_t t = 0; t < T; ++t) {
        tile_regs_acquire();
        copy_tile(3, t, 0);
        MATH((_llk_math_eltwise_unary_sfpu_params_(hc::column_sums, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        cb_reserve_back(5, 1);
        tile_regs_wait();
        pack_tile(0, 5);
        tile_regs_release();
        cb_push_back(5, 1);
    }
    cb_pop_front(3, T);
    cb_wait_front(6, 1);
    tile_regs_acquire();
    copy_tile(6, 0, 0);
    exp_tile_init<false>();
    exp_tile<false>(0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(hc::coefficients, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    cb_reserve_back(7, 1);
    tile_regs_wait();
    pack_tile(0, 7);
    tile_regs_release();
    cb_push_back(7, 1);
    cb_pop_front(6, 1);
}
