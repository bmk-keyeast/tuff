// Gate, worker: score = sqrt(softplus(x @ w_c)), biased = score + bias, both fp32.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0), B = 8, ONE = 0x3F800000, TWENTY = 0x41A00000;
    compute_kernel_hw_startup(1, 0, 16);
    matmul_init(0, 1, 0);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; k += B) {
        cb_wait_front(0, B); cb_wait_front(1, B);
        for (uint32_t i = 0; i < B; ++i) matmul_tiles(0, 1, i, i, 0);
        cb_pop_front(0, B); cb_pop_front(1, B);
    }
    softplus_tile_init(); softplus_tile(0, ONE, ONE, TWENTY);
    sqrt_tile_init(); sqrt_tile(0);
    cb_wait_front(2, 1);
    reconfig_data_format_srca(1, 2);
    copy_init(2); copy_tile(2, 0, 1);                   // fp32, straight to DEST
    add_binary_tile_init(); add_binary_tile(0, 1, 1);
    tile_regs_commit();
    cb_reserve_back(16, 2);
    tile_regs_wait(); pack_tile(0, 16); pack_tile(1, 16); tile_regs_release();
    cb_push_back(16, 2);
    cb_pop_front(2, 1);
}
