// HC coefficients, worker: partial sums x @ x^T (diagonal = sum of squares per token) and x @ fn^T over its 20 tiles, fp32.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 0, 2);
    cb_wait_front(0, N);
    matmul_init(0, 0, 1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < N; ++k) matmul_tiles(0, 0, k, k, 1);
    cb_wait_front(1, N);
    reconfig_data_format_srca(0, 1);
    matmul_init(0, 1, 0);
    for (uint32_t k = 0; k < N; ++k) matmul_tiles(0, 1, k, k, 0);
    tile_regs_commit();
    cb_reserve_back(2, 2);
    tile_regs_wait();
    pack_tile(0, 2); pack_tile(1, 2);
    tile_regs_release();
    cb_push_back(2, 2);
    cb_pop_front(0, N); cb_pop_front(1, N);
}
