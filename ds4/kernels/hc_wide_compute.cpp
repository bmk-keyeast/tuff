#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
void kernel_main() {
    constexpr uint32_t TWO = get_compile_time_arg_val(0);
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(1, 0, 16);
    matmul_init(0, 1, 0);
    cb_wait_front(0, 1 + (TWO > 0));
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(1, 1 + TWO);
        tile_regs_acquire();
        matmul_tiles(0, 1, 0, 0, 0);
        for (uint32_t s = 0; s < TWO; ++s) matmul_tiles(0, 1, 1, 1 + s, 0);
        tile_regs_commit();
        cb_pop_front(1, 1 + TWO);
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
    cb_pop_front(0, 1 + (TWO > 0));
}
