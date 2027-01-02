// Indexer worker: score[key] = sum_h relu(q_h . key) w_h for 32 keys at a time (the scale is folded into w).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/compute_kernel_hw_startup.h"
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), DT = get_compile_time_arg_val(1);
    constexpr uint32_t cb_q = 0, cb_w = 1, cb_k = 2, cb_s = 3, cb_out = 16;
    compute_kernel_hw_startup(cb_k, cb_q, cb_s);
    relu_tile_init();
    cb_wait_front(6, 1);
    const uint32_t n = read_tile_value(6, 0, 0);
    cb_pop_front(6, 1);
    cb_wait_front(cb_q, T * DT); cb_wait_front(cb_w, T);
    for (uint32_t c = 0; c < n; ++c) {
        cb_wait_front(cb_k, DT);
        reconfig_full_operand(cb_k, cb_q);
        pack_reconfig_data_format(cb_s);
        matmul_init(cb_q, cb_k, 1);
        cb_reserve_back(cb_s, T);
        tile_regs_acquire();
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < DT; ++i) matmul_tiles(cb_q, cb_k, t * DT + i, i, t);
            relu_tile(t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < T; ++t) pack_tile(t, cb_s);
        tile_regs_release();
        cb_push_back(cb_s, T); cb_pop_front(cb_k, DT);
        cb_wait_front(cb_s, T);
        reconfig_full_operand(cb_s, cb_w);
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_w, cb_s, 0);
        cb_reserve_back(cb_out, T);
        tile_regs_acquire();
        for (uint32_t t = 0; t < T; ++t) matmul_tiles(cb_w, cb_s, t, t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < T; ++t) pack_tile(t, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, T); cb_pop_front(cb_s, T);
    }
    cb_pop_front(cb_q, T * DT); cb_pop_front(cb_w, T);
}
