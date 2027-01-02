// Window attention for 16 heads of one token: q' = q R(p), softmax([q' K^T * scale + mask, sink]) V, then R(p)^-1. fp32 DEST, full
// sync (8 tiles), so all logits of 16 heads stay in DEST from the first product to the last division.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/compute_kernel_hw_startup.h"
constexpr uint32_t cb_q = 0, cb_r = 1, cb_k = 2, cb_m = 3, cb_s = 4, cb_kv = 5, cb_qr = 8, cb_p = 9, cb_or = 10, cb_sel = 11, cb_kvr = 16, cb_o = 17;
constexpr uint32_t KT = get_compile_time_arg_val(0), ST = get_compile_time_arg_val(1), RT = get_compile_time_arg_val(2);
#include "attn_softmax.h"
// out[k] = in[k] @ R[k, k]: the rotation only has diagonal tiles; r0 = first tile of R or R^-1
inline void rotate(uint32_t in, uint32_t out, uint32_t r0) {
    for (uint32_t k0 = 0; k0 < KT; k0 += 8) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 8; ++i) matmul_tiles(in, cb_r, k0 + i, k0 + i < KT - RT ? 0 : r0 + k0 + i - (KT - RT), i);
        tile_regs_commit();
        cb_reserve_back(out, 8);
        tile_regs_wait();
        for (uint32_t i = 0; i < 8; ++i) pack_tile(i, out);
        tile_regs_release();
        cb_push_back(out, 8);
    }
}
void kernel_main() {
    const uint32_t owner = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_r, cb_q, cb_qr);
    exp_tile_init<false>();
    cb_wait_front(cb_r, 1 + 2 * RT);
    if (owner) {
        cb_wait_front(cb_kv, KT);
        pack_reconfig_data_format(cb_kvr);
        matmul_init(cb_kv, cb_r, 0);
        rotate(cb_kv, cb_kvr, 1);
        cb_pop_front(cb_kv, KT);
    }
    cb_wait_front(cb_q, KT);
    pack_reconfig_data_format(cb_qr);
    matmul_init(cb_q, cb_r, 0);
    rotate(cb_q, cb_qr, 1);
    cb_pop_front(cb_q, KT);
    cb_wait_front(cb_qr, KT); cb_wait_front(cb_m, ST); cb_wait_front(cb_sel, 1); cb_wait_front(cb_s, 1); cb_wait_front(cb_k, ST * KT);
    // logits in DEST 0..ST - 1, sink in DEST ST
    tile_regs_acquire();
    reconfig_full_operand(cb_k, cb_qr);
    matmul_init(cb_qr, cb_k, 1);
    for (uint32_t k = 0; k < KT; ++k)
        for (uint32_t j = 0; j < ST; ++j) matmul_tiles(cb_qr, cb_k, k, j * KT + k, j);
    MATH((_llk_math_eltwise_unary_sfpu_params_(attn::scale_logits, 0, VectorMode::RC_custom)));
    reconfig_full_operand(cb_m, cb_sel);
    matmul_init(cb_sel, cb_m, 1);
    for (uint32_t j = 0; j < ST; ++j) matmul_tiles(cb_sel, cb_m, 0, j, j);
    reconfig_full_operand_srca(cb_s);
    copy_init(cb_s);
    copy_tile(cb_s, 0, ST);
    MATH((_llk_math_eltwise_unary_sfpu_params_(attn::before_exp, 0, VectorMode::RC_custom)));
    for (uint32_t j = 0; j < ST + 1; ++j) exp_tile<false>(j, VectorMode::R);
    MATH((_llk_math_eltwise_unary_sfpu_params_(attn::after_exp, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    pack_reconfig_data_format(cb_p);
    cb_reserve_back(cb_p, ST);
    tile_regs_wait();
    for (uint32_t j = 0; j < ST; ++j) pack_tile(j, cb_p);
    tile_regs_release();
    cb_push_back(cb_p, ST);
    cb_wait_front(cb_p, ST);
    // heads' outputs, then the inverse rotation
    reconfig_full_operand(cb_k, cb_p);
    matmul_init(cb_p, cb_k, 0);
    for (uint32_t k0 = 0; k0 < KT; k0 += 8) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < ST; ++j)
            for (uint32_t i = 0; i < 8; ++i) matmul_tiles(cb_p, cb_k, j, j * KT + k0 + i, i);
        tile_regs_commit();
        cb_reserve_back(cb_or, 8);
        tile_regs_wait();
        for (uint32_t i = 0; i < 8; ++i) pack_tile(i, cb_or);
        tile_regs_release();
        cb_push_back(cb_or, 8);
    }
    cb_wait_front(cb_or, KT);
    reconfig_full_operand(cb_r, cb_or);
    pack_reconfig_data_format(cb_o);
    matmul_init(cb_or, cb_r, 0);
    rotate(cb_or, cb_o, 1 + RT);
    cb_pop_front(cb_or, KT); cb_pop_front(cb_p, ST); cb_pop_front(cb_qr, KT); cb_pop_front(cb_r, 1 + 2 * RT);
    cb_pop_front(cb_m, ST); cb_pop_front(cb_sel, 1); cb_pop_front(cb_s, 1); cb_pop_front(cb_k, ST * KT);
}
