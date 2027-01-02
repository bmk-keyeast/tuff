// Window attention for 16 heads of one token: q' = q R(p), softmax([q' K^T * scale + mask, sink]) V, then R(p)^-1. fp32 DEST, full
// sync (8 tiles), so all logits of 16 heads stay in DEST from the first product to the last division.
// NF > 0: NF far cores do the same over other rows (FAR: no sink, no new KV row, rows arrive row-major and are tilized here);
// the hub then adds the NF + 1 partial results with their softmax weights (attn_softmax.h).
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifndef NF
#define NF 0
#endif
constexpr uint32_t cb_q = 0, cb_r = 1, cb_k = 2, cb_m = 3, cb_s = 4, cb_kv = 5, cb_qr = 8, cb_p = 9, cb_or = 10, cb_sel = 11, cb_kvr = 16, cb_o = 17;
constexpr uint32_t KT = get_compile_time_arg_val(0), ST = get_compile_time_arg_val(1), RT = get_compile_time_arg_val(2);
#ifdef FAR
constexpr bool FARC = true;
#include "api/compute/tilize.h"
#else
constexpr bool FARC = false;
#endif
constexpr uint32_t NCOL = ST + (FARC ? 0 : 1);        // columns of the softmax in tiles; the hub's last one is the sink
constexpr uint32_t cb_ms = 12, cb_msf = 13, cb_orf = 14, cb_rm = 15, cb_w = 18, cb_res = 19;
#include "attn_softmax.h"
// out[k] = in[k] @ R[k, k]: the rotation only has diagonal tiles; r0 = first tile of R or R^-1
template <bool OUT = false>
inline void rotate(uint32_t in, uint32_t out, uint32_t r0) {
    for (uint32_t k0 = 0; k0 < KT; k0 += 8) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 8; ++i) matmul_tiles(in, cb_r, k0 + i, k0 + i < KT - RT ? 0 : r0 + k0 + i - (KT - RT), i);
#ifdef OUT_BITS
        if constexpr (OUT) {                         // the output goes into an FP8 GEMV: see NativeGemv, xs
            for (uint32_t i = 0; i < 8; ++i) mul_unary_tile(i, OUT_BITS);
            matmul_init(in, cb_r, 0);                // the scalar op leaves the matmul's address modes changed
        }
#endif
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
#ifdef FAR
    reconfig_full_operand_srca(cb_rm);
    pack_reconfig_data_format(cb_k);
    tilize_init(cb_rm, KT, cb_k);
    for (uint32_t j = 0; j < ST; ++j) {
        cb_wait_front(cb_rm, KT); cb_reserve_back(cb_k, KT);
        tilize_block(cb_rm, KT, cb_k);
        cb_push_back(cb_k, KT); cb_pop_front(cb_rm, KT);
    }
    tilize_uninit(cb_rm, cb_k);
    pack_init(cb_p);
#endif
    cb_wait_front(cb_qr, KT); cb_wait_front(cb_m, ST); cb_wait_front(cb_sel, 1); if (!FARC) cb_wait_front(cb_s, 1); cb_wait_front(cb_k, ST * KT);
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
#ifndef FAR
    reconfig_full_operand_srca(cb_s);
    copy_init(cb_s);
    copy_tile(cb_s, 0, ST);
#endif
    MATH((_llk_math_eltwise_unary_sfpu_params_(attn::before_exp, 0, VectorMode::RC_custom)));
    for (uint32_t j = 0; j < NCOL; ++j) exp_tile<false>(j, VectorMode::R);
    MATH((_llk_math_eltwise_unary_sfpu_params_(attn::after_exp, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    pack_reconfig_data_format(cb_p);
    cb_reserve_back(cb_p, ST);
    tile_regs_wait();
    for (uint32_t j = 0; j < ST; ++j) pack_tile(j, cb_p);
    if constexpr (NF > 0) { cb_reserve_back(cb_ms, 1); pack_tile(NCOL, cb_ms); }         // both fp32
    tile_regs_release();
    cb_push_back(cb_p, ST);
    if constexpr (NF > 0) cb_push_back(cb_ms, 1);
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
#ifndef FAR
    constexpr uint32_t cb_y = NF > 0 ? cb_res : cb_or;
#if NF > 0
    cb_wait_front(cb_or, KT); cb_wait_front(cb_ms, 1); cb_wait_front(cb_msf, NF); cb_wait_front(cb_orf, NF * KT);
    reconfig_full_operand_srca(cb_ms);
    copy_init(cb_ms);
    tile_regs_acquire();
    copy_tile(cb_ms, 0, 0);
    for (uint32_t i = 0; i < NF; ++i) copy_tile(cb_msf, i, 1 + i);
    MATH((_llk_math_eltwise_unary_sfpu_params_(attn::weights_before_exp, 0, VectorMode::RC_custom)));
    for (uint32_t i = 0; i < NF + 1; ++i) exp_tile<false>(i, VectorMode::R);
    MATH((_llk_math_eltwise_unary_sfpu_params_(attn::weights_after_exp, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    cb_reserve_back(cb_w, 2);
    tile_regs_wait();
    pack_tile(0, cb_w); pack_tile(1, cb_w);
    tile_regs_release();
    cb_push_back(cb_w, 2);
    cb_wait_front(cb_w, 2);
    for (uint32_t k = 0; k < KT; ++k) {
        tile_regs_acquire();
        copy_tile(cb_w, 0, 0); copy_tile(cb_w, 1, 1);
        copy_tile(cb_or, k, 2);
        for (uint32_t i = 0; i < NF; ++i) copy_tile(cb_orf, i * KT + k, 3 + i);
        MATH((_llk_math_eltwise_unary_sfpu_params_(attn::combine, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        cb_reserve_back(cb_res, 1);
        tile_regs_wait();
        pack_tile(2, cb_res);
        tile_regs_release();
        cb_push_back(cb_res, 1);
    }
    cb_pop_front(cb_w, 2); cb_pop_front(cb_or, KT); cb_pop_front(cb_ms, 1); cb_pop_front(cb_msf, NF); cb_pop_front(cb_orf, NF * KT);
#endif
    cb_wait_front(cb_y, KT);
    reconfig_full_operand(cb_r, cb_y);
    pack_reconfig_data_format(cb_o);
    matmul_init(cb_y, cb_r, 0);
#ifdef OUT_BITS
    binop_with_scalar_tile_init();
#endif
    rotate<true>(cb_y, cb_o, 1 + RT);
    cb_pop_front(cb_y, KT); cb_pop_front(cb_s, 1);
#endif
    cb_pop_front(cb_p, ST); cb_pop_front(cb_qr, KT); cb_pop_front(cb_r, 1 + 2 * RT);
    cb_pop_front(cb_m, ST); cb_pop_front(cb_sel, 1); cb_pop_front(cb_k, ST * KT);
}
