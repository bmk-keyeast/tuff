// GEMV on the checkpoint's own number formats. A unit is one output tile: y[col] = sum_k x[k] @ W[slot][k], W's tiles kept
// in the checkpoint's [out, in] order and transposed on unpack. The format is chosen per slot:
//   slot <  S8: FP4. KT packed tiles are decoded to bfp8 in L1 (fp4_lut.h), then multiplied. (An exponent group of 16
//               lies inside one FP4 scale group of 32, so bfp8 holds the values exactly.)
//   slot >= S8: FP8 (e4m3), read by the unpacker as it is. e4m3 enters srcA with a 5-bit exponent (bias 15), x srcB with
//               an 8-bit one (bias 127): products come out times 2^112, and the finished tile is multiplied once by
//               SCALE_BF16 = 2^-112 * (the matrix's common scale) * 2^XS. x comes in times 2^-XS: 2^112 leaves little room below
//               fp32's limit. SCALE4_BF16 = 2^XS undoes that for the FP4 slots.
// LoFi uses 5 significant bits of srcA; FP4 has 2 and e4m3 has 4, so the weights enter the product exactly.
// HiFi3 (the default) adds the low bit of x that LoFi drops: +2 % time, a third of the error (S21).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#if defined(ADD_BASE) || defined(PARTS)
#include "api/compute/eltwise_binary_sfpu.h"
#endif
#include "fp4_lut.h"
#ifdef TRISC_UNPACK
inline void force_exp(uint32_t on) {   // on: unpacker 0 uses exponent 127 for every group and expects no exponent section
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(127);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(on);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
}
#endif
#if defined(TRISC_MATH) && (defined(SCALE_BF16) || defined(SCALE4_BF16))
template <uint32_t A>
inline void rescale_body() {                       // rows 0..15 (faces 0 and 1) of DEST tile 0
    TTI_SFPLOAD(p_sfpu::LREG0, 3, ADDR_MOD_7, A);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG0, 3, ADDR_MOD_7, A);
    if constexpr (A + 2 < 32) rescale_body<A + 2>();
}
template <uint32_t S>
inline void rescale() {                            // L0-L2 and L4-L6 hold the FP4 table: only L0 is saved
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG7, 0);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_FLOATB, S);
    rescale_body<0>();
    TTI_SFPMOV(0, p_sfpu::LREG7, p_sfpu::LREG0, 0);
}
#endif
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0), NT = get_compile_time_arg_val(1), XT = get_compile_time_arg_val(2);
    constexpr uint32_t B = get_compile_time_arg_val(3), S8 = get_compile_time_arg_val(4), OWNX = get_compile_time_arg_val(5);
    constexpr uint32_t cb_x = 0, cb_w = 1, cb_raw = 4, cb_dec = 5, cb_w8 = 7, cb_out = 16;
    constexpr uint32_t cb_first = S8 ? cb_dec : cb_w8;
    compute_kernel_hw_startup(cb_first, cb_x, cb_out);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(fp4::lut_macro_init)));
    cb_wait_front(8, 1);                              // the plan, from the reader
    const uint32_t u0 = read_tile_value(8, 0, 0), nu = read_tile_value(8, 0, 1), used = read_tile_value(8, 0, 2);
    cb_pop_front(8, 1);
    auto phys = [&](uint32_t l) { return l < used ? l : S8 + l - used; };
    uint32_t l = u0 / NT, col = u0 % NT, slot = phys(l), left = nu;
    constexpr uint32_t NX = OWNX ? OWNX : 1;
    uint32_t xoff = l % NX * KT, xn = KT;       // OWNX: number of x buffers; slot l's x sits in buffer l % OWNX; xn: tiles pushed so far
    auto wait_x = [&](uint32_t n) { cb_wait_front(cb_x, OWNX ? xn : n); };
    bool fp8_ready = false;
    auto next = [&]() {
        --left;
        if (++col == NT) {
            col = 0; slot = phys(++l);
            if constexpr (OWNX > 0) { xoff = l % NX * KT; if (left) xn += KT; }
        }
    };
#ifdef PARTS
    if (nu) {                                         // this core's part of the input for one output tile; part 0 adds the others' partial sums (fp32, CB 10), which they send from CB 11
        const uint32_t part = get_arg_val<uint32_t>(0) % PARTS, k0 = part * (KT / 4) / PARTS * 4, k1 = (part + 1) * (KT / 4) / PARTS * 4;
        matmul_init(cb_x, cb_w8, 1);
        tile_regs_acquire();
        for (uint32_t k = k0; k < k1; k += 4) {
            cb_wait_front(cb_x, k + 4);
            cb_wait_front(cb_w8, 4);
            for (uint32_t i = 0; i < 4; ++i) matmul_tiles(cb_x, cb_w8, k + i, i, 0);
            cb_pop_front(cb_w8, 4);
        }
        if (part == 0) {
            cb_wait_front(10, PARTS - 1);
            reconfig_full_operand_srca(10);
            copy_init(10);
            add_binary_tile_init();
            for (uint32_t i = 0; i < PARTS - 1; ++i) { copy_tile(10, i, 1); add_binary_tile(0, 1, 0); }
            MATH((_llk_math_eltwise_unary_sfpu_params_(rescale<SCALE_BF16>, 0, VectorMode::RC_custom)));
        }
        tile_regs_commit();
        const uint32_t to = part ? 11 : cb_out;
        if (part) { pack_reconfig_data_format(11); pack_init(11); }
        cb_reserve_back(to, 1);
        tile_regs_wait();
        pack_tile(0, to);
        tile_regs_release();
        cb_push_back(to, 1);
        if (part == 0) cb_pop_front(10, PARTS - 1);
    }
    const uint32_t units = 0;
#else
    const uint32_t units = nu;
#endif
    for (uint32_t u = 0; u < units; ++u) {
#ifdef SCALE_BF16
        if (slot >= S8) {                            // FP8 slots come last: set up once
            if (!fp8_ready) {
                if constexpr (S8 > 0) {
                    reconfig_full_operand(cb_w8, cb_x);
                    pack_reconfig_data_format(cb_out);
                    pack_init(cb_out);
                }
                matmul_init(cb_x, cb_w8, 1);
                fp8_ready = true;
            }
            tile_regs_acquire();
            for (uint32_t k = 0; k < KT; k += 4) {
                wait_x(k + 4);
                cb_wait_front(cb_w8, 4);
                for (uint32_t i = 0; i < 4; ++i) matmul_tiles(cb_x, cb_w8, xoff + k + i, i, 0);
                cb_pop_front(cb_w8, 4);
            }
#ifdef ADD_BASE                                          // DraftHead: plus a finished tile (bf16, CB 12)
            cb_wait_front(12, 1);
            reconfig_data_format_srca(cb_w8, 12);
            copy_init(12); copy_tile(12, 0, 1);
            add_binary_tile_init(); add_binary_tile(0, 1, 0);
            reconfig_data_format_srca(12, cb_w8);
            matmul_init(cb_x, cb_w8, 1);
#else
            MATH((_llk_math_eltwise_unary_sfpu_params_(rescale<SCALE_BF16>, 0, VectorMode::RC_custom)));
#endif
            tile_regs_commit();
#ifdef ADD_BASE
            cb_pop_front(12, 1);
#endif
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
            next();
            continue;
        }
#endif
        if constexpr (S8 > 0) {
        // --- decode
        reconfig_full_operand_srca(cb_w);
        pack_reconfig_data_format(cb_raw);
        pack_init(cb_raw);                           // 4 faces
        copy_init(cb_w);
        UNPACK((force_exp(1)));
        for (uint32_t k = 0; k < KT; k += B) {
            cb_wait_front(cb_w, B);
            cb_reserve_back(cb_raw, B);
            tile_regs_acquire();
            for (uint32_t i = 0; i < B; ++i) copy_tile(cb_w, i, i);
#ifndef NO_LUT
            MATH((_llk_math_eltwise_unary_sfpu_params_(fp4::lut_macro_body<B>, 0, VectorMode::RC_custom)));
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < B; ++i) pack_tile(i, cb_raw);
            tile_regs_release();
            cb_push_back(cb_raw, B);
            cb_pop_front(cb_w, B);
        }
        UNPACK((force_exp(0)));
        // --- matmul
        reconfig_full_operand(cb_dec, cb_x);         // srcA = in1 (weights), srcB = in0 (x, 2 faces): format and geometry
        pack_reconfig_data_format(cb_out);
        pack_init(cb_out);                           // 2 faces
        matmul_init(cb_x, cb_dec, 1);
        wait_x(KT);
        cb_wait_front(cb_dec, KT);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
#ifndef NO_MM
        for (uint32_t k = 0; k < KT; ++k) matmul_tiles(cb_x, cb_dec, xoff + k, k, 0);
#endif
#ifdef SCALE4_BF16
        MATH((_llk_math_eltwise_unary_sfpu_params_(rescale<SCALE4_BF16>, 0, VectorMode::RC_custom)));
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_dec, KT);
        next();
        }
    }
    constexpr uint32_t XN = OWNX ? OWNX * KT : KT;
    cb_wait_front(cb_x, XN); cb_pop_front(cb_x, XN);
}
