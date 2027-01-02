// FP4 (e2m1) -> float on Blackhole with one SFPU instruction per 32 elements.
//
// The checkpoint's FP4 code is  s | c (3 bits) ; a BFP4 datum is  s | magnitude (3 bits).  Unpacking the raw codes as
// BFP4 therefore gives s * c (times the shared exponent). The FP4 value of c = 0..7 is 0 .5 1 1.5 2 3 4 6, which is
// piecewise linear in c, and with x = c / 4 the pieces line up with SFPLUTFP32's fixed ranges (TABLE1):
//     x in [0, .5) [.5, 1)   value = 2x          (c = 0..3)
//     x in [1, 1.5)          value = 4x - 2      (c = 4, 5)
//     x in [1.5, 2)          value = 8x - 8      (c = 6, 7)
// SGN_RETAIN copies the sign. 3 instructions (load, LUT, store) per 32 elements.
#pragma once
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
namespace fp4 {
constexpr uint32_t f16(uint32_t e_biased, uint32_t s = 0) { return (s << 15) | (e_biased << 10); }  // +-2^(e-15)
constexpr uint32_t ZERO = 0x7C00;  // exponent 31 decodes to 0
inline void lut_init() {
    // slopes: L0 = {[0,.5): 2, [.5,1): 2}, L1 = {4, 8}, L2 unused ranges -> 8
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, f16(16)); TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, f16(16));
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, f16(17)); TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, f16(18));
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, f16(18)); TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, f16(18));
    // intercepts: L4 = {0, 0}, L5 = {-2, -8}, L6 = {-8, -8}
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_LOWER, ZERO); TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_UPPER, ZERO);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_LOWER, f16(16, 1)); TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, f16(18, 1));
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, f16(18, 1)); TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, f16(18, 1));
}
template <uint32_t A>
inline void pairs() {  // two vectors per step so the LUT's 2-cycle latency is hidden by the next load
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, A);
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);                // TABLE1 | SGN_RETAIN
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, A + 2);
    TTI_SFPSTORE(p_sfpu::LREG7, 0, ADDR_MOD_7, A);
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG7, 0, ADDR_MOD_7, A + 2);
    if constexpr (A + 4 < 64) { pairs<A + 4>(); }
}
inline void lut_body() { pairs<0>(); }

// The same with SFPLOADMACRO: one instruction per 32 elements. Macro 0 = load L3, next cycle LUT(L3) -> LReg16 (MAD unit),
// STORE_DELAY cycles later store LReg16 to the address that was loaded.
#ifndef STORE_DELAY
#define STORE_DELAY 2
#endif
inline void lut_macro_init() {
    lut_init();
    TTI_SFPLUTFP32(12, 6);                                   // VD 12: recorded as instruction template 0
    constexpr uint32_t mad = 0x40 | 4, store = 0x40 | (STORE_DELAY << 3) | 3;
    // SFPCONFIG takes its 32-bit value from LReg0, which is also a slope register: reloaded at the end
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, mad << 8);            // {MAD, Simple}
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, store << 8);          // {Store, Round}
    TTI_SFPCONFIG(0, 4, 0);                                  // sequence 0
    TTI_SFPCONFIG(0x10, 8, 1);                               // Misc: macro 0 stores with the load's format; delays in cycles
    TTI_SFPNOP;
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, f16(16)); TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, f16(16));
}
template <uint32_t A, uint32_t END>
inline void macro_run() {
    TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_7, A);
    if constexpr (A + 2 < END) { macro_run<A + 2, END>(); }
}
template <uint32_t TILES>
inline void lut_macro_body() {
    macro_run<0, 64>();
    if constexpr (TILES > 1) macro_run<64, 128>();
    if constexpr (TILES > 2) macro_run<128, 192>();
    if constexpr (TILES > 3) macro_run<192, 256>();
    if constexpr (TILES > 4) macro_run<256, 320>();
    if constexpr (TILES > 5) macro_run<320, 384>();
    if constexpr (TILES > 6) macro_run<384, 448>();
    if constexpr (TILES > 7) macro_run<448, 512>();
    TTI_SFPNOP; TTI_SFPNOP; TTI_SFPNOP; TTI_SFPNOP;
}
}  // namespace fp4
#endif
