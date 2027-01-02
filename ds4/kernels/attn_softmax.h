// Softmax over the columns of ST + 1 half tiles side by side in DEST (16 rows, fp32), in the SFPU. One SFPLOAD covers 4 rows x 8
// columns of one parity: lanewise over (tiles x 2 faces x 2 parities), then 7 lane rotations fold the 8 lanes into all 8.
#pragma once
#ifdef TRISC_MATH
namespace attn {
template <uint32_t S, uint32_t V, typename F>
inline void each(F f) {                                 // strip S (4 rows): every DEST address of tiles 0..ST, faces 0 and 1
    if constexpr (V < 4 * (ST + 1)) {
        f.template operator()<(V / 4) * 64 + ((V >> 1) & 1) * 16 + S * 4 + (V & 1) * 2>();
        each<S, V + 1>(f);
    }
}
constexpr uint32_t L0 = p_sfpu::LREG0, L1 = p_sfpu::LREG1, L2 = p_sfpu::LREG2, L3 = p_sfpu::LREG3, L4 = p_sfpu::LREG4, L5 = p_sfpu::LREG5,
                   L6 = p_sfpu::LREG6, ONE = p_sfpu::LCONST_1, ZERO = p_sfpu::LCONST_0;
inline void ror1(uint32_t n) { for (uint32_t i = 0; i < n; ++i) { TTI_SFPSHFT2(0, L1, L1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1); TTI_SFPNOP; } }
template <uint32_t S>
inline void sub_max() {                                 // x -= max(x)
    TTI_SFPLOAD(L0, 3, ADDR_MOD_7, S * 4);
    each<S, 1>([]<uint32_t A>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPSWAP(0, L0, L1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX); TTI_SFPNOP; });
    for (uint32_t n = 1; n < 8; n *= 2) {
        TTI_SFPMOV(0, L0, L1, 0); ror1(n);
        TTI_SFPSWAP(0, L0, L1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX); TTI_SFPNOP;
    }
    each<S, 0>([]<uint32_t A>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPMAD(L0, p_sfpu::LCONST_neg1, L1, L1, 0); TTI_SFPNOP; TTI_SFPSTORE(L1, 3, ADDR_MOD_7, A); });
}
template <uint32_t S>
inline void div_sum() {
    TTI_SFPLOADI(L0, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    each<S, 0>([]<uint32_t A>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPADD(L0, ONE, L1, L0, 0); TTI_SFPNOP; });
    for (uint32_t n = 1; n < 8; n *= 2) {
        TTI_SFPMOV(0, L0, L1, 0); ror1(n);
        TTI_SFPADD(L0, ONE, L1, L0, 0); TTI_SFPNOP;
    }
    TTI_SFPARECIP(0, L0, L2, sfpi::SFPARECIP_MOD1_RECIP);
    TTI_SFPMAD(L0, L2, ONE, L3, 1); TTI_SFPNOP; TTI_SFPMAD(L2, L3, L2, L2, 0); TTI_SFPNOP;
    TTI_SFPMAD(L0, L2, ONE, L3, 1); TTI_SFPNOP; TTI_SFPMAD(L2, L3, L2, L2, 0); TTI_SFPNOP;
    each<S, 0>([]<uint32_t A>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPMUL(L1, L2, ZERO, L1, 0); TTI_SFPNOP; TTI_SFPSTORE(L1, 3, ADDR_MOD_7, A); });
}
inline void scale_logits() {                            // tiles 0..ST - 1 only: the sink logit is not scaled
    TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_UPPER, SCALE_HI); TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_LOWER, SCALE_LO);
    auto f = []<uint32_t A>() { if constexpr (A < ST * 64) { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPMUL(L1, L2, ZERO, L1, 0); TTI_SFPNOP; TTI_SFPSTORE(L1, 3, ADDR_MOD_7, A); } };
    each<0, 0>(f); each<1, 0>(f); each<2, 0>(f); each<3, 0>(f);
}
inline void before_exp() { sub_max<0>(); sub_max<1>(); sub_max<2>(); sub_max<3>(); }
inline void after_exp() { div_sum<0>(); div_sum<1>(); div_sum<2>(); div_sum<3>(); }
}  // namespace attn
#endif
