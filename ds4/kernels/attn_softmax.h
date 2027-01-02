// Softmax over the columns of ST + 1 half tiles side by side in DEST (16 rows, fp32), in the SFPU. One SFPLOAD covers 4 rows x 8
// columns of one parity: lanewise over (tiles x 2 faces x 2 parities), then 7 lane rotations fold the 8 lanes into all 8.
#pragma once
#ifdef TRISC_MATH
// NF > 0 (far cores): the softmax runs over blocks of rows on several cores. Each leaves exp(x - m) undivided and keeps its max m
// and its sum S in a tile of their own (face 0: m in the even, S in the odd columns); combine_weights turns all (m, S) into
// w_i = exp(m_i - M) / sum_j exp(m_j - M) S_j, and the output is sum_i w_i O_i.
namespace attn {
template <uint32_t S, uint32_t V, typename F>
inline void each(F f) {                                 // strip S (4 rows): every DEST address of tiles 0..NCOL - 1, faces 0 and 1
    if constexpr (V < 4 * NCOL) {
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
    if constexpr (NF > 0) TTI_SFPSTORE(L0, 3, ADDR_MOD_7, NCOL * 64 + S * 4);
    each<S, 0>([]<uint32_t A>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPMAD(L0, p_sfpu::LCONST_neg1, L1, L1, 0); TTI_SFPNOP; TTI_SFPSTORE(L1, 3, ADDR_MOD_7, A); });
}
inline void recip() {                                   // L2 = 1 / L0
    TTI_SFPARECIP(0, L0, L2, sfpi::SFPARECIP_MOD1_RECIP);
    TTI_SFPMAD(L0, L2, ONE, L3, 1); TTI_SFPNOP; TTI_SFPMAD(L2, L3, L2, L2, 0); TTI_SFPNOP;
    TTI_SFPMAD(L0, L2, ONE, L3, 1); TTI_SFPNOP; TTI_SFPMAD(L2, L3, L2, L2, 0); TTI_SFPNOP;
}
template <uint32_t S>
inline void div_sum() {
    TTI_SFPLOADI(L0, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    each<S, 0>([]<uint32_t A>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPADD(L0, ONE, L1, L0, 0); TTI_SFPNOP; });
    for (uint32_t n = 1; n < 8; n *= 2) {
        TTI_SFPMOV(0, L0, L1, 0); ror1(n);
        TTI_SFPADD(L0, ONE, L1, L0, 0); TTI_SFPNOP;
    }
    if constexpr (NF > 0) { TTI_SFPSTORE(L0, 3, ADDR_MOD_7, NCOL * 64 + S * 4 + 2); return; }
    recip();
    each<S, 0>([]<uint32_t A>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPMUL(L1, L2, ZERO, L1, 0); TTI_SFPNOP; TTI_SFPSTORE(L1, 3, ADDR_MOD_7, A); });
}
inline void scale_logits() {                            // tiles 0..ST - 1 only: the sink logit is not scaled
    TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_UPPER, SCALE_HI); TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_LOWER, SCALE_LO);
    auto f = []<uint32_t A>() { if constexpr (A < ST * 64) { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, A); TTI_SFPMUL(L1, L2, ZERO, L1, 0); TTI_SFPNOP; TTI_SFPSTORE(L1, 3, ADDR_MOD_7, A); } };
    each<0, 0>(f); each<1, 0>(f); each<2, 0>(f); each<3, 0>(f);
}
inline void before_exp() { sub_max<0>(); sub_max<1>(); sub_max<2>(); sub_max<3>(); }
inline void after_exp() { div_sum<0>(); div_sum<1>(); div_sum<2>(); div_sum<3>(); }
// --- hub: DEST tiles 0..NF hold the blocks' (m, S) tiles
template <uint32_t I, uint32_t N, typename F>
inline void upto(F f) { if constexpr (I < N) { f.template operator()<I>(); upto<I + 1, N>(f); } }
template <uint32_t S>
inline void weights_a() {                               // m_i -> m_i - M (then exp_tile), S_i saved in face 2
    TTI_SFPLOAD(L0, 3, ADDR_MOD_7, S * 4);
    upto<1, NF + 1>([]<uint32_t I>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, I * 64 + S * 4); TTI_SFPSWAP(0, L0, L1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX); TTI_SFPNOP; });
    upto<0, NF + 1>([]<uint32_t I>() {
        TTI_SFPLOAD(L1, 3, ADDR_MOD_7, I * 64 + S * 4); TTI_SFPMAD(L0, p_sfpu::LCONST_neg1, L1, L1, 0); TTI_SFPNOP; TTI_SFPSTORE(L1, 3, ADDR_MOD_7, I * 64 + S * 4);
        TTI_SFPLOAD(L1, 3, ADDR_MOD_7, I * 64 + S * 4 + 2); TTI_SFPSTORE(L1, 3, ADDR_MOD_7, I * 64 + 32 + S * 4);
    });
}
constexpr uint32_t WA(uint32_t i, uint32_t S) { return (i / 4) * 64 + ((i >> 1) & 1) * 16 + S * 4 + (i & 1) * 2; }     // w_i: four per tile
template <uint32_t S>
inline void weights_b() {
    TTI_SFPLOADI(L0, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    upto<0, NF + 1>([]<uint32_t I>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, I * 64 + S * 4); TTI_SFPLOAD(L3, 3, ADDR_MOD_7, I * 64 + 32 + S * 4); TTI_SFPMAD(L1, L3, L0, L0, 0); TTI_SFPNOP; });
    recip();
    upto<0, NF + 1>([]<uint32_t I>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, I * 64 + S * 4); TTI_SFPMUL(L1, L2, ZERO, L1, 0); TTI_SFPNOP; TTI_SFPSTORE(L1, 3, ADDR_MOD_7, WA(I, S)); });
}
template <uint32_t S>
inline void combine_strip() {                           // tiles 0, 1: weights; 2 + i: O_i[k]; result in tile 2
    upto<0, 4>([]<uint32_t V>() {
        constexpr uint32_t A = (V >> 1) * 16 + S * 4 + (V & 1) * 2;
        TTI_SFPLOADI(L0, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        upto<0, NF + 1>([]<uint32_t I>() { TTI_SFPLOAD(L1, 3, ADDR_MOD_7, (2 + I) * 64 + A); TTI_SFPLOAD(L3, 3, ADDR_MOD_7, WA(I, S)); TTI_SFPMAD(L1, L3, L0, L0, 0); TTI_SFPNOP; });
        TTI_SFPSTORE(L0, 3, ADDR_MOD_7, 128 + A);
    });
}
inline void weights_before_exp() { weights_a<0>(); weights_a<1>(); weights_a<2>(); weights_a<3>(); }
inline void weights_after_exp() { weights_b<0>(); weights_b<1>(); weights_b<2>(); weights_b<3>(); }
inline void combine() { combine_strip<0>(); combine_strip<1>(); combine_strip<2>(); combine_strip<3>(); }
}  // namespace attn
#endif
