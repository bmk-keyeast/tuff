// Hyper-connection coefficients in the SFPU, for up to 8 tokens at once (one token per even DEST column c).
// DEST tile, fp32:  face 0, row 4 j + k, column 2 c : comb logit [j, k] minus its row maximum  -> Sinkhorn-normalised comb
//                   face 1, row i     , column 2 c : -(pre logit i)   -> sigmoid + eps
//                   face 1, row 4 + i , column 2 c : -(post logit i)  -> 2 sigmoid
// One LREG holds 4 DEST rows x 8 columns, so comb loads as LREG j = row j, lane group k. SFPTRANSP swaps the two axes: row
// sums and column sums are both lanewise sums of LREG0..3 and nothing is shuffled. All 20 iterations stay in registers.
#pragma once
#ifdef TRISC_MATH
namespace hc {
constexpr uint32_t L0 = p_sfpu::LREG0, L1 = p_sfpu::LREG1, L2 = p_sfpu::LREG2, L3 = p_sfpu::LREG3, L4 = p_sfpu::LREG4, L5 = p_sfpu::LREG5,
                   L6 = p_sfpu::LREG6, ONE = p_sfpu::LCONST_1, ZERO = p_sfpu::LCONST_0, LEPS = p_sfpu::LREG13;
inline void recip_l4_to_l5() {                          // 7-bit estimate, two Newton steps: full fp32 mantissa
    TTI_SFPARECIP(0, L4, L5, sfpi::SFPARECIP_MOD1_RECIP);
    TTI_SFPMAD(L4, L5, ONE, L6, 1);  TTI_SFPNOP;        // L6 = 1 - L4 L5
    TTI_SFPMAD(L5, L6, L5, L5, 0);   TTI_SFPNOP;
    TTI_SFPMAD(L4, L5, ONE, L6, 1);  TTI_SFPNOP;
    TTI_SFPMAD(L5, L6, L5, L5, 0);   TTI_SFPNOP;
}
inline void normalise() {                               // L0..3 /= (L0 + L1 + L2 + L3 + eps)
    TTI_SFPADD(L0, ONE, L1, L4, 0);
    TTI_SFPADD(L2, ONE, L3, L5, 0);  TTI_SFPNOP;
    TTI_SFPADD(L4, ONE, L5, L4, 0);  TTI_SFPNOP;
    TTI_SFPADD(L4, ONE, LEPS, L4, 0); TTI_SFPNOP;
    recip_l4_to_l5();
    TTI_SFPMUL(L0, L5, ZERO, L0, 0);
    TTI_SFPMUL(L1, L5, ZERO, L1, 0);
    TTI_SFPMUL(L2, L5, ZERO, L2, 0);
    TTI_SFPMUL(L3, L5, ZERO, L3, 0); TTI_SFPNOP;
}
inline void coefficients() {
    TTI_SFPLOADI(L0, sfpi::SFPLOADI_MOD0_UPPER, 0x3586); TTI_SFPLOADI(L0, sfpi::SFPLOADI_MOD0_LOWER, 0x37BD);   // 1e-6
    TTI_SFPCONFIG(0, 13, 0);                            // LREG13 = eps
    TTI_SFPLOAD(L0, 3, ADDR_MOD_7, 0); TTI_SFPLOAD(L1, 3, ADDR_MOD_7, 4); TTI_SFPLOAD(L2, 3, ADDR_MOD_7, 8); TTI_SFPLOAD(L3, 3, ADDR_MOD_7, 12);
    for (uint32_t i = 0; i < 20; ++i) {
        TTI_SFPTRANSP(0, 0, 0, 0);                      // LREG k, lane group j
        normalise();                                    // rows
        if (i == 0) {                                   // softmax + eps: these 1e-6 grow to 1e-2 over the iterations
            TTI_SFPADD(L0, ONE, LEPS, L0, 0); TTI_SFPADD(L1, ONE, LEPS, L1, 0);
            TTI_SFPADD(L2, ONE, LEPS, L2, 0); TTI_SFPADD(L3, ONE, LEPS, L3, 0); TTI_SFPNOP;
        }
        TTI_SFPTRANSP(0, 0, 0, 0);
        normalise();                                    // columns
    }
    TTI_SFPSTORE(L0, 3, ADDR_MOD_7, 0); TTI_SFPSTORE(L1, 3, ADDR_MOD_7, 4); TTI_SFPSTORE(L2, 3, ADDR_MOD_7, 8); TTI_SFPSTORE(L3, 3, ADDR_MOD_7, 12);
    TTI_SFPLOAD(L0, 3, ADDR_MOD_7, 16);                 // pre = 1 / (1 + e) + eps
    TTI_SFPADD(L0, ONE, ONE, L4, 0); TTI_SFPNOP;
    recip_l4_to_l5();
    TTI_SFPADD(L5, ONE, LEPS, L5, 0); TTI_SFPNOP;
    TTI_SFPSTORE(L5, 3, ADDR_MOD_7, 16);
    TTI_SFPLOAD(L0, 3, ADDR_MOD_7, 20);                 // post = 2 / (1 + e)
    TTI_SFPADD(L0, ONE, ONE, L4, 0); TTI_SFPNOP;
    recip_l4_to_l5();
    TTI_SFPADD(L5, ONE, L5, L5, 0); TTI_SFPNOP;
    TTI_SFPSTORE(L5, 3, ADDR_MOD_7, 20);
}
// Column sums of a fp32 DEST tile (32 rows) into row 0, in fp32. srcA would cut the partial sums to 10 mantissa bits.
template <uint32_t C>
inline void column_group() {                            // C: 0, 2 = face 0/2 even, odd columns; 16, 18 = face 1/3
    TTI_SFPLOAD(L0, 3, ADDR_MOD_7, C);      TTI_SFPLOAD(L1, 3, ADDR_MOD_7, C + 4);
    TTI_SFPLOAD(L2, 3, ADDR_MOD_7, C + 8);  TTI_SFPLOAD(L3, 3, ADDR_MOD_7, C + 12);
    TTI_SFPLOAD(L4, 3, ADDR_MOD_7, C + 32); TTI_SFPADD(L0, ONE, L4, L0, 0);
    TTI_SFPLOAD(L5, 3, ADDR_MOD_7, C + 36); TTI_SFPADD(L1, ONE, L5, L1, 0);
    TTI_SFPLOAD(L4, 3, ADDR_MOD_7, C + 40); TTI_SFPADD(L2, ONE, L4, L2, 0);
    TTI_SFPLOAD(L5, 3, ADDR_MOD_7, C + 44); TTI_SFPADD(L3, ONE, L5, L3, 0); TTI_SFPNOP;
    for (uint32_t i = 0; i < 2; ++i) {                  // 4 registers -> 1, then 4 lane groups -> 1
        TTI_SFPADD(L0, ONE, L1, L0, 0); TTI_SFPADD(L2, ONE, L3, L2, 0); TTI_SFPNOP;
        TTI_SFPADD(L0, ONE, L2, L0, 0); TTI_SFPNOP;
        if (i == 0) { TTI_SFPTRANSP(0, 0, 0, 0); }      // lane group g of L0 -> group 0 of Lg
    }
    TTI_SFPSTORE(L0, 3, ADDR_MOD_7, C);
}
inline void column_sums() { column_group<0>(); column_group<2>(); column_group<16>(); column_group<18>(); }
}  // namespace hc
#endif
