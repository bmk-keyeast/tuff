// Shared by the attention readers: the rotation tiles of a position, built on the card from a cos / sin table row.
#pragma once
#include "api/dataflow/dataflow_api.h"
// position of row t. BLOCK (draft layers): rows 0 .. BLOCK - 1 are drafts behind the a main tokens that count, the rows after them those main tokens, from p0 on
inline uint32_t position(uint32_t p0, uint32_t a, uint32_t t) {
#ifdef BLOCK
    return t < BLOCK ? p0 + a + t : p0 + t - BLOCK;
#else
    return p0 + t;
#endif
}
inline uint32_t bf16(uint32_t u) { return (u + 0x7FFF + ((u >> 16) & 1)) >> 16; }
inline void zero(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t i = 0; i < bytes; i += MEM_ZEROS_SIZE) noc_async_read(z, addr + i, MEM_ZEROS_SIZE);
}
// rotation tiles (zeroed before): [0] identity, [1..RT] R(p), [RT + 1 ..] R(p)^-1; x' = x @ R, 2x2 blocks [[c, s], [-s, c]]
template <uint32_t RT>
inline void rotation_tiles(uint32_t rb, uint32_t table_row) {
    volatile tt_l1_ptr uint16_t* R = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rb);
    const volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table_row);
    for (uint32_t i = 0; i < 16; ++i) { R[i * 17] = 0x3F80; R[768 + i * 17] = 0x3F80; }
    for (uint32_t r = 0; r < RT; ++r) {
        volatile tt_l1_ptr uint16_t* f = R + (1 + r) * 1024;
        volatile tt_l1_ptr uint16_t* v = R + (1 + RT + r) * 1024;
        for (uint32_t i = 0; i < 16; ++i) {                          // pair i: columns 2 i, 2 i + 1, inside face 0 or 3
            const uint32_t c = bf16(cs[r * 16 + i]), s = bf16(cs[RT * 16 + r * 16 + i]), n = s ^ 0x8000;
            const uint32_t j = (i & 7) * 2, o = (i < 8 ? 0 : 768) + j * 17;
            f[o] = c; f[o + 17] = c; f[o + 1] = s; f[o + 16] = n;
            v[o] = c; v[o + 17] = c; v[o + 1] = n; v[o + 16] = s;
        }
    }
}
