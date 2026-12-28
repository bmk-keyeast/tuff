// float weights W [out, in] (torch layout) -> the card's tiles of W^T [in, out], block float with 3 or 7 mantissa bits.
//
// A 32x32 tile is 4 faces of 16x16; each face row (one input j, 16 consecutive outputs) shares one exponent. Per tile:
// 64 exponents (face 0 rows 0..15, face 1, ...), then the values row-major, sign-magnitude, element 0 in the low bits.
// `choose` also tries the next lower exponent per block (finer steps, the largest values clip) and keeps the one with
// the smaller squared error: the format is the same, only who picks the exponent changes.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace glimmer {

inline size_t tile_bytes(int mb) { return 64 + 1024 * (mb + 1) / 8; }

// w: rows [r0, r0 + 16) of W, `in` floats each (rows past the end of W: pass zeros). p = r0 / 16, TO = tiles across out.
inline void pack16(const float* w, int in, int p, int TO, int mb, bool choose, uint8_t* dst) {
    const int to = p / 2, tc = p % 2, top = (1 << mb) - 1, per = mb == 3 ? 2 : 1;
    const size_t tile = tile_bytes(mb), row = 16 / per;
    for (int j = 0; j < in; j++) {
        float a = 0, v[16];
        for (int i = 0; i < 16; i++) a = std::fmax(a, std::fabs(v[i] = w[(size_t)i * in + j]));
        uint8_t* t = dst + (size_t)(j / 32 * TO + to) * tile;
        const int f = 2 * ((j % 32) / 16) + tc, r = j % 16;
        uint8_t* d = t + 64 + (f * 16 + r) * row;
        if (!(a > 1e-30f)) { t[f * 16 + r] = 0; std::memset(d, 0, row); continue; }
        int e = std::ilogb(a), q[16];
        float err = 0;
        for (int de = 0; de <= (choose ? 1 : 0); de++) {
            const float inv = std::ldexp(1.0f, mb - 1 - (e - de)), step = 1 / inv;
            float s = 0;
            int c[16];
            for (int i = 0; i < 16; i++) {
                float x = std::nearbyint(v[i] * inv);
                x = std::fmin(std::fmax(x, (float)-top), (float)top);
                c[i] = (int)x;
                s += (x * step - v[i]) * (x * step - v[i]);
            }
            if (de == 0 || s < err) { err = s; std::memcpy(q, c, sizeof q); t[f * 16 + r] = (uint8_t)(e - de + 127); }
        }
        for (int i = 0; i < 16; i++) q[i] = q[i] < 0 ? (top + 1) | -q[i] : q[i];
        if (mb == 3) for (int k = 0; k < 8; k++) d[k] = (uint8_t)(q[2 * k] | q[2 * k + 1] << 4);
        else for (int k = 0; k < 16; k++) d[k] = (uint8_t)q[k];
    }
}

// rows(r, n, buf): rows [r, r + n) of W as floats. Outputs are padded with zeros to N (a multiple of 32).
template <class Rows>
std::vector<uint32_t> pack_tiles(int out, int in, int N, int mb, bool choose, const Rows& rows) {
    if (in % 32 || N % 32 || N < out) throw std::runtime_error("pack_tiles: not whole tiles");
    std::vector<uint32_t> dst((size_t)(in / 32) * (N / 32) * tile_bytes(mb) / 4);
#pragma omp parallel
    {
        std::vector<float> buf((size_t)16 * in);
#pragma omp for schedule(dynamic, 8)
        for (int p = 0; p < N / 16; p++) {
            const int n = std::max(0, std::min(16, out - 16 * p));
            std::fill(buf.begin(), buf.end(), 0.0f);
            if (n) rows(16 * p, n, buf.data());
            pack16(buf.data(), in, p, N / 32, mb, choose, (uint8_t*)dst.data());
        }
    }
    return dst;
}

}  // namespace glimmer
