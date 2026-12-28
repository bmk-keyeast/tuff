// slots.h against a plain list of tokens: random passes and rollbacks, the caches simulated as "which position is in
// this slot". After every pass each query row must see exactly the committed positions in its window plus its own row,
// each once.   g++ -std=c++20 glimmer/slots_test.cpp && ./a.out
#include <algorithm>
#include <cstdio>
#include <random>

#include "slots.h"

using namespace glimmer;

static int fail(const char* what, int a, int b, int c) { printf("FAILED: %s (%d, %d, %d)\n", what, a, b, c); return 1; }

int main() {
    std::mt19937 rng(1);
    long passes = 0, compactions = 0;
    for (int run = 0; run < 60; run++) {
        const int window = run % 3 ? 32 * (1 + run % 5) : 48, ctx = 1024;
        const std::vector<int> win{window, 0};
        Slots s({Slots::fit((window + 31) / 32 + 1, 8), Slots::fit(ctx / 32, 8)});
        std::vector<std::vector<int>> held;                               // held[c][slot]: the position of the k/v lying there
        for (int r : s.ring) held.emplace_back(Slots::rows(r) * 32, -7);
        while (s.t < ctx - 32) {
            int n = s.t % 32 == 0 && rng() % 2 ? 32 : 1 + rng() % 16, j = 1 + rng() % n;
            if (run % 4 == 0) j = n;
            if (rng() % 8 == 0) n = 32 - s.t % 32, j = n;                 // a prompt chunk
            if (n == 32) j = n;                                           // whole rows only come from prompts
            if (s.must_compact(n)) {
                compactions++;
                std::vector<std::vector<int>> dest;
                const auto map = s.compact(dest);
                for (size_t c = 0; c < held.size(); c++) {
                    auto was = held[c];
                    for (int r = 0; r <= Slots::O; r++)
                        for (int i = 0; i < 32; i++) held[c][dest[c][r] * 32 + i] = map[r * 32 + i] < 0 ? -7 : was[map[r * 32 + i]];
                }
                if (s.must_compact(n)) return fail("still full after a compaction", run, s.t, n);
            }
            passes++;
            for (size_t c = 0; c < held.size(); c++) {
                const int own = s.row(c, n);
                for (int i = 0; i < 32; i++) held[c][own * 32 + i] = i < n ? s.t + i : -9;           // padding rows are garbage
                for (int block = 0; block < 2; block++) {                 // the pass; then the drafter's block in the scratch row
                    const int row = block ? s.scratch(c) : own, q0 = s.t, m = block ? 16 : n;
                    auto h = held[c];
                    if (block) for (int i = 0; i < 32; i++) h[row * 32 + i] = i < m ? s.t + i : -9;
                    std::vector<uint8_t> t(h.size() / 32 * 576);
                    mask_tiles(s.pos[c], q0, m, row, !block, win[c], t.data());
                    for (int i = 0; i < 32; i++) {
                        const int q = q0 + std::min(i, m - 1);
                        std::vector<int> seen, want;
                        for (size_t k = 0; k < h.size(); k++) {
                            const int f = i / 16 * 2 + (int)(k % 32) / 16, col = k % 16;
                            const uint8_t* e = &t[k / 32 * 576];
                            const int mant = e[64 + (f * 16 + i % 16) * 8 + col / 2] >> (col % 2 * 4) & 15;
                            if (mant && e[f * 16 + i % 16] != 147) return fail("mask exponent", run, i, (int)k);
                            if (!mant) seen.push_back(h[k]);
                        }
                        for (int p = win[c] ? std::max(0, q - win[c] + 1) : 0; p < q0; p++) want.push_back(p);
                        for (int p = q0; p < q0 + m; p++) if (block || p <= q) want.push_back(p);
                        std::sort(seen.begin(), seen.end());
                        if (seen != want) return fail("a query sees the wrong keys", run, s.t, i);
                    }
                }
            }
            s.commit(n, j);
        }
    }
    printf("slots: %ld passes, %ld compactions, every query sees exactly its window\n", passes, compactions);
}
