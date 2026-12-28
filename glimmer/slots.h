// Where the rows of a KV cache live. Attention does not care about the order of its keys, so a pass writes its whole tile
// row (32 tokens) into a free one and a mask says which rows count: rejected drafts cost nothing to drop, and no pass
// ever reads a tile back to change part of it. Every few passes a compaction gathers the committed rows.
//
//   tile rows of a cache:   [0] tail   [1 .. S] staging, one per pass   [S+1 .. S+R] dense: full rows, a ring   [last] scratch
//
// Committed positions [0, base) are in the dense ring (the last 32 R of them), then the tail, then the staging rows.
// All caches move in lockstep; they differ only in R (the window, or the whole context).
#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace glimmer {

struct Slots {
    static constexpr int S = 8, O = 5, B = 32;                            // staging rows; full rows a compaction can write
    std::vector<int> ring;                                                // R of each cache
    int t = 0, base = 0, used = 0;                                        // committed tokens; in dense rows; staging rows in use
    std::vector<std::vector<int>> pos;                                    // per cache: the position in every slot, -1 = nothing
    std::vector<int> pending;                                             // slots of the committed tokens past base, in order

    explicit Slots(std::vector<int> rings) : ring(std::move(rings)) { reset(); }
    void reset() {
        t = base = used = 0;
        pending.clear();
        pos.clear();
        for (int r : ring) pos.emplace_back(rows(r) * B, -1);
    }
    static int rows(int R) { return S + R + 2; }
    // the smallest ring that holds `need` rows and makes the cache a multiple of m tile rows
    static int fit(int need, int m) { return (rows(need) + m - 1) / m * m - S - 2; }
    int scratch(int c) const { return rows(ring[c]) - 1; }

    bool direct(int n) const { return n == B && pending.empty() && t == base; }                 // straight into the ring
    bool must_compact(int n) const { return !direct(n) && (used == S || (int)pending.size() + n > O * B + B - 1); }
    int row(int c, int n) const { return direct(n) ? S + 1 + base / B % ring[c] : 1 + used; }   // where the pass goes

    void commit(int n, int j) {                                           // the pass had n tokens, the first j stay
        if (direct(n)) {
            if (j != n) throw std::runtime_error("slots: a full prompt row is committed whole");
            for (size_t c = 0; c < ring.size(); c++)
                for (int i = 0; i < B; i++) pos[c][row(c, n) * B + i] = t + i;
            base += B;
        } else {
            used++;
            for (int i = 0; i < j; i++) {
                for (auto& p : pos) p[used * B + i] = t + i;
                pending.push_back(used * B + i);
            }
        }
        t += j;
    }

    // -> the row map: output row i takes staging-area slot map[i] (-1: nothing). Rows [0, O*B) go to the ring (or scratch),
    // the last B to the tail. dest[c]: the tile row each of the O + 1 output tile rows is written to.
    std::vector<int> compact(std::vector<std::vector<int>>& dest) {
        const int full = (int)pending.size() / B;
        std::vector<int> map((O + 1) * B, -1), tail;
        for (int i = 0; i < full * B; i++) map[i] = pending[i];
        for (size_t i = full * B; i < pending.size(); i++) map[O * B + i - full * B] = pending[i];
        dest.assign(ring.size(), {});
        for (size_t c = 0; c < ring.size(); c++) {
            for (int r = 0; r < O; r++) dest[c].push_back(r < full ? S + 1 + (base / B + r) % ring[c] : scratch(c));
            dest[c].push_back(0);
            for (int i = 0; i < full * B; i++) pos[c][dest[c][i / B] * B + i % B] = base + i;
            for (int i = 0; i < (S + 1) * B; i++) pos[c][i] = -1;
            for (size_t i = full * B; i < pending.size(); i++) pos[c][i - full * B] = base + (int)i;
        }
        const int left = (int)pending.size() - full * B;
        base += full * B;
        pending.clear();
        for (int i = 0; i < left; i++) pending.push_back(i);
        used = 0;
        return map;
    }
};

// The attention mask of cache c in bfp4 tiles [32, rows * 32]: query row i at position q0 + min(i, n - 1) sees a slot if
// its position is no later and less than `window` back (0: no limit), or if it is in tile row `own` below row n
// (causally, or all of them for the drafter's block). 0 where seen, -2^20 where not.
inline void mask_tiles(const std::vector<int>& pos, int q0, int n, int own, bool causal, int window, uint8_t* dst) {
    constexpr int B = 32;
    const int R = (int)pos.size() / B;
    const int qlast = q0 + n - 1;
    for (int r = 0; r < R; r++, dst += 576) {
        const int* p = &pos[r * B];
        bool see[B][B], all = true;
        if (r != own) {                                                   // whole tile seen: the common case
            for (int j = 0; j < B; j++) all &= p[j] >= 0 && p[j] <= q0 && (!window || qlast - p[j] < window);
            if (all) { std::fill(dst, dst + 576, 0); continue; }
        }
        for (int i = 0; i < B; i++) {
            const int k = i < n ? i : n - 1, q = q0 + k;
            for (int j = 0; j < B; j++)
                see[i][j] = r == own ? j < n && (!causal || j <= k) : p[j] >= 0 && p[j] <= q && (!window || q - p[j] < window);
        }
        for (int f = 0; f < 4; f++)
            for (int i = 0; i < 16; i++) {
                const bool* s = see[f / 2 * 16 + i] + f % 2 * 16;
                bool any = false;
                uint8_t* d = dst + 64 + (f * 16 + i) * 8;
                for (int k = 0; k < 8; k++) {
                    d[k] = (uint8_t)((s[2 * k] ? 0 : 12) | (s[2 * k + 1] ? 0 : 12 << 4));                   // -1.0 x 2^e
                    any |= d[k] != 0;
                }
                dst[f * 16 + i] = any ? 127 + 20 : 0;
            }
    }
}

}  // namespace glimmer
