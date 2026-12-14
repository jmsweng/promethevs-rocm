// requant_dp.hpp -- exact histogram-based 4-level 1-D DP requantizer for
// 32-weight FP4 blocks (namespace hv41rq).
//
// Given 32 nibbles (16 bytes, low nibble = even element, high nibble = odd),
// find the 4-element subset {a < b < c < d} of grid indices {0..14} that
// minimizes the sum of squared error on GV[], then map every weight to its
// nearest grid point of the chosen subset. Output nibbles are canonical:
// -0 (nibble 8) is folded to +0 (nibble 0) because CGIDX/GCODE route zero
// through grid index 7.
//
// Exactness argument: with centers restricted to grid values, the
// nearest-center assignment of an optimal codebook partitions the sorted
// grid into 4 contiguous intervals, and the optimal center of an interval
// [l, r) is the grid point nearest the interval's weighted mean, which lies
// inside [GV[l], GV[r-1]]. Hence
//   dp[j][r] = min over l < r, s in [l, r) of
//              dp[j-1][l] + sum_{i in [l,r)} h[i] * (GV[i] - GV[s])^2
// attains the global optimum over all C(15,4) = 1365 subsets. Because the
// four intervals are disjoint and each center lies inside its own interval,
// the four centers are automatically distinct and ascending.
#pragma once

#include <cstddef>
#include <cstdint>

#include "e2m1_e4m3.hpp"

namespace hv41rq {

namespace detail {
inline constexpr long long kInf = 1LL << 50;
}  // namespace detail

// Optimal 4-subset (grid indices, ascending) + optimal SSE for one block.
// codes16: 16 bytes of FP4 nibbles (low nibble = even element).
inline void dp_best_subset(const uint8_t codes16[16], int subset[4],
                           long long* sse_out = nullptr) {
    int h[15] = {};
    for (int i = 0; i < 16; ++i) {
        ++h[CGIDX[codes16[i] & 0xFu]];
        ++h[CGIDX[codes16[i] >> 4]];
    }

    // Prefix sums over the sorted grid: counts, weighted values, weighted squares.
    long long P0[16] = {}, P1[16] = {}, P2[16] = {};
    for (int i = 0; i < 15; ++i) {
        const long long v = static_cast<long long>(GV[static_cast<std::size_t>(i)]);
        P0[i + 1] = P0[i] + h[i];
        P1[i + 1] = P1[i] + h[i] * v;
        P2[i + 1] = P2[i] + h[i] * v * v;
    }

    long long dp[5][16];
    int arg_l[5][16], arg_s[5][16];
    for (int j = 0; j <= 4; ++j)
        for (int r = 0; r <= 15; ++r) {
            dp[j][r] = detail::kInf;
            arg_l[j][r] = -1;
            arg_s[j][r] = -1;
        }
    dp[0][0] = 0;

    for (int j = 1; j <= 4; ++j) {
        for (int r = 1; r <= 15; ++r) {
            long long best = detail::kInf;
            int bl = -1, bs = -1;
            for (int l = 0; l < r; ++l) {
                if (dp[j - 1][l] >= detail::kInf) continue;
                const long long A = P0[r] - P0[l];
                const long long B = P1[r] - P1[l];
                const long long C = P2[r] - P2[l];
                if (A == 0) {
                    // Zero-mass interval: cost is 0 for any center; pick the
                    // leftmost grid index for determinism.
                    if (dp[j - 1][l] < best) {
                        best = dp[j - 1][l];
                        bl = l;
                        bs = l;
                    }
                    continue;
                }
                for (int s = l; s < r; ++s) {
                    const long long c =
                        static_cast<long long>(GV[static_cast<std::size_t>(s)]);
                    const long long cost = C - 2 * c * B + c * c * A;
                    const long long tot = dp[j - 1][l] + cost;
                    if (tot < best) {
                        best = tot;
                        bl = l;
                        bs = s;
                    }
                }
            }
            dp[j][r] = best;
            arg_l[j][r] = bl;
            arg_s[j][r] = bs;
        }
    }

    // Reconstruct the 4 intervals back-to-front; centers come out ascending.
    int r = 15;
    for (int j = 4; j >= 1; --j) {
        subset[j - 1] = arg_s[j][r];
        r = arg_l[j][r];
    }
    if (sse_out) *sse_out = dp[4][15];
}

// Level (0..3) of grid index gi under subset {s0<s1<s2<s3}: nearest GV,
// ties resolved to the lowest level (deterministic).
inline int nearest_level(const int subset[4], int gi) {
    const long long v = static_cast<long long>(GV[static_cast<std::size_t>(gi)]);
    int best = 0;
    long long bd = v - static_cast<long long>(GV[static_cast<std::size_t>(subset[0])]);
    if (bd < 0) bd = -bd;
    for (int s = 1; s < 4; ++s) {
        long long d = v - static_cast<long long>(GV[static_cast<std::size_t>(subset[s])]);
        if (d < 0) d = -d;
        if (d < bd) {
            bd = d;
            best = s;
        }
    }
    return best;
}

// Requantize one 32-weight block. out16 receives the canonical requantized
// nibbles (no -0). If subset != nullptr it receives the chosen grid indices
// (ascending). Returns true if out16 differs from in16 byte-wise (this
// includes -0 -> +0 canonicalization of unchanged blocks).
inline bool requant_block(const uint8_t in16[16], uint8_t out16[16],
                          int subset[4] = nullptr) {
    int sub[4];
    dp_best_subset(in16, sub, nullptr);
    if (subset) {
        subset[0] = sub[0];
        subset[1] = sub[1];
        subset[2] = sub[2];
        subset[3] = sub[3];
    }
    bool changed = false;
    for (int i = 0; i < 16; ++i) {
        const uint8_t b = in16[i];
        const int nlo = nearest_level(sub, CGIDX[b & 0xFu]);
        const int nhi = nearest_level(sub, CGIDX[b >> 4]);
        const uint8_t lo = GCODE[sub[nlo]];
        const uint8_t hi = GCODE[sub[nhi]];
        out16[i] = static_cast<uint8_t>(lo | (hi << 4));
        if (out16[i] != b) changed = true;
    }
    return changed;
}

// Requantize every 16-byte block of an expert weight-code buffer.
// OpenMP-parallel over blocks (blocks are independent).
inline void requant_expert(const uint8_t* in_codes, uint8_t* out_codes,
                           std::size_t nblocks) {
#pragma omp parallel for schedule(static)
    for (long i = 0; i < static_cast<long>(nblocks); ++i) {
        requant_block(in_codes + static_cast<std::size_t>(i) * 16,
                      out_codes + static_cast<std::size_t>(i) * 16, nullptr);
    }
}

}  // namespace hv41rq