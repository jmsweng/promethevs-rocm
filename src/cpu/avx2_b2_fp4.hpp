#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "formats/b2_format.hpp"
#include "formats/e2m1_e4m3.hpp"

namespace promethevs::cpu {

namespace detail {

// Horizontal sum of 4 doubles in __m256d: (v[0] + v[2]) + (v[1] + v[3]).
inline double hsum_pd(__m256d v) {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    alignas(16) double tmp[2];
    _mm_store_pd(tmp, s2);
    return tmp[0] + tmp[1];
}

// Decode 16 bytes (32 FP4 nibbles) into 32 int8_t grid values in [-12, 12],
// then dot-product with x[0..31] in 4-wide double lanes (matches Contract E1 bit-for-bit).
inline double dot_fp4_block32_avx2(const uint8_t* codes16, const float* x) {
    // E2M1 integer half-unit values for nibbles 0..15:
    // 0..7: 0,1,2,3,4,6,8,12 ; 8..15: 0,-1,-2,-3,-4,-6,-8,-12
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes16));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo_nib = _mm_and_si128(raw, mask);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    // Interleave lo and hi nibbles -> 32 bytes in order [0..31].
    const __m128i idx_lo = _mm_unpacklo_epi8(lo_nib, hi_nib);
    const __m128i idx_hi = _mm_unpackhi_epi8(lo_nib, hi_nib);
    const __m256i idx = _mm256_set_m128i(idx_hi, idx_lo);
    const __m256i w_i8 = _mm256_shuffle_epi8(lut, idx);

    const __m128i w_lo16 = _mm256_castsi256_si128(w_i8);
    const __m128i w_hi16 = _mm256_extracti128_si256(w_i8, 1);

    __m256d acc = _mm256_setzero_pd();

    // Helper lambda to process 8 elements at offset off from a 128-bit i8 lane.
    auto accum8 = [&](__m128i w8, int off) {
        const __m256i wi32 = _mm256_cvtepi8_epi32(w8);
        const __m256 wf = _mm256_cvtepi32_ps(wi32);
        const __m256 xf = _mm256_loadu_ps(x + off);
        const __m256d w_d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(wf));
        const __m256d x_d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(xf));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(w_d0, x_d0));

        const __m256d w_d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(wf, 1));
        const __m256d x_d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(xf, 1));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(w_d1, x_d1));
    };

    accum8(w_lo16, 0);
    accum8(_mm_srli_si128(w_lo16, 8), 8);
    accum8(w_hi16, 16);
    accum8(_mm_srli_si128(w_hi16, 8), 24);

    return hsum_pd(acc);
}

// Decode 8 bytes of one b2v1 row (32 2-bit levels) using gv[4] (int16_t)
// and dot-product with x[0..31] in 4-wide double lanes.
inline double dot_b2_row32_avx2(const uint8_t* c_row8, const int16_t gv[4], const float* x) {
    // Load 8 bytes (bytes 0..7) and unpack the 32 2-bit levels in order 0..31.
    // Byte k: bits0-1 -> 2k, bits4-5 -> 2k+1, bits2-3 -> 2(k+8), bits6-7 -> 2(k+8)+1.
    alignas(32) int32_t w32[32];
    const int32_t g0 = gv[0], g1 = gv[1], g2 = gv[2], g3 = gv[3];
    const int32_t table[4] = {g0, g1, g2, g3};
    for (int k = 0; k < 8; ++k) {
        const uint8_t b = c_row8[k];
        w32[2 * k]           = table[b & 3u];
        w32[2 * k + 1]       = table[(b >> 4) & 3u];
        w32[2 * (k + 8)]     = table[(b >> 2) & 3u];
        w32[2 * (k + 8) + 1] = table[(b >> 6) & 3u];
    }

    __m256d acc = _mm256_setzero_pd();
    for (int off = 0; off < 32; off += 8) {
        const __m256i wi32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w32 + off));
        const __m256 wf = _mm256_cvtepi32_ps(wi32);
        const __m256 xf = _mm256_loadu_ps(x + off);
        const __m256d w_d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(wf));
        const __m256d x_d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(xf));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(w_d0, x_d0));

        const __m256d w_d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(wf, 1));
        const __m256d x_d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(xf, 1));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(w_d1, x_d1));
    }
    return hsum_pd(acc);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// dot8_fp4_block32: 8 rows x 32-K FP4 block dot-product into acc[8].
// ---------------------------------------------------------------------------
inline void dot8_fp4_block32(const uint8_t* const codes[8],
                             const uint8_t scales[8],
                             const float* x,
                             double acc[8]) {
    for (int r = 0; r < 8; ++r) {
        const double blk = detail::dot_fp4_block32_avx2(codes[r], x);
        const double s = static_cast<double>(hv41rq::E8M0_TABLE[scales[r]]);
        acc[r] += blk * s;
    }
}

// ---------------------------------------------------------------------------
// dot8_b2_tile: 8 rows x 32-K b2v1 tile dot-product into acc[8].
// ---------------------------------------------------------------------------
inline void dot8_b2_tile(const uint8_t* ctile, const uint8_t* mtile,
                         const float* x, double acc[8]) {
    uint32_t ranks[8];
    hv41b2::unpack_ranks(mtile, ranks);
    for (int r = 0; r < 8; ++r) {
        const int16_t* gv = hv41b2::g_subsets.gv[ranks[r] & 0x7FFu];
        const double blk = detail::dot_b2_row32_avx2(ctile + r * 8, gv, x);
        const double s = static_cast<double>(hv41rq::E8M0_TABLE[mtile[11 + r]]);
        acc[r] += blk * s;
    }
}

// ---------------------------------------------------------------------------
// gemv_fp4: out[N] = W_fp4[N, K] @ x[K]
// W_fp4 is packed codes[N, K/2] and scales[N, K/32] (E8M0).
// ---------------------------------------------------------------------------
inline void gemv_fp4(const uint8_t* codes, const uint8_t* scales,
                     const float* x, int N, int K, float* out) {
    const std::size_t kh = static_cast<std::size_t>(K) / 2;
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    const int n_tiles = N / 8;

#pragma omp parallel for schedule(static) if (n_tiles >= 8)
    for (int rt = 0; rt < n_tiles; ++rt) {
        double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int row0 = rt * 8;
        for (std::size_t cb = 0; cb < kb; ++cb) {
            const uint8_t* c_ptrs[8];
            uint8_t s_vals[8];
            for (int r = 0; r < 8; ++r) {
                const std::size_t row = static_cast<std::size_t>(row0 + r);
                c_ptrs[r] = codes + row * kh + cb * 16;
                s_vals[r] = scales[row * kb + cb];
            }
            dot8_fp4_block32(c_ptrs, s_vals, x + cb * 32, acc);
        }
        for (int r = 0; r < 8; ++r) {
            out[row0 + r] = static_cast<float>(acc[r] * 0.5);
        }
    }

    // Remainder rows if N is not a multiple of 8.
    for (int row = n_tiles * 8; row < N; ++row) {
        double acc = 0.0;
        for (std::size_t cb = 0; cb < kb; ++cb) {
            const double blk = detail::dot_fp4_block32_avx2(
                codes + static_cast<std::size_t>(row) * kh + cb * 16, x + cb * 32);
            const double s = static_cast<double>(
                hv41rq::E8M0_TABLE[scales[static_cast<std::size_t>(row) * kb + cb]]);
            acc += blk * s;
        }
        out[row] = static_cast<float>(acc * 0.5);
    }
}

// ---------------------------------------------------------------------------
// gemm_fp4: out[M, N] = x[M, K] @ W_fp4[N, K]^T (strictly batch-invariant).
// ---------------------------------------------------------------------------
inline void gemm_fp4(const float* x, const uint8_t* codes, const uint8_t* scales,
                     int M, int N, int K, float* out) {
    for (int m = 0; m < M; ++m) {
        gemv_fp4(codes, scales, x + static_cast<std::size_t>(m) * K,
                 N, K, out + static_cast<std::size_t>(m) * N);
    }
}

// ---------------------------------------------------------------------------
// gemv_b2: out[N] = W_b2[N, K] @ x[K]
// b2_sec layout: [codes stream: ntiles * 64B][meta stream: ntiles * 19B]...
// ---------------------------------------------------------------------------
inline void gemv_b2(const uint8_t* b2_sec, const float* x, int N, int K, float* out) {
    const std::size_t ncb = static_cast<std::size_t>(K) / 32;
    const std::size_t n_row_tiles = static_cast<std::size_t>(N) / 8;
    const std::size_t nt = n_row_tiles * ncb;
    const uint8_t* codes_base = b2_sec;
    const uint8_t* meta_base = b2_sec + nt * hv41b2::CODES_PER_TILE;

#pragma omp parallel for schedule(static) if (n_row_tiles >= 8)
    for (long rt = 0; rt < static_cast<long>(n_row_tiles); ++rt) {
        double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (std::size_t cb = 0; cb < ncb; ++cb) {
            const std::size_t t = static_cast<std::size_t>(rt) * ncb + cb;
            dot8_b2_tile(codes_base + t * hv41b2::CODES_PER_TILE,
                         meta_base + t * hv41b2::META_PER_TILE,
                         x + cb * 32, acc);
        }
        const int row0 = static_cast<int>(rt) * 8;
        for (int r = 0; r < 8; ++r) {
            out[row0 + r] = static_cast<float>(acc[r] * 0.5);
        }
    }
}

// ---------------------------------------------------------------------------
// gemm_b2: out[M, N] = x[M, K] @ W_b2[N, K]^T (strictly batch-invariant).
// ---------------------------------------------------------------------------
inline void gemm_b2(const float* x, const uint8_t* b2_sec,
                   int M, int N, int K, float* out) {
    for (int m = 0; m < M; ++m) {
        gemv_b2(b2_sec, x + static_cast<std::size_t>(m) * K,
                N, K, out + static_cast<std::size_t>(m) * N);
    }
}

}  // namespace promethevs::cpu
