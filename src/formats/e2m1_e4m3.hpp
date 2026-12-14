// e2m1_e4m3.hpp -- FP4 E2M1 / FP8 E4M3 / E8M0 primitives for the HV41 b2v1 format.
//
// Namespace hv41rq. Header-only, C++20, no dependencies beyond the standard library.
//
// FP4 E2M1 "half-unit" convention used by this project:
//   nibble: bit3 = sign, bits2..1 = exponent, bit0 = mantissa.
//   Nibbles 0..7  (positive): +0, +1, +2, +3, +4, +6, +8, +12
//   Nibbles 8..15 (negative): -0, -1, -2, -3, -4, -6, -8, -12
// The canonical 15-value grid GV[] lists each distinct value once, ascending;
// zero appears exactly once (grid index 7) and its canonical nibble is 0
// (never the -0 nibble 8).
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace hv41rq {

// ---------------------------------------------------------------------------
// FP4 E2M1 half-unit values for nibbles 0..15.
// ---------------------------------------------------------------------------
inline constexpr std::array<float, 16> E2M1{{
    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
    -0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
}};

// Ascending canonical 15-value grid (zero once, at index 7).
inline constexpr std::array<float, 15> GV{{
    -12.f, -8.f, -6.f, -4.f, -3.f, -2.f, -1.f, 0.f,
    1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
}};

// Grid index 0..14 -> canonical FP4 nibble (+0 maps to nibble 0, not 8).
inline constexpr std::array<uint8_t, 15> GCODE{{
    15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7,
}};

// FP4 nibble 0..15 -> grid index 0..14 (nibbles 0 and 8 both map to 7).
inline constexpr std::array<uint8_t, 16> CGIDX{{
    7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0,
}};

// ---------------------------------------------------------------------------
// FP8 E4M3 (OCP FN semantics: bias 7, subnormals at exponent 0, single NaN
// encoding 0x7F/0xFF, finite max 448).
// ---------------------------------------------------------------------------
constexpr float e4m3_decode(uint8_t b) {
    const uint32_t u = b;
    const int e = static_cast<int>((u >> 3) & 0xFu);
    const int m = static_cast<int>(u & 7u);
    if (e == 0xF && m == 7) return std::numeric_limits<float>::quiet_NaN();
    float mag;
    if (e == 0) {
        // Subnormal: m * 2^-9.
        mag = static_cast<float>(m) * 0.001953125f;
    } else {
        // Normal: (1 + m/8) * 2^(e-7). Both factors are exact in float, and
        // the product is exact (power-of-two scaling of a 4-bit significand).
        const float p = std::bit_cast<float>(static_cast<uint32_t>(e + 120) << 23);
        mag = (1.0f + static_cast<float>(m) * 0.125f) * p;
    }
    return (u & 0x80u) ? -mag : mag;
}

template <std::size_t... I>
constexpr std::array<float, 256> make_e4m3_table(std::index_sequence<I...>) {
    return {{e4m3_decode(static_cast<uint8_t>(I))...}};
}

// E4M3 byte -> float decode table (256 entries).
inline constexpr std::array<float, 256> E4M3_TABLE =
    make_e4m3_table(std::make_index_sequence<256>{});

// ---------------------------------------------------------------------------
// E8M0 scale byte -> float (value = 2^(b-127); 255 is NaN, 0 decodes to the
// subnormal 2^-127).
// ---------------------------------------------------------------------------
constexpr float e8m0_decode(uint8_t b) {
    if (b == 255) return std::numeric_limits<float>::quiet_NaN();
    if (b == 0) return std::bit_cast<float>(0x00400000u);  // 2^-127 (subnormal)
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 23);  // 2^(b-127)
}

template <std::size_t... I>
constexpr std::array<float, 256> make_e8m0_table(std::index_sequence<I...>) {
    return {{e8m0_decode(static_cast<uint8_t>(I))...}};
}

// E8M0 byte -> float decode table (256 entries).
inline constexpr std::array<float, 256> E8M0_TABLE =
    make_e8m0_table(std::make_index_sequence<256>{});

// ---------------------------------------------------------------------------
// Smallest power-of-two E8M0 scale s = 2^(b-127) such that amax / s <=
// max_representable, where inv_max = 1 / max_representable (e.g. 1/12 for the
// E2M1 grid, 1/448 for E4M3). Degenerate inputs (amax <= 0 or inv_max <= 0)
// yield byte 127 (scale 1.0). Result is clamped to [0, 254] (255 is NaN).
// ---------------------------------------------------------------------------
inline uint8_t pow2_ceil_ue8m0(float amax, float inv_max) {
    if (!(amax > 0.0f) || !(inv_max > 0.0f)) return 127;
    const float p = amax * inv_max;
    if (!(p > 0.0f)) return 127;
    const uint32_t bits = std::bit_cast<uint32_t>(p);
    int b = static_cast<int>((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
    if (b < 0) b = 0;
    if (b > 254) b = 254;
    return static_cast<uint8_t>(b);
}

// ---------------------------------------------------------------------------
// Round float y to the nearest E2M1 grid value with ties resolved to the
// even-mantissa grid point (|v| in {0, 2, 4, 8}); |y| > 12 saturates to
// +-12; NaN passes through.
//
// Tie midpoints and results (positive side): 0.5->0, 1.5->2, 2.5->2,
// 3.5->4, 5->4, 7->8, 10->8 (negatives symmetric).
// ---------------------------------------------------------------------------
inline float ties_to_even_e2m1_round(float y) {
    if (std::isnan(y)) return y;
    if (y >= 12.0f) return 12.0f;
    if (y <= -12.0f) return -12.0f;
    const auto even_mag = [](float v) {
        v = std::fabs(v);
        return v == 0.f || v == 2.f || v == 4.f || v == 8.f;
    };
    int best = -1;
    float bestd = 0.0f;
    for (int i = 0; i < 15; ++i) {
        const float d = std::fabs(y - GV[static_cast<std::size_t>(i)]);
        if (best < 0 || d < bestd) {
            best = i;
            bestd = d;
        } else if (d == bestd) {
            // Tie between two adjacent grid points: keep the even-mantissa one.
            if (!even_mag(GV[static_cast<std::size_t>(best)]) &&
                even_mag(GV[static_cast<std::size_t>(i)])) {
                best = i;
            }
        }
    }
    return GV[static_cast<std::size_t>(best)];
}

}  // namespace hv41rq