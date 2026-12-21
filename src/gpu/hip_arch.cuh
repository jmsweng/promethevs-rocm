#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#if defined(__gfx1200__) || defined(__gfx1201__)
#define PROMETHEVS_ARCH_RDNA4 1
#define PROMETHEVS_WAVE_SIZE 32
#define PROMETHEVS_HAS_WMMA_FP8_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define PROMETHEVS_ARCH_RDNA3 1
#define PROMETHEVS_WAVE_SIZE 32
#define PROMETHEVS_HAS_WMMA_FP8_GFX12 0
#elif defined(__gfx942__)
#define PROMETHEVS_ARCH_CDNA3 1
#define PROMETHEVS_WAVE_SIZE 64
#define PROMETHEVS_HAS_WMMA_FP8_GFX12 0
#else
#define PROMETHEVS_ARCH_GENERIC 1
#define PROMETHEVS_WAVE_SIZE 64
#define PROMETHEVS_HAS_WMMA_FP8_GFX12 0
#endif

#define HIP_CHECK(call)                                                               \
    do {                                                                              \
        hipError_t err__ = (call);                                                    \
        if (err__ != hipSuccess) {                                                    \
            char buf__[512];                                                          \
            std::snprintf(buf__, sizeof(buf__), "HIP error %d (%s) at %s:%d",         \
                          static_cast<int>(err__), hipGetErrorString(err__),          \
                          __FILE__, __LINE__);                                        \
            throw std::runtime_error(std::string(buf__));                             \
        }                                                                             \
    } while (0)

namespace promethevs::gpu::hip_detail {

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
#pragma unroll
    for (int offset = PROMETHEVS_WAVE_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset, PROMETHEVS_WAVE_SIZE);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T warp_reduce_max(T val) {
#pragma unroll
    for (int offset = PROMETHEVS_WAVE_SIZE / 2; offset > 0; offset >>= 1) {
        T other = __shfl_down(val, offset, PROMETHEVS_WAVE_SIZE);
        val = (other > val) ? other : val;
    }
    return val;
}

__device__ __forceinline__ float e8m0_decode_dev(uint8_t b) {
    if (b == 255) return NAN;
    if (b == 0) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

__device__ __forceinline__ float e4m3_decode_dev(uint8_t b) {
    const uint32_t u = b;
    const int e = static_cast<int>((u >> 3) & 0xFu);
    const int m = static_cast<int>(u & 7u);
    if (e == 0xF && m == 7) return NAN;
    float mag;
    if (e == 0) {
        mag = static_cast<float>(m) * 0.001953125f;
    } else {
        const float p = __uint_as_float(static_cast<uint32_t>(e + 120) << 23);
        mag = (1.0f + static_cast<float>(m) * 0.125f) * p;
    }
    return (u & 0x80u) ? -mag : mag;
}

using f32x2_vec = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float2 e4m3x2_decode_dev(uint32_t packed32, int hi_half) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const f32x2_vec v = __builtin_amdgcn_cvt_pk_f32_fp8(packed32, hi_half != 0);
    return make_float2(v[0], v[1]);
#else
    const uint32_t p = hi_half ? (packed32 >> 16) : (packed32 & 0xFFFFu);
    return make_float2(e4m3_decode_dev(static_cast<uint8_t>(p & 0xFFu)),
                       e4m3_decode_dev(static_cast<uint8_t>(p >> 8)));
#endif
}

__device__ __forceinline__ uint8_t e4m3_encode_dev(float v) {
    if (isnan(v)) return 0x7Fu;
    const uint8_t sign = signbit(v) ? 0x80u : 0x00u;
    const float av = fabsf(v);
    if (av >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (av < 0.015625f) {
        const float scaled = av * 512.0f;
        const float fl = floorf(scaled);
        const float frac = scaled - fl;
        int m = static_cast<int>(fl);
        if (frac > 0.5f || (frac == 0.5f && (m & 1) != 0)) {
            ++m;
        }
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    const uint32_t u = __float_as_uint(av);
    int exp_f = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant_f = u & 0x7FFFFFu;
    uint32_t m3 = mant_f >> 20;
    const uint32_t rem = mant_f & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++exp_f;
        }
    }
    const int e4 = exp_f + 7;
    if (e4 > 15 || (e4 == 15 && m3 == 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>((e4 << 3) | static_cast<int>(m3)));
}

__device__ __forceinline__ uint8_t pow2_ceil_ue8m0_dev(float amax, float inv_max) {
    if (!(amax > 0.0f) || !(inv_max > 0.0f)) return 127;
    const float p = amax * inv_max;
    if (!(p > 0.0f)) return 127;
    const uint32_t bits = __float_as_uint(p);
    int b = static_cast<int>((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
    if (b < 0) b = 0;
    if (b > 254) b = 254;
    return static_cast<uint8_t>(b);
}

__device__ __forceinline__ float e2m1_decode_dev(uint8_t nib) {
    // Pure ALU E2M1 half-unit decode (zero local/scratch memory traffic on RDNA4):
    // 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12; bit 3 is sign.
    const uint32_t mag_nib = static_cast<uint32_t>(nib & 0x7u);
    const uint32_t e = mag_nib >> 1;
    const uint32_t m = mag_nib & 1u;
    const uint32_t val = (e == 0u) ? m : ((2u + m) << (e - 1u));
    const float f = static_cast<float>(val);
    return (nib & 0x8u) ? -f : f;
}

__device__ __forceinline__ float ties_to_even_e2m1_round_dev(float y) {
    if (isnan(y)) return y;
    if (y >= 12.0f) return 12.0f;
    if (y <= -12.0f) return -12.0f;
    static constexpr float kGV[15] = {
        -12.f, -8.f, -6.f, -4.f, -3.f, -2.f, -1.f, 0.f,
        1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f
    };
    static constexpr bool kEven[15] = {
        false, true, false, true, false, true, false, true,
        false, true, false, true, false, true, false
    };
    int best = 0;
    float bestd = fabsf(y - kGV[0]);
    for (int i = 1; i < 15; ++i) {
        const float d = fabsf(y - kGV[i]);
        if (d < bestd || (d == bestd && !kEven[best] && kEven[i])) {
            best = i;
            bestd = d;
        }
    }
    return kGV[best];
}

__device__ __forceinline__ float bf16_round_dev(float v) {
    if (isnan(v)) return v;
    uint32_t u = __float_as_uint(v);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    return __uint_as_float(u);
}

}  // namespace promethevs::gpu::hip_detail
