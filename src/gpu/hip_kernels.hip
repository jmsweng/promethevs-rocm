#include "gpu/hip_arch.cuh"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace promethevs::gpu::hip_kernels {

using namespace promethevs::gpu::hip_detail;

__constant__ int16_t d_b2_gv[2048][4];
__constant__ uint32_t d_b2_gv_u32[2048];
__constant__ float d_e4m3_lut[256];
__constant__ float d_e8m0_lut[256];

void upload_b2_gv_lut(const int16_t* gv_host, std::size_t bytes) {
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(d_b2_gv), gv_host, bytes, 0, hipMemcpyHostToDevice));
    uint32_t packed[2048] = {};
    const std::size_t n = std::min<std::size_t>(2048, bytes / (4 * sizeof(int16_t)));
    for (std::size_t i = 0; i < n; ++i) {
        const uint8_t b0 = static_cast<uint8_t>(static_cast<int8_t>(gv_host[i * 4 + 0]));
        const uint8_t b1 = static_cast<uint8_t>(static_cast<int8_t>(gv_host[i * 4 + 1]));
        const uint8_t b2 = static_cast<uint8_t>(static_cast<int8_t>(gv_host[i * 4 + 2]));
        const uint8_t b3 = static_cast<uint8_t>(static_cast<int8_t>(gv_host[i * 4 + 3]));
        packed[i] = static_cast<uint32_t>(b0) |
                    (static_cast<uint32_t>(b1) << 8) |
                    (static_cast<uint32_t>(b2) << 16) |
                    (static_cast<uint32_t>(b3) << 24);
    }
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(d_b2_gv_u32), packed, sizeof(packed), 0, hipMemcpyHostToDevice));
}

void upload_fp_luts(const float* e4m3_host, const float* e8m0_host) {
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(d_e4m3_lut), e4m3_host, 256 * sizeof(float), 0, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(d_e8m0_lut), e8m0_host, 256 * sizeof(float), 0, hipMemcpyHostToDevice));
}

// ---------------------------------------------------------------------------
// 1. act_quant_fp8: 1 block of 32 threads per (m, kb) block.
// ---------------------------------------------------------------------------
__global__ void act_quant_fp8_kernel(const float* __restrict__ x, int M, int K,
                                     uint8_t* __restrict__ q_out,
                                     float* __restrict__ s_out) {
    const int kb_cnt = K / 32;
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || b >= kb_cnt) return;

    const int tid = threadIdx.x;
    const float val = x[static_cast<std::size_t>(m) * K + b * 32 + tid];
    float amax = fabsf(val);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down(amax, offset, 32);
        amax = (other > amax) ? other : amax;
    }
    amax = __shfl(amax, 0, 32);
    amax = (amax > 1e-4f) ? amax : 1e-4f;

    const uint8_t sb = pow2_ceil_ue8m0_dev(amax, 1.0f / 448.0f);
    const float s = e8m0_decode_dev(sb);
    if (tid == 0) {
        s_out[static_cast<std::size_t>(m) * kb_cnt + b] = s;
    }
    q_out[static_cast<std::size_t>(m) * K + b * 32 + tid] = e4m3_encode_dev(val / s);
}

// ---------------------------------------------------------------------------
// 2. fp4_act_quant_inplace: block_size threads (16 or 32) per block.
// ---------------------------------------------------------------------------
__global__ void fp4_act_quant_inplace_kernel(float* __restrict__ x, int M, int K,
                                             int block_size, bool e4m3_scale) {
    const int nb = K / block_size;
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || b >= nb) return;

    const int tid = threadIdx.x;
    float* blk = x + static_cast<std::size_t>(m) * K + b * block_size;
    const float val = (tid < block_size) ? blk[tid] : 0.0f;
    float amax = fabsf(val);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down(amax, offset, 32);
        amax = (other > amax) ? other : amax;
    }
    amax = __shfl(amax, 0, 32);

    float s_half = 1.0f;
    if (!e4m3_scale) {
        constexpr float kE8M0Floor = 6.0f * 1.1754943508222875e-38f;
        amax = (amax > kE8M0Floor) ? amax : kE8M0Floor;
        const uint8_t sb = pow2_ceil_ue8m0_dev(amax, 1.0f / 12.0f);
        s_half = e8m0_decode_dev(sb);
    } else {
        constexpr float kE4M3Floor = 6.0f * 0.001953125f;
        amax = (amax > kE4M3Floor) ? amax : kE4M3Floor;
        const uint8_t sb = e4m3_encode_dev(amax / 6.0f);
        const float s_full = fmaxf(e4m3_decode_dev(sb), 0.001953125f);
        s_half = 0.5f * s_full;
    }
    if (tid < block_size) {
        blk[tid] = ties_to_even_e2m1_round_dev(val / s_half) * s_half;
    }
}

// ---------------------------------------------------------------------------
// 3. linear_fp8: uint4 (16-byte) vectorized M=1 kernel!
//    2 threads per 32-element K-block -> 1 warp (32 threads) processes 16 K-blocks
//    (512 bytes) per iteration with 100% coalesced 16B loads and ONLY ONE warp
//    reduction at the very end (160x fewer shuffles than K-block-wise reduction!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp8_dot4_u32(uint32_t a4, uint32_t w4, float p) {
    const float2 a_lo = e4m3x2_decode_dev<0>(a4);
    const float2 w_lo = e4m3x2_decode_dev<0>(w4);
    const float2 a_hi = e4m3x2_decode_dev<1>(a4);
    const float2 w_hi = e4m3x2_decode_dev<1>(w4);
    p = fmaf(a_lo.x, w_lo.x, p);
    p = fmaf(a_lo.y, w_lo.y, p);
    p = fmaf(a_hi.x, w_hi.x, p);
    p = fmaf(a_hi.y, w_hi.y, p);
    return p;
}

__global__ void linear_fp8_m1_kernel(const uint8_t* __restrict__ a_q,
                                     const float* __restrict__ a_s,
                                     const uint8_t* __restrict__ w_q,
                                     const float* __restrict__ w_s,
                                     int N, int K,
                                     float* __restrict__ out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const int kb_cnt = K >> 5;
    const int n_vec16 = K >> 4;  // 2 uint4s per 32-byte K-block
    const uint4* aq16 = reinterpret_cast<const uint4*>(a_q);
    const uint4* wn16 = reinterpret_cast<const uint4*>(w_q + static_cast<std::size_t>(n) * K);
    const float* wsn = w_s + static_cast<std::size_t>(n >> 5) * kb_cnt;

    float acc = 0.0f;
    for (int v = lane; v < n_vec16; v += 32) {
        const uint4 av = aq16[v];
        const uint4 wv = wn16[v];
        const int kb = v >> 1;
        float p = 0.0f;
        p = fp8_dot4_u32(av.x, wv.x, p);
        p = fp8_dot4_u32(av.y, wv.y, p);
        p = fp8_dot4_u32(av.z, wv.z, p);
        p = fp8_dot4_u32(av.w, wv.w, p);
        acc = fmaf(p, a_s[kb] * wsn[kb], acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 32);
    }
    if (lane == 0) {
        out[n] = acc;
    }
}

__global__ void gate_up_swiglu_fp8_m1_kernel(const uint8_t* __restrict__ a_q,
                                             const float* __restrict__ a_s,
                                             const uint8_t* __restrict__ w1_q,
                                             const float* __restrict__ w1_s,
                                             const uint8_t* __restrict__ w3_q,
                                             const float* __restrict__ w3_s,
                                             int N, int K, float limit,
                                             float* __restrict__ out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const int kb_cnt = K >> 5;
    const int n_vec16 = K >> 4;
    const uint4* aq16 = reinterpret_cast<const uint4*>(a_q);
    const uint4* w1n16 = reinterpret_cast<const uint4*>(w1_q + static_cast<std::size_t>(n) * K);
    const float* w1sn = w1_s + static_cast<std::size_t>(n >> 5) * kb_cnt;
    const uint4* w3n16 = reinterpret_cast<const uint4*>(w3_q + static_cast<std::size_t>(n) * K);
    const float* w3sn = w3_s + static_cast<std::size_t>(n >> 5) * kb_cnt;

    float acc1 = 0.0f;
    float acc3 = 0.0f;
    for (int v = lane; v < n_vec16; v += 32) {
        const uint4 av = aq16[v];
        const uint4 w1v = w1n16[v];
        const uint4 w3v = w3n16[v];
        const int kb = v >> 1;
        const float asv = a_s[kb];
        float p1 = 0.0f;
        p1 = fp8_dot4_u32(av.x, w1v.x, p1);
        p1 = fp8_dot4_u32(av.y, w1v.y, p1);
        p1 = fp8_dot4_u32(av.z, w1v.z, p1);
        p1 = fp8_dot4_u32(av.w, w1v.w, p1);
        acc1 = fmaf(p1, asv * w1sn[kb], acc1);

        float p3 = 0.0f;
        p3 = fp8_dot4_u32(av.x, w3v.x, p3);
        p3 = fp8_dot4_u32(av.y, w3v.y, p3);
        p3 = fp8_dot4_u32(av.z, w3v.z, p3);
        p3 = fp8_dot4_u32(av.w, w3v.w, p3);
        acc3 = fmaf(p3, asv * w3sn[kb], acc3);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc1 += __shfl_down(acc1, offset, 32);
        acc3 += __shfl_down(acc3, offset, 32);
    }
    if (lane == 0) {
        float g = acc1;
        float u = acc3;
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float sig = 1.0f / (1.0f + expf(-g));
        out[n] = (g * sig) * u;
    }
}

__global__ void linear_fp8_kernel(const uint8_t* __restrict__ a_q,
                                  const float* __restrict__ a_s,
                                  const uint8_t* __restrict__ w_q,
                                  const float* __restrict__ w_s,
                                  int M, int N, int K,
                                  float* __restrict__ out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = ((m0 + 8) <= M) ? 8 : (M - m0);
    if (m_cnt <= 0 || n >= N) return;

    const int kb_cnt = K >> 5;
    const int n_vec16 = K >> 4;
    const uint4* wn16 = reinterpret_cast<const uint4*>(w_q + static_cast<std::size_t>(n) * K);
    const float* wsn = w_s + static_cast<std::size_t>(n >> 5) * kb_cnt;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int v = lane; v < n_vec16; v += 32) {
        const uint4 wv = wn16[v];
        const int kb = v >> 1;
        const float ws = wsn[kb];
        for (int mi = 0; mi < m_cnt; ++mi) {
            const int m = m0 + mi;
            const uint4* am16 = reinterpret_cast<const uint4*>(a_q + static_cast<std::size_t>(m) * K);
            const uint4 av = am16[v];
            float p = 0.0f;
            p = fp8_dot4_u32(av.x, wv.x, p);
            p = fp8_dot4_u32(av.y, wv.y, p);
            p = fp8_dot4_u32(av.z, wv.z, p);
            p = fp8_dot4_u32(av.w, wv.w, p);
            acc[mi] = fmaf(p, a_s[static_cast<std::size_t>(m) * kb_cnt + kb] * ws, acc[mi]);
        }
    }
    for (int mi = 0; mi < m_cnt; ++mi) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[mi] += __shfl_down(acc[mi], offset, 32);
        }
        if (lane == 0) {
            out[static_cast<std::size_t>(m0 + mi) * N + n] = acc[mi];
        }
    }
}

// ---------------------------------------------------------------------------
// 3c. grouped_wo_a_fp8: all G groups in one kernel launch (4 rows per block).
//     a_q: [M, G*in_g], a_s: [M, G*(in_g/32)], w_q: [G*out_g, in_g],
//     w_s: [G*((out_g+31)/32), in_g/32], out: [M, G*out_g].
// ---------------------------------------------------------------------------
__global__ void grouped_wo_a_fp8_m1_kernel(const uint8_t* __restrict__ a_q,
                                           const float* __restrict__ a_s,
                                           const uint8_t* __restrict__ w_q,
                                           const float* __restrict__ w_s,
                                           int G, int out_g, int in_g,
                                           float* __restrict__ out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tot = blockIdx.x * 4 + warp_id;
    const int total_out = G * out_g;
    if (n_tot >= total_out) return;

    const int g = n_tot / out_g;
    const int n_local = n_tot - g * out_g;
    const int kb_cnt = in_g >> 5;
    const int n_vec16 = in_g >> 4;
    const int nb_g = (out_g + 31) >> 5;

    const uint4* am16 = reinterpret_cast<const uint4*>(a_q + static_cast<std::size_t>(g) * in_g);
    const float* asm_ = a_s + static_cast<std::size_t>(g) * kb_cnt;
    const uint4* wn16 = reinterpret_cast<const uint4*>(w_q + static_cast<std::size_t>(n_tot) * in_g);
    const float* wsn = w_s + (static_cast<std::size_t>(g) * nb_g + static_cast<std::size_t>(n_local >> 5)) * kb_cnt;

    float acc = 0.0f;
    for (int v = lane; v < n_vec16; v += 32) {
        const uint4 av = am16[v];
        const uint4 wv = wn16[v];
        const int kb = v >> 1;
        float p = 0.0f;
        p = fp8_dot4_u32(av.x, wv.x, p);
        p = fp8_dot4_u32(av.y, wv.y, p);
        p = fp8_dot4_u32(av.z, wv.z, p);
        p = fp8_dot4_u32(av.w, wv.w, p);
        acc = fmaf(p, asm_[kb] * wsn[kb], acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 32);
    }
    if (lane == 0) {
        out[n_tot] = acc;
    }
}

__global__ void grouped_wo_a_fp8_kernel(const uint8_t* __restrict__ a_q,
                                        const float* __restrict__ a_s,
                                        const uint8_t* __restrict__ w_q,
                                        const float* __restrict__ w_s,
                                        int M, int G, int out_g, int in_g,
                                        float* __restrict__ out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tot = blockIdx.x * 4 + warp_id;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = ((m0 + 8) <= M) ? 8 : (M - m0);
    const int total_out = G * out_g;
    if (m_cnt <= 0 || n_tot >= total_out) return;

    const int g = n_tot / out_g;
    const int n_local = n_tot - g * out_g;
    const int kb_cnt = in_g >> 5;
    const int n_vec16 = in_g >> 4;
    const int nb_g = (out_g + 31) >> 5;
    const int total_in = G * in_g;
    const int total_kb = G * kb_cnt;

    const uint4* wn16 = reinterpret_cast<const uint4*>(w_q + static_cast<std::size_t>(n_tot) * in_g);
    const float* wsn = w_s + (static_cast<std::size_t>(g) * nb_g + static_cast<std::size_t>(n_local >> 5)) * kb_cnt;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int v = lane; v < n_vec16; v += 32) {
        const uint4 wv = wn16[v];
        const int kb = v >> 1;
        const float ws = wsn[kb];
        for (int mi = 0; mi < m_cnt; ++mi) {
            const int m = m0 + mi;
            const uint4* am16 = reinterpret_cast<const uint4*>(
                a_q + static_cast<std::size_t>(m) * total_in + static_cast<std::size_t>(g) * in_g);
            const float* asm_ = a_s + static_cast<std::size_t>(m) * total_kb + static_cast<std::size_t>(g) * kb_cnt;
            const uint4 av = am16[v];
            float p = 0.0f;
            p = fp8_dot4_u32(av.x, wv.x, p);
            p = fp8_dot4_u32(av.y, wv.y, p);
            p = fp8_dot4_u32(av.z, wv.z, p);
            p = fp8_dot4_u32(av.w, wv.w, p);
            acc[mi] = fmaf(p, asm_[kb] * ws, acc[mi]);
        }
    }
    for (int mi = 0; mi < m_cnt; ++mi) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[mi] += __shfl_down(acc[mi], offset, 32);
        }
        if (lane == 0) {
            out[static_cast<std::size_t>(m0 + mi) * total_out + n_tot] = acc[mi];
        }
    }
}

// ---------------------------------------------------------------------------
// 3d. linear_f32 & linear_bf16: vectorized float4 / bf16x4 GEMV/GEMM.
//     Grid: ((N+3)/4, M), Block: 128 threads (4 wave32s, 1 warp per output row).
// ---------------------------------------------------------------------------
__global__ void linear_f32_kernel(const float* __restrict__ x,
                                  const float* __restrict__ w,
                                  int M, int N, int K,
                                  float* __restrict__ out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    const int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const float* xm = x + static_cast<std::size_t>(m) * K;
    const float* wn = w + static_cast<std::size_t>(n) * K;
    float acc = 0.0f;
    const int k4 = K >> 2;
    const float4* xm4 = reinterpret_cast<const float4*>(xm);
    const float4* wn4 = reinterpret_cast<const float4*>(wn);
    for (int i = lane; i < k4; i += 32) {
        const float4 a = xm4[i];
        const float4 b = wn4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int k = (k4 << 2) + lane; k < K; k += 32) {
        acc += xm[k] * wn[k];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 32);
    }
    if (lane == 0) {
        out[static_cast<std::size_t>(m) * N + n] = acc;
    }
}

__global__ void linear_f32_smalln_kernel(const float* __restrict__ x,
                                         const float* __restrict__ w,
                                         int M, int N, int K,
                                         float* __restrict__ out) {
    const int n = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* xm = x + static_cast<std::size_t>(m) * K;
    const float* wn = w + static_cast<std::size_t>(n) * K;
    float acc = 0.0f;
    const int k4 = K >> 2;
    const float4* xm4 = reinterpret_cast<const float4*>(xm);
    const float4* wn4 = reinterpret_cast<const float4*>(wn);
    for (int i = tid; i < k4; i += 256) {
        const float4 a = xm4[i];
        const float4 b = wn4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int k = (k4 << 2) + tid; k < K; k += 256) {
        acc += xm[k] * wn[k];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 32);
    }
    __shared__ float s_warps[8];
    if (lane == 0) s_warps[warp_id] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w_i = 0; w_i < 8; ++w_i) tot += s_warps[w_i];
        out[static_cast<std::size_t>(m) * N + n] = tot;
    }
}

__global__ void linear_bf16_kernel(const float* __restrict__ x,
                                   const uint16_t* __restrict__ w_bf16,
                                   int M, int N, int K,
                                   float* __restrict__ out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    const int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const float* xm = x + static_cast<std::size_t>(m) * K;
    const uint16_t* wn = w_bf16 + static_cast<std::size_t>(n) * K;
    float acc = 0.0f;
    const int k4 = K >> 2;
    const float4* xm4 = reinterpret_cast<const float4*>(xm);
    const uint2* wn4 = reinterpret_cast<const uint2*>(wn);
    for (int i = lane; i < k4; i += 32) {
        const float4 a = xm4[i];
        const uint2 raw = wn4[i];
        const float b0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        const float b1 = __uint_as_float(raw.x & 0xFFFF0000u);
        const float b2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        const float b3 = __uint_as_float(raw.y & 0xFFFF0000u);
        acc += a.x * b0 + a.y * b1 + a.z * b2 + a.w * b3;
    }
    for (int k = (k4 << 2) + lane; k < K; k += 32) {
        acc += xm[k] * __uint_as_float(static_cast<uint32_t>(wn[k]) << 16);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 32);
    }
    if (lane == 0) {
        out[static_cast<std::size_t>(m) * N + n] = acc;
    }
}

// ---------------------------------------------------------------------------
// 3b. linear_fp8_wmma: gfx1201 native 16x16x16 FP8 WMMA prefill kernel.
// ---------------------------------------------------------------------------
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));

__global__ void linear_fp8_wmma_kernel(const uint8_t* __restrict__ a_q,
                                       const float* __restrict__ a_s,
                                       const uint8_t* __restrict__ w_q,
                                       const float* __restrict__ w_s,
                                       int M, int N, int K,
                                       float* __restrict__ out) {
    const int n_base = blockIdx.x * 16;
    const int m_base = blockIdx.y * 16;
    const int l = threadIdx.x;
    const int kb_cnt = K / 32;

    const int row_a = m_base + (l & 15);
    const int col_b = n_base + (l & 15);
    const int k_half = (l >> 4) * 8;

    v8f total_c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kb = 0; kb < kb_cnt; ++kb) {
        v8f blk_c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int k_off = kb * 32 + k_sub * 16 + k_half;
            v2i a_vec = {0, 0};
            v2i b_vec = {0, 0};
            if (row_a < M) {
                const uint8_t* pa = a_q + static_cast<std::size_t>(row_a) * K + k_off;
                a_vec[0] = *reinterpret_cast<const int*>(pa);
                a_vec[1] = *reinterpret_cast<const int*>(pa + 4);
            }
            if (col_b < N) {
                const uint8_t* pb = w_q + static_cast<std::size_t>(col_b) * K + k_off;
                b_vec[0] = *reinterpret_cast<const int*>(pb);
                b_vec[1] = *reinterpret_cast<const int*>(pb + 4);
            }
            v8f sub_c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if PROMETHEVS_HAS_WMMA_FP8_GFX12
            sub_c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_vec, b_vec, sub_c);
#else
            (void)a_vec; (void)b_vec;
#endif
            blk_c += sub_c;
        }
        const float ws_val = (col_b < N) ? w_s[static_cast<std::size_t>(col_b / 32) * kb_cnt + kb] : 0.0f;
        const int r0 = m_base + (l >> 4) * 8;
        for (int idx = 0; idx < 8; ++idx) {
            const int r = r0 + idx;
            if (r < M && col_b < N) {
                total_c[idx] += blk_c[idx] * a_s[static_cast<std::size_t>(r) * kb_cnt + kb] * ws_val;
            }
        }
    }

    const int r0 = m_base + (l >> 4) * 8;
    for (int idx = 0; idx < 8; ++idx) {
        const int r = r0 + idx;
        if (r < M && col_b < N) {
            out[static_cast<std::size_t>(r) * N + col_b] = total_c[idx];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. expert_fp4_swiglu: 8-row tile per 256-thread block (r = tid&7, k_lane = tid>>3)
//    matching b2 kernels' exact summation & reduction order for bit-exact b2==fp4!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp4_row_dot_k_partial(const float* __restrict__ xm,
                                                       const uint8_t* __restrict__ w_c_row,
                                                       const uint8_t* __restrict__ w_s_row,
                                                       int kb_cnt, int k_lane) {
    const float4* xm4 = reinterpret_cast<const float4*>(xm);
    const uint4* wc16 = reinterpret_cast<const uint4*>(w_c_row);
    float acc = 0.0f;
    for (int kb = k_lane; kb < kb_cnt; kb += 32) {
        const uint4 c = wc16[kb];
        const float4* x4 = xm4 + static_cast<std::size_t>(kb) * 8;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        {
            const float4 a0 = x4[0], a4 = x4[4];
            p0 = fmaf(e2m1_decode_dev(c.x & 0xFu), a0.x, p0);
            p0 = fmaf(e2m1_decode_dev((c.x >> 4) & 0xFu), a0.y, p0);
            p0 = fmaf(e2m1_decode_dev((c.x >> 8) & 0xFu), a0.z, p0);
            p0 = fmaf(e2m1_decode_dev((c.x >> 12) & 0xFu), a0.w, p0);
            p0 = fmaf(e2m1_decode_dev(c.z & 0xFu), a4.x, p0);
            p0 = fmaf(e2m1_decode_dev((c.z >> 4) & 0xFu), a4.y, p0);
            p0 = fmaf(e2m1_decode_dev((c.z >> 8) & 0xFu), a4.z, p0);
            p0 = fmaf(e2m1_decode_dev((c.z >> 12) & 0xFu), a4.w, p0);
        }
        {
            const float4 a1 = x4[1], a5 = x4[5];
            p1 = fmaf(e2m1_decode_dev((c.x >> 16) & 0xFu), a1.x, p1);
            p1 = fmaf(e2m1_decode_dev((c.x >> 20) & 0xFu), a1.y, p1);
            p1 = fmaf(e2m1_decode_dev((c.x >> 24) & 0xFu), a1.z, p1);
            p1 = fmaf(e2m1_decode_dev((c.x >> 28) & 0xFu), a1.w, p1);
            p1 = fmaf(e2m1_decode_dev((c.z >> 16) & 0xFu), a5.x, p1);
            p1 = fmaf(e2m1_decode_dev((c.z >> 20) & 0xFu), a5.y, p1);
            p1 = fmaf(e2m1_decode_dev((c.z >> 24) & 0xFu), a5.z, p1);
            p1 = fmaf(e2m1_decode_dev((c.z >> 28) & 0xFu), a5.w, p1);
        }
        {
            const float4 a2 = x4[2], a6 = x4[6];
            p2 = fmaf(e2m1_decode_dev(c.y & 0xFu), a2.x, p2);
            p2 = fmaf(e2m1_decode_dev((c.y >> 4) & 0xFu), a2.y, p2);
            p2 = fmaf(e2m1_decode_dev((c.y >> 8) & 0xFu), a2.z, p2);
            p2 = fmaf(e2m1_decode_dev((c.y >> 12) & 0xFu), a2.w, p2);
            p2 = fmaf(e2m1_decode_dev(c.w & 0xFu), a6.x, p2);
            p2 = fmaf(e2m1_decode_dev((c.w >> 4) & 0xFu), a6.y, p2);
            p2 = fmaf(e2m1_decode_dev((c.w >> 8) & 0xFu), a6.z, p2);
            p2 = fmaf(e2m1_decode_dev((c.w >> 12) & 0xFu), a6.w, p2);
        }
        {
            const float4 a3 = x4[3], a7 = x4[7];
            p3 = fmaf(e2m1_decode_dev((c.y >> 16) & 0xFu), a3.x, p3);
            p3 = fmaf(e2m1_decode_dev((c.y >> 20) & 0xFu), a3.y, p3);
            p3 = fmaf(e2m1_decode_dev((c.y >> 24) & 0xFu), a3.z, p3);
            p3 = fmaf(e2m1_decode_dev((c.y >> 28) & 0xFu), a3.w, p3);
            p3 = fmaf(e2m1_decode_dev((c.w >> 16) & 0xFu), a7.x, p3);
            p3 = fmaf(e2m1_decode_dev((c.w >> 20) & 0xFu), a7.y, p3);
            p3 = fmaf(e2m1_decode_dev((c.w >> 24) & 0xFu), a7.z, p3);
            p3 = fmaf(e2m1_decode_dev((c.w >> 28) & 0xFu), a7.w, p3);
        }
        acc = fmaf((p0 + p1) + (p2 + p3), e8m0_decode_dev(w_s_row[kb]), acc);
    }
    acc += __shfl_down(acc, 16, 32);
    acc += __shfl_down(acc, 8, 32);
    return acc;
}

__global__ void gate_up_swiglu_fp4_kernel(const float* __restrict__ x, int M, int D, int FF,
                                          const uint8_t* __restrict__ w1_c,
                                          const uint8_t* __restrict__ w1_s,
                                          const uint8_t* __restrict__ w3_c,
                                          const uint8_t* __restrict__ w3_s,
                                          float swiglu_limit,
                                          float* __restrict__ hidden) {
    __shared__ float s_red1[8][8];
    __shared__ float s_red3[8][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int f = blockIdx.x * 8 + r;
    const int m = blockIdx.y;
    if (m >= M) return;

    const int kb_cnt = D >> 5;
    const std::size_t kh = static_cast<std::size_t>(D) >> 1;
    const float* xm = x + static_cast<std::size_t>(m) * D;

    float a1 = 0.0f, a3 = 0.0f;
    if (f < FF) {
        a1 = fp4_row_dot_k_partial(xm, w1_c + static_cast<std::size_t>(f) * kh,
                                   w1_s + static_cast<std::size_t>(f) * kb_cnt, kb_cnt, k_lane);
        a3 = fp4_row_dot_k_partial(xm, w3_c + static_cast<std::size_t>(f) * kh,
                                   w3_s + static_cast<std::size_t>(f) * kb_cnt, kb_cnt, k_lane);
    }
    if (lane < 8) {
        s_red1[warp_id][lane] = a1;
        s_red3[warp_id][lane] = a3;
    }
    __syncthreads();
    if (tid < 8) {
        const int f_out = blockIdx.x * 8 + tid;
        if (f_out < FF) {
            float gf = ((s_red1[0][tid] + s_red1[1][tid]) + (s_red1[2][tid] + s_red1[3][tid]) +
                        (s_red1[4][tid] + s_red1[5][tid]) + (s_red1[6][tid] + s_red1[7][tid])) * 0.5f;
            float uf = ((s_red3[0][tid] + s_red3[1][tid]) + (s_red3[2][tid] + s_red3[3][tid]) +
                        (s_red3[4][tid] + s_red3[5][tid]) + (s_red3[6][tid] + s_red3[7][tid])) * 0.5f;
            if (swiglu_limit > 0.0f) {
                gf = fminf(gf, swiglu_limit);
                uf = fminf(fmaxf(uf, -swiglu_limit), swiglu_limit);
            }
            const float sig = 1.0f / (1.0f + expf(-gf));
            hidden[static_cast<std::size_t>(m) * FF + f_out] = (gf * sig) * uf;
        }
    }
}

__global__ void down_proj_fp4_kernel(const float* __restrict__ hidden, int M, int D, int FF,
                                     const uint8_t* __restrict__ w2_c,
                                     const uint8_t* __restrict__ w2_s,
                                     const float* __restrict__ route_w,
                                     float* __restrict__ out) {
    __shared__ float s_red[8][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int d = blockIdx.x * 8 + r;
    const int m = blockIdx.y;
    if (m >= M) return;

    const int kb_cnt = FF >> 5;
    const std::size_t kh = static_cast<std::size_t>(FF) >> 1;
    const float* hm = hidden + static_cast<std::size_t>(m) * FF;

    float acc = 0.0f;
    if (d < D) {
        acc = fp4_row_dot_k_partial(hm, w2_c + static_cast<std::size_t>(d) * kh,
                                    w2_s + static_cast<std::size_t>(d) * kb_cnt, kb_cnt, k_lane);
    }
    if (lane < 8) {
        s_red[warp_id][lane] = acc;
    }
    __syncthreads();
    if (tid < 8) {
        const int d_out = blockIdx.x * 8 + tid;
        if (d_out < D) {
            const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]) +
                               (s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid])) * 0.5f;
            const float rw = route_w ? route_w[m] : 1.0f;
            out[static_cast<std::size_t>(m) * D + d_out] = sum * rw;
        }
    }
}

__global__ void down_proj_fp4_accum_kernel(const float* __restrict__ hidden, int M, int D, int FF,
                                           const uint8_t* __restrict__ w2_c,
                                           const uint8_t* __restrict__ w2_s,
                                           const float* __restrict__ route_w,
                                           const int* __restrict__ tok_ids,
                                           float* __restrict__ out_accum) {
    __shared__ float s_red[8][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int d = blockIdx.x * 8 + r;
    const int m = blockIdx.y;
    if (m >= M) return;

    const int kb_cnt = FF >> 5;
    const std::size_t kh = static_cast<std::size_t>(FF) >> 1;
    const float* hm = hidden + static_cast<std::size_t>(m) * FF;

    float acc = 0.0f;
    if (d < D) {
        acc = fp4_row_dot_k_partial(hm, w2_c + static_cast<std::size_t>(d) * kh,
                                    w2_s + static_cast<std::size_t>(d) * kb_cnt, kb_cnt, k_lane);
    }
    if (lane < 8) {
        s_red[warp_id][lane] = acc;
    }
    __syncthreads();
    if (tid < 8) {
        const int d_out = blockIdx.x * 8 + tid;
        if (d_out < D) {
            const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]) +
                               (s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid])) * 0.5f;
            const float rw = route_w ? route_w[m] : 1.0f;
            const int tok = tok_ids[m];
            out_accum[static_cast<std::size_t>(tok) * D + d_out] += sum * rw;
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. GPU-side bit-exact plv1 -> FP4 restoration (1 thread per 8-row group g).
//     Reads b2v1 (already in VRAM) + plv1 section, restores exact FP4 codes & scales.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint8_t plv1_read_4bits(const uint8_t* pbase, std::size_t& bitpos) {
    const std::size_t bo = bitpos >> 3;
    const uint32_t w = static_cast<uint32_t>(pbase[bo]) |
                       (static_cast<uint32_t>(pbase[bo + 1]) << 8);
    const uint8_t nib = static_cast<uint8_t>((w >> (bitpos & 7)) & 0xFu);
    bitpos += 4;
    return nib;
}

__device__ __forceinline__ uint8_t plv1_read_1bit(const uint8_t* pbase, std::size_t& bitpos) {
    const std::size_t bo = bitpos >> 3;
    const uint8_t b = static_cast<uint8_t>((pbase[bo] >> (bitpos & 7)) & 1u);
    bitpos += 1;
    return b;
}

__global__ void restore_plv1_matrix_kernel(const uint8_t* __restrict__ b2sec,
                                           const uint8_t* __restrict__ plsec,
                                           const uint8_t* __restrict__ plv1_lut,
                                           uint32_t N, uint32_t K,
                                           uint32_t zero_sign,
                                           uint64_t field_off,
                                           uint64_t table_off,
                                           uint64_t patch_off,
                                           uint8_t* __restrict__ out_codes,
                                           uint8_t* __restrict__ out_scales) {
    // Load 1365 * 16 = 21,840 B LUT into LDS once per block via uint4 (1365 uint4s).
    __shared__ uint8_t s_lut[1365 * 16];
    const uint4* lut_src = reinterpret_cast<const uint4*>(plv1_lut);
    uint4* lut_dst = reinterpret_cast<uint4*>(s_lut);
    for (int i = threadIdx.x; i < 1365; i += blockDim.x) {
        lut_dst[i] = lut_src[i];
    }
    __syncthreads();

    const uint32_t ngroups = N >> 3;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;

    const uint32_t ncb = K >> 5;
    const std::size_t kh = static_cast<std::size_t>(K) >> 1;
    const std::size_t kb = static_cast<std::size_t>(ncb);
    const std::size_t ntiles = static_cast<std::size_t>(ngroups) * ncb;

    const uint8_t* b2_meta_base = b2sec + ntiles * 64;
    const uint8_t* field_base = plsec + field_off;
    const uint32_t* table = reinterpret_cast<const uint32_t*>(plsec + table_off);
    const uint8_t* pbase = plsec + patch_off + table[g];
    std::size_t bitpos = 0;

    // Pass 1: LUT decode + 4-bit escape patching (exact Contract E1 order).
    for (uint32_t cb_idx = 0; cb_idx < ncb; ++cb_idx) {
        const std::size_t t = static_cast<std::size_t>(g) * ncb + cb_idx;
        const uint8_t* b2_ctile = b2sec + t * 64;
        const uint8_t* b2_mtile = b2_meta_base + t * 19;
        const uint8_t* f_tile = field_base + t * 64;

        uint32_t ranks[8];
        for (uint32_t r = 0; r < 8; ++r) {
            const int bit0 = 11 * static_cast<int>(r);
            const int byte0 = bit0 >> 3;
            const int shift = bit0 & 7;
            const uint32_t w = static_cast<uint32_t>(b2_mtile[byte0]) |
                               (static_cast<uint32_t>(b2_mtile[byte0 + 1]) << 8) |
                               (static_cast<uint32_t>(b2_mtile[byte0 + 2]) << 16);
            ranks[r] = (w >> shift) & 0x7FFu;
            if (out_scales) {
                out_scales[static_cast<std::size_t>(g * 8 + r) * kb + cb_idx] = b2_mtile[11 + r];
            }
        }

        for (uint32_t rp = 0; rp < 8; rp += 2) {
            const uint8_t* lut0 = s_lut + static_cast<std::size_t>(ranks[rp]) * 16;
            const uint8_t* lut1 = s_lut + static_cast<std::size_t>(ranks[rp + 1]) * 16;
            const uint8_t* bc0 = b2_ctile + rp * 8;
            const uint8_t* bc1 = b2_ctile + (rp + 1) * 8;
            const uint8_t* fc0 = f_tile + rp * 8;
            const uint8_t* fc1 = f_tile + (rp + 1) * 8;

            uint8_t d0[16], d1[16];
            uint32_t ev_esc = 0, od_esc = 0;

            for (int j = 0; j < 8; ++j) {
                const uint8_t b0 = bc0[j], f0 = fc0[j];
                const uint8_t e0 = (b0 & 3u) | ((f0 & 3u) << 2);
                const uint8_t o0 = ((b0 >> 4) & 3u) | (((f0 >> 4) & 3u) << 2);
                d0[j] = static_cast<uint8_t>(lut0[e0] | (lut0[o0] << 4));
                if (e0 > 11u) ev_esc |= (1u << j);
                if (o0 > 11u) od_esc |= (1u << j);

                const uint8_t e0h = ((b0 >> 2) & 3u) | (((f0 >> 2) & 3u) << 2);
                const uint8_t o0h = ((b0 >> 6) & 3u) | (((f0 >> 6) & 3u) << 2);
                d0[j + 8] = static_cast<uint8_t>(lut0[e0h] | (lut0[o0h] << 4));
                if (e0h > 11u) ev_esc |= (1u << (j + 8));
                if (o0h > 11u) od_esc |= (1u << (j + 8));

                const uint8_t b1 = bc1[j], f1 = fc1[j];
                const uint8_t e1 = (b1 & 3u) | ((f1 & 3u) << 2);
                const uint8_t o1 = ((b1 >> 4) & 3u) | (((f1 >> 4) & 3u) << 2);
                d1[j] = static_cast<uint8_t>(lut1[e1] | (lut1[o1] << 4));
                if (e1 > 11u) ev_esc |= (1u << (j + 16));
                if (o1 > 11u) od_esc |= (1u << (j + 16));

                const uint8_t e1h = ((b1 >> 2) & 3u) | (((f1 >> 2) & 3u) << 2);
                const uint8_t o1h = ((b1 >> 6) & 3u) | (((f1 >> 6) & 3u) << 2);
                d1[j + 8] = static_cast<uint8_t>(lut1[e1h] | (lut1[o1h] << 4));
                if (e1h > 11u) ev_esc |= (1u << (j + 24));
                if (o1h > 11u) od_esc |= (1u << (j + 24));
            }

            while (ev_esc) {
                const int j = __ffs(ev_esc) - 1;
                ev_esc &= ev_esc - 1;
                const uint8_t nib = plv1_read_4bits(pbase, bitpos);
                if (j < 16) d0[j] = static_cast<uint8_t>((d0[j] & 0xF0u) | nib);
                else        d1[j - 16] = static_cast<uint8_t>((d1[j - 16] & 0xF0u) | nib);
            }
            while (od_esc) {
                const int j = __ffs(od_esc) - 1;
                od_esc &= od_esc - 1;
                const uint8_t nib = plv1_read_4bits(pbase, bitpos);
                if (j < 16) d0[j] = static_cast<uint8_t>((d0[j] & 0x0Fu) | (nib << 4));
                else        d1[j - 16] = static_cast<uint8_t>((d1[j - 16] & 0x0Fu) | (nib << 4));
            }

            uint8_t* dst0 = out_codes + static_cast<std::size_t>(g * 8 + rp) * kh + static_cast<std::size_t>(cb_idx) * 16;
            uint8_t* dst1 = out_codes + static_cast<std::size_t>(g * 8 + rp + 1) * kh + static_cast<std::size_t>(cb_idx) * 16;
            for (int j = 0; j < 16; ++j) {
                dst0[j] = d0[j];
                dst1[j] = d1[j];
            }
        }
    }

    // Pass 2: 1-bit zero_sign restoration (-0 nibble 8).
    if (zero_sign) {
        for (uint32_t cb_idx = 0; cb_idx < ncb; ++cb_idx) {
            for (uint32_t rp = 0; rp < 8; rp += 2) {
                uint8_t* dst0 = out_codes + static_cast<std::size_t>(g * 8 + rp) * kh + static_cast<std::size_t>(cb_idx) * 16;
                uint8_t* dst1 = out_codes + static_cast<std::size_t>(g * 8 + rp + 1) * kh + static_cast<std::size_t>(cb_idx) * 16;
                for (int j = 0; j < 16; ++j) {
                    if ((dst0[j] & 0x0Fu) == 0u && plv1_read_1bit(pbase, bitpos)) dst0[j] |= 0x08u;
                }
                for (int j = 0; j < 16; ++j) {
                    if ((dst1[j] & 0x0Fu) == 0u && plv1_read_1bit(pbase, bitpos)) dst1[j] |= 0x08u;
                }
                for (int j = 0; j < 16; ++j) {
                    if ((dst0[j] >> 4) == 0u && plv1_read_1bit(pbase, bitpos)) dst0[j] |= 0x80u;
                }
                for (int j = 0; j < 16; ++j) {
                    if ((dst1[j] >> 4) == 0u && plv1_read_1bit(pbase, bitpos)) dst1[j] |= 0x80u;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. expert_b2_swiglu: Decodes b2v1 [codes stream][meta stream] directly on GPU
//    using constant-memory 1365-entry gv LUT!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t extract_b2_rank(const uint8_t* mtile, int r) {
    const int bit0 = 11 * r;
    const int byte0 = bit0 >> 3;
    const int shift = bit0 & 7;
    const uint32_t w = static_cast<uint32_t>(mtile[byte0]) |
                       (static_cast<uint32_t>(mtile[byte0 + 1]) << 8) |
                       (static_cast<uint32_t>(mtile[byte0 + 2]) << 16);
    return (w >> shift) & 0x7FFu;
}

// K-block-per-lane b2 dot product: each lane processes 1 full 32-element K-block
// (1 uint64 code load, 1 rank unpack, 4 gv register loads, 8 float4 x loads, 1 scale),
// with ONLY ONE warp-32 reduction at the very end!
__device__ __forceinline__ float b2_dot32_block(const float4* __restrict__ x4,
                                                uint64_t c64,
                                                const float g[4]) {
    // Contract E1 bit layout in c_row8[0..7]:
    // byte b (0..7) holds elements:
    //   bits 1..0: elem 2*b       (even, low half)
    //   bits 3..2: elem 16 + 2*b  (even, high half)
    //   bits 5..4: elem 2*b + 1   (odd, low half)
    //   bits 7..6: elem 17 + 2*b  (odd, high half)
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    const uint32_t lo32 = static_cast<uint32_t>(c64);
    const uint32_t hi32 = static_cast<uint32_t>(c64 >> 32);
    // Low 16 elements (x4[0..3]) and high 16 elements (x4[4..7]):
    {
        const float4 a0 = x4[0], a4 = x4[4];
        p0 = fmaf(g[lo32 & 3u], a0.x, p0);
        p0 = fmaf(g[(lo32 >> 4) & 3u], a0.y, p0);
        p0 = fmaf(g[(lo32 >> 8) & 3u], a0.z, p0);
        p0 = fmaf(g[(lo32 >> 12) & 3u], a0.w, p0);
        p0 = fmaf(g[(lo32 >> 2) & 3u], a4.x, p0);
        p0 = fmaf(g[(lo32 >> 6) & 3u], a4.y, p0);
        p0 = fmaf(g[(lo32 >> 10) & 3u], a4.z, p0);
        p0 = fmaf(g[(lo32 >> 14) & 3u], a4.w, p0);
    }
    {
        const float4 a1 = x4[1], a5 = x4[5];
        const uint32_t s = lo32 >> 16;
        p1 = fmaf(g[s & 3u], a1.x, p1);
        p1 = fmaf(g[(s >> 4) & 3u], a1.y, p1);
        p1 = fmaf(g[(s >> 8) & 3u], a1.z, p1);
        p1 = fmaf(g[(s >> 12) & 3u], a1.w, p1);
        p1 = fmaf(g[(s >> 2) & 3u], a5.x, p1);
        p1 = fmaf(g[(s >> 6) & 3u], a5.y, p1);
        p1 = fmaf(g[(s >> 10) & 3u], a5.z, p1);
        p1 = fmaf(g[(s >> 14) & 3u], a5.w, p1);
    }
    {
        const float4 a2 = x4[2], a6 = x4[6];
        p2 = fmaf(g[hi32 & 3u], a2.x, p2);
        p2 = fmaf(g[(hi32 >> 4) & 3u], a2.y, p2);
        p2 = fmaf(g[(hi32 >> 8) & 3u], a2.z, p2);
        p2 = fmaf(g[(hi32 >> 12) & 3u], a2.w, p2);
        p2 = fmaf(g[(hi32 >> 2) & 3u], a6.x, p2);
        p2 = fmaf(g[(hi32 >> 6) & 3u], a6.y, p2);
        p2 = fmaf(g[(hi32 >> 10) & 3u], a6.z, p2);
        p2 = fmaf(g[(hi32 >> 14) & 3u], a6.w, p2);
    }
    {
        const float4 a3 = x4[3], a7 = x4[7];
        const uint32_t s = hi32 >> 16;
        p3 = fmaf(g[s & 3u], a3.x, p3);
        p3 = fmaf(g[(s >> 4) & 3u], a3.y, p3);
        p3 = fmaf(g[(s >> 8) & 3u], a3.z, p3);
        p3 = fmaf(g[(s >> 12) & 3u], a3.w, p3);
        p3 = fmaf(g[(s >> 2) & 3u], a7.x, p3);
        p3 = fmaf(g[(s >> 6) & 3u], a7.y, p3);
        p3 = fmaf(g[(s >> 10) & 3u], a7.z, p3);
        p3 = fmaf(g[(s >> 14) & 3u], a7.w, p3);
    }
    return (p0 + p1) + (p2 + p3);
}

__device__ __forceinline__ void load_gv_lds(uint32_t* s_gv) {
    for (int i = threadIdx.x; i < 1365; i += 256) {
        s_gv[i] = d_b2_gv_u32[i];
    }
    __syncthreads();
}

__device__ __forceinline__ void unpack_gv4(uint32_t gv4, float g[4]) {
    g[0] = static_cast<float>(static_cast<int8_t>(gv4 & 0xFFu));
    g[1] = static_cast<float>(static_cast<int8_t>((gv4 >> 8) & 0xFFu));
    g[2] = static_cast<float>(static_cast<int8_t>((gv4 >> 16) & 0xFFu));
    g[3] = static_cast<float>(static_cast<int8_t>(gv4 >> 24));
}

__device__ __forceinline__ float b2_row_dot_k_partial(const float* __restrict__ xm,
                                                      const uint8_t* __restrict__ b2_sec,
                                                      const uint32_t* __restrict__ s_gv,
                                                      int N, int K, int rt, int r, int k_lane) {
    const std::size_t ncb = static_cast<std::size_t>(K) >> 5;
    const std::size_t nt = (static_cast<std::size_t>(N) >> 3) * ncb;
    const uint8_t* codes_base = b2_sec;
    const uint8_t* meta_base = b2_sec + nt * 64;
    const float4* xm4 = reinterpret_cast<const float4*>(xm);

    float acc = 0.0f;
    for (std::size_t cb = static_cast<std::size_t>(k_lane); cb < ncb; cb += 32) {
        const std::size_t t = static_cast<std::size_t>(rt) * ncb + cb;
        // Coalesced 64B load across 8 consecutive lanes (r = 0..7) for the same tile t!
        const uint64_t c64 = *reinterpret_cast<const uint64_t*>(codes_base + t * 64 + r * 8);
        const uint8_t* mtile = meta_base + t * 19;
        const uint32_t rank = extract_b2_rank(mtile, r);
        float g[4];
        unpack_gv4(s_gv[rank], g);
        acc = fmaf(b2_dot32_block(xm4 + cb * 8, c64, g), e8m0_decode_dev(mtile[11 + r]), acc);
    }
    acc += __shfl_down(acc, 16, 32);
    acc += __shfl_down(acc, 8, 32);
    return acc;
}

__global__ void gate_up_swiglu_b2_kernel(const float* __restrict__ x, int M, int D, int FF,
                                         const uint8_t* __restrict__ b2_w1,
                                         const uint8_t* __restrict__ b2_w3,
                                         float swiglu_limit,
                                         float* __restrict__ hidden) {
    __shared__ uint32_t s_gv[1365];
    __shared__ float s_red1[8][8];
    __shared__ float s_red3[8][8];
    load_gv_lds(s_gv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int rt = blockIdx.x;
    const int f = rt * 8 + r;
    const int m = blockIdx.y;
    if (m >= M) return;

    const std::size_t ncb = static_cast<std::size_t>(D) >> 5;
    const std::size_t nt = (static_cast<std::size_t>(FF) >> 3) * ncb;
    const uint8_t* meta1 = b2_w1 + nt * 64;
    const uint8_t* meta3 = b2_w3 + nt * 64;
    const float4* xm4 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(m) * D);

    float acc1 = 0.0f;
    float acc3 = 0.0f;
    if (f < FF) {
        for (std::size_t cb = static_cast<std::size_t>(k_lane); cb < ncb; cb += 32) {
            const std::size_t t = static_cast<std::size_t>(rt) * ncb + cb;
            const float4* xb = xm4 + cb * 8;

            const uint64_t c1 = *reinterpret_cast<const uint64_t*>(b2_w1 + t * 64 + r * 8);
            const uint8_t* m1 = meta1 + t * 19;
            float g1[4];
            unpack_gv4(s_gv[extract_b2_rank(m1, r)], g1);
            acc1 = fmaf(b2_dot32_block(xb, c1, g1), e8m0_decode_dev(m1[11 + r]), acc1);

            const uint64_t c3 = *reinterpret_cast<const uint64_t*>(b2_w3 + t * 64 + r * 8);
            const uint8_t* m3 = meta3 + t * 19;
            float g3[4];
            unpack_gv4(s_gv[extract_b2_rank(m3, r)], g3);
            acc3 = fmaf(b2_dot32_block(xb, c3, g3), e8m0_decode_dev(m3[11 + r]), acc3);
        }
    }
    acc1 += __shfl_down(acc1, 16, 32);
    acc1 += __shfl_down(acc1, 8, 32);
    acc3 += __shfl_down(acc3, 16, 32);
    acc3 += __shfl_down(acc3, 8, 32);
    if (lane < 8) {
        s_red1[warp_id][lane] = acc1;
        s_red3[warp_id][lane] = acc3;
    }
    __syncthreads();
    if (tid < 8) {
        const int f_out = rt * 8 + tid;
        if (f_out < FF) {
            float gf = ((s_red1[0][tid] + s_red1[1][tid]) + (s_red1[2][tid] + s_red1[3][tid]) +
                        (s_red1[4][tid] + s_red1[5][tid]) + (s_red1[6][tid] + s_red1[7][tid])) * 0.5f;
            float uf = ((s_red3[0][tid] + s_red3[1][tid]) + (s_red3[2][tid] + s_red3[3][tid]) +
                        (s_red3[4][tid] + s_red3[5][tid]) + (s_red3[6][tid] + s_red3[7][tid])) * 0.5f;
            if (swiglu_limit > 0.0f) {
                gf = fminf(gf, swiglu_limit);
                uf = fminf(fmaxf(uf, -swiglu_limit), swiglu_limit);
            }
            const float sig = 1.0f / (1.0f + expf(-gf));
            hidden[static_cast<std::size_t>(m) * FF + f_out] = (gf * sig) * uf;
        }
    }
}

__global__ void down_proj_b2_kernel(const float* __restrict__ hidden, int M, int D, int FF,
                                    const uint8_t* __restrict__ b2_w2,
                                    const float* __restrict__ route_w,
                                    float* __restrict__ out) {
    __shared__ uint32_t s_gv[1365];
    __shared__ float s_red[8][8];
    load_gv_lds(s_gv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int rt = blockIdx.x;
    const int d = rt * 8 + r;
    const int m = blockIdx.y;
    if (m >= M) return;

    const float* hm = hidden + static_cast<std::size_t>(m) * FF;
    float acc = (d < D) ? b2_row_dot_k_partial(hm, b2_w2, s_gv, D, FF, rt, r, k_lane) : 0.0f;
    if (lane < 8) s_red[warp_id][lane] = acc;
    __syncthreads();
    if (tid < 8) {
        const int d_out = rt * 8 + tid;
        if (d_out < D) {
            const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]) +
                               (s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid])) * 0.5f;
            const float rw = route_w ? route_w[m] : 1.0f;
            out[static_cast<std::size_t>(m) * D + d_out] = sum * rw;
        }
    }
}

__global__ void down_proj_b2_accum_kernel(const float* __restrict__ hidden, int M, int D, int FF,
                                          const uint8_t* __restrict__ b2_w2,
                                          const float* __restrict__ route_w,
                                          const int* __restrict__ tok_ids,
                                          float* __restrict__ out_accum) {
    __shared__ uint32_t s_gv[1365];
    __shared__ float s_red[8][8];
    load_gv_lds(s_gv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int rt = blockIdx.x;
    const int d = rt * 8 + r;
    const int m = blockIdx.y;
    if (m >= M) return;

    const float* hm = hidden + static_cast<std::size_t>(m) * FF;
    float acc = (d < D) ? b2_row_dot_k_partial(hm, b2_w2, s_gv, D, FF, rt, r, k_lane) : 0.0f;
    if (lane < 8) s_red[warp_id][lane] = acc;
    __syncthreads();
    if (tid < 8) {
        const int d_out = rt * 8 + tid;
        if (d_out < D) {
            const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]) +
                               (s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid])) * 0.5f;
            const float rw = route_w ? route_w[m] : 1.0f;
            const int tok = tok_ids[m];
            out_accum[static_cast<std::size_t>(tok) * D + d_out] += sum * rw;
        }
    }
}

// Batched M=1 b2 kernels: run all K_act experts in 2 kernel launches per layer!
struct B2BatchedM1Desc {
    const uint8_t* b2_w1;
    const uint8_t* b2_w2;
    const uint8_t* b2_w3;
    float route_w;
};

__global__ void gate_up_swiglu_b2_batched_m1_kernel(const float* __restrict__ x,
                                                    const B2BatchedM1Desc* __restrict__ descs,
                                                    int n_tasks, int D, int FF,
                                                    float swiglu_limit,
                                                    float* __restrict__ hidden_all) {
    __shared__ uint32_t s_gv[1365];
    __shared__ float s_red1[8][8];
    __shared__ float s_red3[8][8];
    load_gv_lds(s_gv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int rt = blockIdx.x;
    const int f = rt * 8 + r;
    const int ei = blockIdx.y;
    if (ei >= n_tasks) return;

    const uint8_t* b2_w1 = descs[ei].b2_w1;
    const uint8_t* b2_w3 = descs[ei].b2_w3;
    const std::size_t ncb = static_cast<std::size_t>(D) >> 5;
    const std::size_t nt = (static_cast<std::size_t>(FF) >> 3) * ncb;
    const uint8_t* meta1 = b2_w1 + nt * 64;
    const uint8_t* meta3 = b2_w3 + nt * 64;
    const float4* xm4 = reinterpret_cast<const float4*>(x);

    float acc1 = 0.0f;
    float acc3 = 0.0f;
    if (f < FF) {
        for (std::size_t cb = static_cast<std::size_t>(k_lane); cb < ncb; cb += 32) {
            const std::size_t t = static_cast<std::size_t>(rt) * ncb + cb;
            const float4* xb = xm4 + cb * 8;

            const uint64_t c1 = *reinterpret_cast<const uint64_t*>(b2_w1 + t * 64 + r * 8);
            const uint8_t* m1 = meta1 + t * 19;
            float g1[4];
            unpack_gv4(s_gv[extract_b2_rank(m1, r)], g1);
            acc1 = fmaf(b2_dot32_block(xb, c1, g1), e8m0_decode_dev(m1[11 + r]), acc1);

            const uint64_t c3 = *reinterpret_cast<const uint64_t*>(b2_w3 + t * 64 + r * 8);
            const uint8_t* m3 = meta3 + t * 19;
            float g3[4];
            unpack_gv4(s_gv[extract_b2_rank(m3, r)], g3);
            acc3 = fmaf(b2_dot32_block(xb, c3, g3), e8m0_decode_dev(m3[11 + r]), acc3);
        }
    }
    acc1 += __shfl_down(acc1, 16, 32);
    acc1 += __shfl_down(acc1, 8, 32);
    acc3 += __shfl_down(acc3, 16, 32);
    acc3 += __shfl_down(acc3, 8, 32);
    if (lane < 8) {
        s_red1[warp_id][lane] = acc1;
        s_red3[warp_id][lane] = acc3;
    }
    __syncthreads();
    if (tid < 8) {
        const int f_out = rt * 8 + tid;
        if (f_out < FF) {
            float gf = ((s_red1[0][tid] + s_red1[1][tid]) + (s_red1[2][tid] + s_red1[3][tid]) +
                        (s_red1[4][tid] + s_red1[5][tid]) + (s_red1[6][tid] + s_red1[7][tid])) * 0.5f;
            float uf = ((s_red3[0][tid] + s_red3[1][tid]) + (s_red3[2][tid] + s_red3[3][tid]) +
                        (s_red3[4][tid] + s_red3[5][tid]) + (s_red3[6][tid] + s_red3[7][tid])) * 0.5f;
            if (swiglu_limit > 0.0f) {
                gf = fminf(gf, swiglu_limit);
                uf = fminf(fmaxf(uf, -swiglu_limit), swiglu_limit);
            }
            const float sig = 1.0f / (1.0f + expf(-gf));
            hidden_all[static_cast<std::size_t>(ei) * FF + f_out] = (gf * sig) * uf;
        }
    }
}

__global__ void down_proj_b2_batched_reduce_m1_kernel(const float* __restrict__ hidden_all,
                                                      const B2BatchedM1Desc* __restrict__ descs,
                                                      int n_tasks, int D, int FF,
                                                      float* __restrict__ out) {
    __shared__ uint32_t s_gv[1365];
    __shared__ float s_red[8][8];
    load_gv_lds(s_gv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int rt = blockIdx.x;
    const int d = rt * 8 + r;

    float out_sum = 0.0f;
    for (int ei = 0; ei < n_tasks; ++ei) {
        const float* hm = hidden_all + static_cast<std::size_t>(ei) * FF;
        float acc = (d < D) ? b2_row_dot_k_partial(hm, descs[ei].b2_w2, s_gv, D, FF, rt, r, k_lane) : 0.0f;
        if (lane < 8) s_red[warp_id][lane] = acc;
        __syncthreads();
        if (tid < 8) {
            const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]) +
                               (s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid])) * 0.5f;
            out_sum += sum * descs[ei].route_w;
        }
        __syncthreads();
    }
    if (tid < 8) {
        const int d_out = rt * 8 + tid;
        if (d_out < D) {
            out[d_out] = out_sum;
        }
    }
}

// Multi-M b2 weight reuse kernels (M > 1): coalesced 8-lanes-per-tile + LDS s_gv!
__global__ void gate_up_swiglu_b2_multi_kernel(const float* __restrict__ x, int M, int D, int FF,
                                               const uint8_t* __restrict__ b2_w1,
                                               const uint8_t* __restrict__ b2_w3,
                                               float swiglu_limit,
                                               float* __restrict__ hidden) {
    __shared__ uint32_t s_gv[1365];
    __shared__ float s_red1[8][8];
    __shared__ float s_red3[8][8];
    load_gv_lds(s_gv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int rt = blockIdx.x;
    const int f = rt * 8 + r;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = ((m0 + 8) <= M) ? 8 : (M - m0);
    if (m_cnt <= 0) return;

    const std::size_t ncb = static_cast<std::size_t>(D) >> 5;
    const std::size_t nt = (static_cast<std::size_t>(FF) >> 3) * ncb;
    const uint8_t* meta1 = b2_w1 + nt * 64;
    const uint8_t* meta3 = b2_w3 + nt * 64;

    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (f < FF) {
        for (std::size_t cb = static_cast<std::size_t>(k_lane); cb < ncb; cb += 32) {
            const std::size_t t = static_cast<std::size_t>(rt) * ncb + cb;

            const uint64_t c1 = *reinterpret_cast<const uint64_t*>(b2_w1 + t * 64 + r * 8);
            const uint8_t* m1 = meta1 + t * 19;
            float g1[4];
            unpack_gv4(s_gv[extract_b2_rank(m1, r)], g1);
            const float s1 = e8m0_decode_dev(m1[11 + r]);

            const uint64_t c3 = *reinterpret_cast<const uint64_t*>(b2_w3 + t * 64 + r * 8);
            const uint8_t* m3 = meta3 + t * 19;
            float g3[4];
            unpack_gv4(s_gv[extract_b2_rank(m3, r)], g3);
            const float s3 = e8m0_decode_dev(m3[11 + r]);

            for (int mi = 0; mi < m_cnt; ++mi) {
                const float4* xb = reinterpret_cast<const float4*>(
                    x + static_cast<std::size_t>(m0 + mi) * D) + cb * 8;
                acc1[mi] = fmaf(b2_dot32_block(xb, c1, g1), s1, acc1[mi]);
                acc3[mi] = fmaf(b2_dot32_block(xb, c3, g3), s3, acc3[mi]);
            }
        }
    }
    for (int mi = 0; mi < m_cnt; ++mi) {
        acc1[mi] += __shfl_down(acc1[mi], 16, 32);
        acc1[mi] += __shfl_down(acc1[mi], 8, 32);
        acc3[mi] += __shfl_down(acc3[mi], 16, 32);
        acc3[mi] += __shfl_down(acc3[mi], 8, 32);
        if (lane < 8) {
            s_red1[warp_id][lane] = acc1[mi];
            s_red3[warp_id][lane] = acc3[mi];
        }
        __syncthreads();
        if (tid < 8) {
            const int f_out = rt * 8 + tid;
            if (f_out < FF) {
                float gf = ((s_red1[0][tid] + s_red1[1][tid]) + (s_red1[2][tid] + s_red1[3][tid]) +
                            (s_red1[4][tid] + s_red1[5][tid]) + (s_red1[6][tid] + s_red1[7][tid])) * 0.5f;
                float uf = ((s_red3[0][tid] + s_red3[1][tid]) + (s_red3[2][tid] + s_red3[3][tid]) +
                            (s_red3[4][tid] + s_red3[5][tid]) + (s_red3[6][tid] + s_red3[7][tid])) * 0.5f;
                if (swiglu_limit > 0.0f) {
                    gf = fminf(gf, swiglu_limit);
                    uf = fminf(fmaxf(uf, -swiglu_limit), swiglu_limit);
                }
                const float sig = 1.0f / (1.0f + expf(-gf));
                hidden[static_cast<std::size_t>(m0 + mi) * FF + f_out] = (gf * sig) * uf;
            }
        }
        __syncthreads();
    }
}

__global__ void down_proj_b2_multi_kernel(const float* __restrict__ hidden, int M, int D, int FF,
                                          const uint8_t* __restrict__ b2_w2,
                                          const float* __restrict__ route_w,
                                          float* __restrict__ out) {
    __shared__ uint32_t s_gv[1365];
    __shared__ float s_red[8][8];
    load_gv_lds(s_gv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int rt = blockIdx.x;
    const int d = rt * 8 + r;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = ((m0 + 8) <= M) ? 8 : (M - m0);
    if (m_cnt <= 0) return;

    const std::size_t ncb = static_cast<std::size_t>(FF) >> 5;
    const std::size_t nt = (static_cast<std::size_t>(D) >> 3) * ncb;
    const uint8_t* meta2 = b2_w2 + nt * 64;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (d < D) {
        for (std::size_t cb = static_cast<std::size_t>(k_lane); cb < ncb; cb += 32) {
            const std::size_t t = static_cast<std::size_t>(rt) * ncb + cb;
            const uint64_t c2 = *reinterpret_cast<const uint64_t*>(b2_w2 + t * 64 + r * 8);
            const uint8_t* m2 = meta2 + t * 19;
            float g2[4];
            unpack_gv4(s_gv[extract_b2_rank(m2, r)], g2);
            const float s2 = e8m0_decode_dev(m2[11 + r]);
            for (int mi = 0; mi < m_cnt; ++mi) {
                const float4* hb = reinterpret_cast<const float4*>(
                    hidden + static_cast<std::size_t>(m0 + mi) * FF) + cb * 8;
                acc[mi] = fmaf(b2_dot32_block(hb, c2, g2), s2, acc[mi]);
            }
        }
    }
    for (int mi = 0; mi < m_cnt; ++mi) {
        acc[mi] += __shfl_down(acc[mi], 16, 32);
        acc[mi] += __shfl_down(acc[mi], 8, 32);
        if (lane < 8) s_red[warp_id][lane] = acc[mi];
        __syncthreads();
        if (tid < 8) {
            const int d_out = rt * 8 + tid;
            if (d_out < D) {
                const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]) +
                                   (s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid])) * 0.5f;
                const float rw = route_w ? route_w[m0 + mi] : 1.0f;
                out[static_cast<std::size_t>(m0 + mi) * D + d_out] = sum * rw;
            }
        }
        __syncthreads();
    }
}

__global__ void down_proj_b2_accum_multi_kernel(const float* __restrict__ hidden, int M, int D, int FF,
                                                const uint8_t* __restrict__ b2_w2,
                                                const float* __restrict__ route_w,
                                                const int* __restrict__ tok_ids,
                                                float* __restrict__ out_accum) {
    __shared__ uint32_t s_gv[1365];
    __shared__ float s_red[8][8];
    load_gv_lds(s_gv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = tid & 7;
    const int k_lane = tid >> 3;
    const int rt = blockIdx.x;
    const int d = rt * 8 + r;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = ((m0 + 8) <= M) ? 8 : (M - m0);
    if (m_cnt <= 0) return;

    const std::size_t ncb = static_cast<std::size_t>(FF) >> 5;
    const std::size_t nt = (static_cast<std::size_t>(D) >> 3) * ncb;
    const uint8_t* meta2 = b2_w2 + nt * 64;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (d < D) {
        for (std::size_t cb = static_cast<std::size_t>(k_lane); cb < ncb; cb += 32) {
            const std::size_t t = static_cast<std::size_t>(rt) * ncb + cb;
            const uint64_t c2 = *reinterpret_cast<const uint64_t*>(b2_w2 + t * 64 + r * 8);
            const uint8_t* m2 = meta2 + t * 19;
            float g2[4];
            unpack_gv4(s_gv[extract_b2_rank(m2, r)], g2);
            const float s2 = e8m0_decode_dev(m2[11 + r]);
            for (int mi = 0; mi < m_cnt; ++mi) {
                const float4* hb = reinterpret_cast<const float4*>(
                    hidden + static_cast<std::size_t>(m0 + mi) * FF) + cb * 8;
                acc[mi] = fmaf(b2_dot32_block(hb, c2, g2), s2, acc[mi]);
            }
        }
    }
    for (int mi = 0; mi < m_cnt; ++mi) {
        acc[mi] += __shfl_down(acc[mi], 16, 32);
        acc[mi] += __shfl_down(acc[mi], 8, 32);
        if (lane < 8) s_red[warp_id][lane] = acc[mi];
        __syncthreads();
        if (tid < 8) {
            const int d_out = rt * 8 + tid;
            if (d_out < D) {
                const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]) +
                                   (s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid])) * 0.5f;
                const float rw = route_w ? route_w[m0 + mi] : 1.0f;
                const int tok = tok_ids[m0 + mi];
                out_accum[static_cast<std::size_t>(tok) * D + d_out] += sum * rw;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 6. sparse_attn: 64-wide blocks, BF16 cast on p, attn_sink added last.
//    Coalesced dot products: all 64 threads cooperate across D for each KV row!
//    Grid: (H, M, B), Block: 64 threads (2 wave32s).
// ---------------------------------------------------------------------------
__global__ void sparse_attn_kernel(const float* __restrict__ q,
                                   const float* __restrict__ kv,
                                   const float* __restrict__ attn_sink,
                                   const int32_t* __restrict__ topk_idxs,
                                   int B, int M, int H, int D, int S, int topk,
                                   float softmax_scale, float* __restrict__ out) {
    // 256 threads = 8 wave32s: each wave computes full QK dot products for 8 KV rows
    // with float4 coalesced loads and ZERO barriers per row (only 3 barriers per 64-row tile!).
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || m >= M || h >= H) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* q_bmh = q + ((static_cast<std::size_t>(b) * M + m) * H + h) * D;
    const float* kv_b = kv + static_cast<std::size_t>(b) * S * D;
    const int32_t* idx_bm = topk_idxs + (static_cast<std::size_t>(b) * M + m) * topk;
    float* o_bmh = out + ((static_cast<std::size_t>(b) * M + m) * H + h) * D;

    extern __shared__ float smem[];
    float* s_scores = smem;                                    // [64]
    float* s_p = smem + 64;                                    // [64]
    int32_t* s_pos = reinterpret_cast<int32_t*>(smem + 128);   // [64]
    float* s_acc = smem + 192;                                 // [D]
    float* s_q = smem + 192 + D;                               // [D]

    const int D4 = D >> 2;
    const float4* q4 = reinterpret_cast<const float4*>(q_bmh);
    float4* s_q4 = reinterpret_cast<float4*>(s_q);
    float4* s_acc4 = reinterpret_cast<float4*>(s_acc);
    for (int d4 = tid; d4 < D4; d4 += 256) {
        s_acc4[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
        s_q4[d4] = q4[d4];
    }
    __syncthreads();

    float m_old = -INFINITY;
    float sum_exp = 0.0f;

    for (int blk = 0; blk < topk; blk += 64) {
        if (tid < 64) {
            const int j = blk + tid;
            int32_t pos = -1;
            if (j < topk) {
                const int32_t raw_pos = idx_bm[j];
                if (raw_pos >= 0 && raw_pos < S) pos = raw_pos;
            }
            s_pos[tid] = pos;
            s_scores[tid] = -INFINITY;
        }
        __syncthreads();

        // 8 warps compute 64 QK dot products in parallel with ZERO per-row barriers!
        for (int i = warp_id; i < 64; i += 8) {
            const int32_t p_idx = s_pos[i];
            if (p_idx >= 0) {
                const float4* kv4 = reinterpret_cast<const float4*>(kv_b + static_cast<std::size_t>(p_idx) * D);
                float partial = 0.0f;
                for (int d4 = lane; d4 < D4; d4 += 32) {
                    const float4 qv = s_q4[d4];
                    const float4 kvv = kv4[d4];
                    partial = fmaf(qv.x, kvv.x, partial);
                    partial = fmaf(qv.y, kvv.y, partial);
                    partial = fmaf(qv.z, kvv.z, partial);
                    partial = fmaf(qv.w, kvv.w, partial);
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    partial += __shfl_down(partial, offset, 32);
                }
                if (lane == 0) {
                    s_scores[i] = partial * softmax_scale;
                }
            }
        }
        __syncthreads();

        float m_blk = s_scores[0];
        for (int i = 1; i < 64; ++i) {
            if (s_scores[i] > m_blk) m_blk = s_scores[i];
        }
        const float m_new = (m_blk > m_old) ? m_blk : m_old;
        if (isfinite(m_new)) {
            const float rescale = isfinite(m_old) ? expf(m_old - m_new) : 0.0f;
            if (tid < 64) {
                s_p[tid] = (s_pos[tid] >= 0) ? bf16_round_dev(expf(s_scores[tid] - m_new)) : 0.0f;
            }
            __syncthreads();

            float blk_p_sum = 0.0f;
            for (int i = 0; i < 64; ++i) blk_p_sum += s_p[i];
            sum_exp = sum_exp * rescale + blk_p_sum;

            for (int d4 = tid; d4 < D4; d4 += 256) {
                float4 a = s_acc4[d4];
                a.x *= rescale; a.y *= rescale; a.z *= rescale; a.w *= rescale;
                for (int i = 0; i < 64; ++i) {
                    const int32_t p_idx = s_pos[i];
                    if (p_idx >= 0) {
                        const float pi = s_p[i];
                        const float4 kvv = reinterpret_cast<const float4*>(kv_b + static_cast<std::size_t>(p_idx) * D)[d4];
                        a.x = fmaf(pi, kvv.x, a.x);
                        a.y = fmaf(pi, kvv.y, a.y);
                        a.z = fmaf(pi, kvv.z, a.z);
                        a.w = fmaf(pi, kvv.w, a.w);
                    }
                }
                s_acc4[d4] = a;
            }
            m_old = m_new;
        }
        __syncthreads();
    }

    if (attn_sink) {
        if (isfinite(m_old)) {
            sum_exp += expf(attn_sink[h] - m_old);
        } else {
            sum_exp += 1.0f;
        }
    }
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    float4* o4 = reinterpret_cast<float4*>(o_bmh);
    for (int d4 = tid; d4 < D4; d4 += 256) {
        float4 a = s_acc4[d4];
        a.x *= inv_sum; a.y *= inv_sum; a.z *= inv_sum; a.w *= inv_sum;
        o4[d4] = a;
    }
}

// ---------------------------------------------------------------------------
// 7. hc_split_sinkhorn
// ---------------------------------------------------------------------------
__global__ void hc_split_sinkhorn_kernel(const float* __restrict__ mixes,
                                         const float* __restrict__ hc_scale,
                                         const float* __restrict__ hc_base,
                                         int N_tok, int hc_mult, int iters, float eps,
                                         float* __restrict__ pre_out,
                                         float* __restrict__ post_out,
                                         float* __restrict__ comb_out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N_tok) return;

    const int comb_sz = hc_mult * hc_mult;
    const int stride = 2 * hc_mult + comb_sz;
    const float s_pre = hc_scale ? hc_scale[0] : 1.0f;
    const float s_post = hc_scale ? hc_scale[1] : 1.0f;
    const float s_comb = hc_scale ? hc_scale[2] : 1.0f;

    const float* mt = mixes + static_cast<std::size_t>(t) * stride;
    float* pre_t = pre_out + static_cast<std::size_t>(t) * hc_mult;
    float* post_t = post_out + static_cast<std::size_t>(t) * hc_mult;
    float* comb_t = comb_out + static_cast<std::size_t>(t) * comb_sz;

    for (int i = 0; i < hc_mult; ++i) {
        const float b_pre = hc_base ? hc_base[i] : 0.0f;
        const float b_post = hc_base ? hc_base[hc_mult + i] : 0.0f;
        pre_t[i] = 1.0f / (1.0f + expf(-(mt[i] * s_pre + b_pre))) + eps;
        post_t[i] = 2.0f / (1.0f + expf(-(mt[hc_mult + i] * s_post + b_post)));
    }

    // Per-row softmax + eps (matches DeepSeek-V4.1 inference/kernel.py hc_split_sinkhorn_kernel)
    for (int r = 0; r < hc_mult; ++r) {
        float rmax = -INFINITY;
        for (int c = 0; c < hc_mult; ++c) {
            const int idx = r * hc_mult + c;
            const float b_c = hc_base ? hc_base[2 * hc_mult + idx] : 0.0f;
            const float v = mt[2 * hc_mult + idx] * s_comb + b_c;
            comb_t[idx] = v;
            if (v > rmax) rmax = v;
        }
        float rsum = 0.0f;
        for (int c = 0; c < hc_mult; ++c) {
            const int idx = r * hc_mult + c;
            const float ev = expf(comb_t[idx] - rmax);
            comb_t[idx] = ev;
            rsum += ev;
        }
        const float inv = 1.0f / rsum;
        for (int c = 0; c < hc_mult; ++c) {
            comb_t[r * hc_mult + c] = comb_t[r * hc_mult + c] * inv + eps;
        }
    }
    // First column normalize
    for (int c = 0; c < hc_mult; ++c) {
        float csum = 0.0f;
        for (int r = 0; r < hc_mult; ++r) csum += comb_t[r * hc_mult + c];
        const float inv = 1.0f / (csum + eps);
        for (int r = 0; r < hc_mult; ++r) comb_t[r * hc_mult + c] *= inv;
    }
    for (int it = 1; it < iters; ++it) {
        for (int r = 0; r < hc_mult; ++r) {
            float rsum = 0.0f;
            for (int c = 0; c < hc_mult; ++c) rsum += comb_t[r * hc_mult + c];
            const float inv = 1.0f / (rsum + eps);
            for (int c = 0; c < hc_mult; ++c) comb_t[r * hc_mult + c] *= inv;
        }
        for (int c = 0; c < hc_mult; ++c) {
            float csum = 0.0f;
            for (int r = 0; r < hc_mult; ++r) csum += comb_t[r * hc_mult + c];
            const float inv = 1.0f / (csum + eps);
            for (int r = 0; r < hc_mult; ++r) comb_t[r * hc_mult + c] *= inv;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. rmsnorm
// ---------------------------------------------------------------------------
__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               int M, int D, float eps,
                               float* __restrict__ out) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const float* xm = x + static_cast<std::size_t>(m) * D;
    float* om = out + static_cast<std::size_t>(m) * D;

    double ss = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        const double v = static_cast<double>(xm[d]);
        ss += v * v;
    }
    __shared__ double s_sum[256];
    s_sum[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(rsqrt(s_sum[0] / static_cast<double>(D) + static_cast<double>(eps)));
    for (int d = tid; d < D; d += blockDim.x) {
        const float wi = w ? w[d] : 1.0f;
        om[d] = xm[d] * inv_rms * wi;
    }
}

// ---------------------------------------------------------------------------
// 9. yarn_rope
// ---------------------------------------------------------------------------
__global__ void yarn_rope_kernel(float* __restrict__ x,
                                 const float* __restrict__ freqs_cos,
                                 const float* __restrict__ freqs_sin,
                                 int B, int S, int H, int rd, int stride_d, bool inverse) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || s >= S || h >= H) return;

    const int half = rd / 2;
    const float* cs = freqs_cos + static_cast<std::size_t>(s) * half;
    const float* sn = freqs_sin + static_cast<std::size_t>(s) * half;
    float* xh = x + ((static_cast<std::size_t>(b) * S + s) * H + h) * stride_d;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float x0 = xh[i];
        const float x1 = xh[i + half];
        const float c = cs[i];
        const float sv = inverse ? -sn[i] : sn[i];
        xh[i] = x0 * c - x1 * sv;
        xh[i + half] = x0 * sv + x1 * c;
    }
}

// ---------------------------------------------------------------------------
// 10. moe_gate_topk
// ---------------------------------------------------------------------------
__global__ void moe_gate_topk_kernel(const float* __restrict__ logits,
                                     const float* __restrict__ bias,
                                     int M, int E, int topk, float route_scale,
                                     float* __restrict__ weights_out,
                                     int32_t* __restrict__ idx_out) {
    const int m = blockIdx.x;
    if (m >= M) return;

    extern __shared__ float s_buf[];
    float* s_scores = s_buf;
    float* s_sel = s_buf + E;

    const float* lm = logits + static_cast<std::size_t>(m) * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float lv = lm[e];
        const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
        const float sc = sqrtf(fmaxf(sp, 0.0f));
        s_scores[e] = sc;
        s_sel[e] = sc + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            int best_e = 0;
            float best_v = -INFINITY;
            for (int e = 0; e < E; ++e) {
                const float v = s_sel[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            s_sel[best_e] = -INFINITY;
            idx_out[static_cast<std::size_t>(m) * topk + k] = best_e;
            weights_out[static_cast<std::size_t>(m) * topk + k] = s_scores[best_e];
            wsum += s_scores[best_e];
        }
        const float inv = (wsum > 0.0f) ? (route_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            weights_out[static_cast<std::size_t>(m) * topk + k] *= inv;
        }
    }
}

// ---------------------------------------------------------------------------
// 11. engram_fuse
// ---------------------------------------------------------------------------
__global__ void engram_fuse_kernel(float* __restrict__ h,
                                     const float* __restrict__ key,
                                     const float* __restrict__ value,
                                     const float* __restrict__ q_w,
                                     const float* __restrict__ k_w,
                                     int N_tok, int hc_mult, int D, float eps) {
    const int m = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= N_tok || m >= hc_mult) return;

    const int tid = threadIdx.x;
    const float* kt = key + static_cast<std::size_t>(t) * D;
    const float* vt = value + static_cast<std::size_t>(t) * D;
    float* hm = h + (static_cast<std::size_t>(t) * hc_mult + m) * D;

    double q_ss = 0.0, k_ss = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        const double qv = static_cast<double>(hm[d]);
        const double kv = static_cast<double>(kt[d]);
        q_ss += qv * qv;
        k_ss += kv * kv;
    }
    __shared__ double s_q[256], s_k[256];
    s_q[tid] = q_ss;
    s_k[tid] = k_ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_q[tid] += s_q[tid + s];
            s_k[tid] += s_k[tid + s];
        }
        __syncthreads();
    }
    const float q_inv_rms = static_cast<float>(rsqrt(s_q[0] / static_cast<double>(D) + static_cast<double>(eps)));
    const float k_inv_rms = static_cast<float>(rsqrt(s_k[0] / static_cast<double>(D) + static_cast<double>(eps)));

    double dot = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        const float qn = hm[d] * q_inv_rms * (q_w ? q_w[d] : 1.0f);
        const float kn = kt[d] * k_inv_rms * (k_w ? k_w[d] : 1.0f);
        dot += static_cast<double>(qn) * static_cast<double>(kn);
    }
    s_q[tid] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_q[tid] += s_q[tid + s];
        __syncthreads();
    }
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float alpha = 1.0f / (1.0f + expf(-static_cast<float>(s_q[0]) * inv_sqrt_d));
    for (int d = tid; d < D; d += blockDim.x) {
        hm[d] += alpha * vt[d];
    }
}

// ---------------------------------------------------------------------------
// Host launch wrappers
// ---------------------------------------------------------------------------
__global__ void swiglu_vec_kernel(const float* __restrict__ gate,
                                  const float* __restrict__ up,
                                  int N, float limit,
                                  float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = gate[i];
    float u = up[i];
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float sig = 1.0f / (1.0f + expf(-g));
    out[i] = (g * sig) * u;
}

__global__ void rope_interleaved_tail_kernel(float* __restrict__ x,
                                             const float* __restrict__ freqs_cos,
                                             const float* __restrict__ freqs_sin,
                                             int S, int H, int rd, int stride_d, bool inverse) {
    const int half = rd >> 1;
    const int tail_off = stride_d - rd;
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int i = threadIdx.x;
    if (s >= S || h >= H || i >= half) return;

    const float c = freqs_cos[static_cast<std::size_t>(s) * half + i];
    const float sv = inverse ? -freqs_sin[static_cast<std::size_t>(s) * half + i]
                             : freqs_sin[static_cast<std::size_t>(s) * half + i];
    float* xh = x + (static_cast<std::size_t>(s) * H + h) * stride_d + tail_off;
    const float x0 = xh[2 * i];
    const float x1 = xh[2 * i + 1];
    xh[2 * i] = x0 * c - x1 * sv;
    xh[2 * i + 1] = x0 * sv + x1 * c;
}

__global__ void act_quant_dequant_fp8_inplace_kernel(float* __restrict__ x, int M, int K) {
    const int kb_cnt = K >> 5;
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || b >= kb_cnt) return;

    const int tid = threadIdx.x;
    float* blk = x + static_cast<std::size_t>(m) * K + b * 32;
    const float val = blk[tid];
    float amax = fabsf(val);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down(amax, offset, 32);
        amax = (other > amax) ? other : amax;
    }
    amax = __shfl(amax, 0, 32);
    amax = (amax > 1e-4f) ? amax : 1e-4f;

    const uint8_t sb = pow2_ceil_ue8m0_dev(amax, 1.0f / 448.0f);
    const float s = e8m0_decode_dev(sb);
    const uint8_t q = e4m3_encode_dev(val / s);
    blk[tid] = e4m3_decode_dev(q) * s;
}

void launch_rope_interleaved_tail(float* x, const float* freqs_cos, const float* freqs_sin,
                                  int S, int H, int rd, int stride_d, bool inverse, hipStream_t stream) {
    const int half = rd / 2;
    hipLaunchKernelGGL(rope_interleaved_tail_kernel, dim3(H, S), dim3(half), 0, stream,
                       x, freqs_cos, freqs_sin, S, H, rd, stride_d, inverse);
    HIP_CHECK(hipGetLastError());
}

void launch_act_quant_dequant_fp8_inplace(float* x, int M, int K, hipStream_t stream) {
    hipLaunchKernelGGL(act_quant_dequant_fp8_inplace_kernel, dim3(K / 32, M), dim3(32), 0, stream, x, M, K);
    HIP_CHECK(hipGetLastError());
}

void launch_swiglu_vec(const float* gate, const float* up, int N, float limit, float* out, hipStream_t stream) {
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    hipLaunchKernelGGL(swiglu_vec_kernel, dim3(blocks), dim3(threads), 0, stream, gate, up, N, limit, out);
    HIP_CHECK(hipGetLastError());
}

void launch_act_quant_fp8(const float* x, int M, int K, uint8_t* q_out, float* s_out, hipStream_t stream) {
    dim3 grid(K / 32, M);
    hipLaunchKernelGGL(act_quant_fp8_kernel, grid, dim3(32), 0, stream, x, M, K, q_out, s_out);
    HIP_CHECK(hipGetLastError());
}

void launch_fp4_act_quant_inplace(float* x, int M, int K, int block_size, bool e4m3_scale, hipStream_t stream) {
    dim3 grid(K / block_size, M);
    hipLaunchKernelGGL(fp4_act_quant_inplace_kernel, grid, dim3(32), 0, stream, x, M, K, block_size, e4m3_scale);
    HIP_CHECK(hipGetLastError());
}

void launch_linear_fp8(const uint8_t* a_q, const float* a_s, const uint8_t* w_q, const float* w_s,
                       int M, int N, int K, float* out, hipStream_t stream) {
    if (M == 1) {
        hipLaunchKernelGGL(linear_fp8_m1_kernel, dim3((N + 3) / 4), dim3(128), 0, stream, a_q, a_s, w_q, w_s, N, K, out);
    } else {
        dim3 grid((N + 3) / 4, (M + 7) / 8);
        hipLaunchKernelGGL(linear_fp8_kernel, grid, dim3(128), 0, stream, a_q, a_s, w_q, w_s, M, N, K, out);
    }
    HIP_CHECK(hipGetLastError());
}

void launch_grouped_wo_a_fp8(const uint8_t* a_q, const float* a_s, const uint8_t* w_q, const float* w_s,
                             int M, int G, int out_g, int in_g, float* out, hipStream_t stream) {
    if (M == 1) {
        hipLaunchKernelGGL(grouped_wo_a_fp8_m1_kernel, dim3((G * out_g + 3) / 4), dim3(128), 0, stream,
                           a_q, a_s, w_q, w_s, G, out_g, in_g, out);
    } else {
        dim3 grid((G * out_g + 3) / 4, (M + 7) / 8);
        hipLaunchKernelGGL(grouped_wo_a_fp8_kernel, grid, dim3(128), 0, stream, a_q, a_s, w_q, w_s, M, G, out_g, in_g, out);
    }
    HIP_CHECK(hipGetLastError());
}

void launch_linear_f32(const float* x, const float* w, int M, int N, int K, float* out, hipStream_t stream) {
    if (N <= 512) {
        hipLaunchKernelGGL(linear_f32_smalln_kernel, dim3(N, M), dim3(256), 0, stream, x, w, M, N, K, out);
    } else {
        dim3 grid((N + 3) / 4, M);
        hipLaunchKernelGGL(linear_f32_kernel, grid, dim3(128), 0, stream, x, w, M, N, K, out);
    }
    HIP_CHECK(hipGetLastError());
}

void launch_linear_bf16(const float* x, const uint16_t* w_bf16, int M, int N, int K, float* out, hipStream_t stream) {
    dim3 grid((N + 3) / 4, M);
    hipLaunchKernelGGL(linear_bf16_kernel, grid, dim3(128), 0, stream, x, w_bf16, M, N, K, out);
    HIP_CHECK(hipGetLastError());
}

bool launch_linear_fp8_wmma(const uint8_t* a_q, const float* a_s, const uint8_t* w_q, const float* w_s,
                            int M, int N, int K, float* out, hipStream_t stream) {
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    hipLaunchKernelGGL(linear_fp8_wmma_kernel, grid, dim3(32), 0, stream, a_q, a_s, w_q, w_s, M, N, K, out);
    HIP_CHECK(hipGetLastError());
    return true;
}

void launch_gate_up_swiglu_fp8_m1(const uint8_t* a_q, const float* a_s,
                                  const uint8_t* w1_q, const float* w1_s,
                                  const uint8_t* w3_q, const float* w3_s,
                                  int N, int K, float limit, float* out, hipStream_t stream) {
    hipLaunchKernelGGL(gate_up_swiglu_fp8_m1_kernel, dim3((N + 3) / 4), dim3(128), 0, stream,
                       a_q, a_s, w1_q, w1_s, w3_q, w3_s, N, K, limit, out);
    HIP_CHECK(hipGetLastError());
}

void launch_expert_fp4_swiglu(const float* x, int M, int D, int FF,
                              const uint8_t* w1_c, const uint8_t* w1_s,
                              const uint8_t* w2_c, const uint8_t* w2_s,
                              const uint8_t* w3_c, const uint8_t* w3_s,
                              const float* route_w, float swiglu_limit,
                              float* hidden_scratch, float* out, hipStream_t stream) {
    hipLaunchKernelGGL(gate_up_swiglu_fp4_kernel, dim3((FF + 7) / 8, M), dim3(256), 0, stream,
                       x, M, D, FF, w1_c, w1_s, w3_c, w3_s, swiglu_limit, hidden_scratch);
    HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(down_proj_fp4_kernel, dim3((D + 7) / 8, M), dim3(256), 0, stream,
                       hidden_scratch, M, D, FF, w2_c, w2_s, route_w, out);
    HIP_CHECK(hipGetLastError());
}

void launch_expert_fp4_swiglu_accum(const float* x, int M, int D, int FF,
                                    const uint8_t* w1_c, const uint8_t* w1_s,
                                    const uint8_t* w2_c, const uint8_t* w2_s,
                                    const uint8_t* w3_c, const uint8_t* w3_s,
                                    const float* route_w, const int* tok_ids, float swiglu_limit,
                                    float* hidden_scratch, float* out_accum, hipStream_t stream) {
    hipLaunchKernelGGL(gate_up_swiglu_fp4_kernel, dim3((FF + 7) / 8, M), dim3(256), 0, stream,
                       x, M, D, FF, w1_c, w1_s, w3_c, w3_s, swiglu_limit, hidden_scratch);
    HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(down_proj_fp4_accum_kernel, dim3((D + 7) / 8, M), dim3(256), 0, stream,
                       hidden_scratch, M, D, FF, w2_c, w2_s, route_w, tok_ids, out_accum);
    HIP_CHECK(hipGetLastError());
}

void launch_restore_plv1_matrix(const uint8_t* b2sec, const uint8_t* plsec,
                                const uint8_t* plv1_lut,
                                uint32_t N, uint32_t K, uint32_t zero_sign,
                                uint64_t field_off, uint64_t table_off, uint64_t patch_off,
                                uint8_t* out_codes, uint8_t* out_scales, hipStream_t stream) {
    const uint32_t ngroups = N >> 3;
    const uint32_t threads = 64;
    const uint32_t blocks = (ngroups + threads - 1) / threads;
    hipLaunchKernelGGL(restore_plv1_matrix_kernel, dim3(blocks), dim3(threads), 0, stream,
                       b2sec, plsec, plv1_lut, N, K, zero_sign,
                       field_off, table_off, patch_off, out_codes, out_scales);
    HIP_CHECK(hipGetLastError());
}

void launch_expert_b2_swiglu_batched_m1(const float* x,
                                        const void* descs_dev, int n_tasks,
                                        int D, int FF, float swiglu_limit,
                                        float* hidden_all, float* out, hipStream_t stream) {
    const auto* descs = static_cast<const B2BatchedM1Desc*>(descs_dev);
    hipLaunchKernelGGL(gate_up_swiglu_b2_batched_m1_kernel, dim3((FF + 7) / 8, n_tasks), dim3(256), 0, stream,
                       x, descs, n_tasks, D, FF, swiglu_limit, hidden_all);
    HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(down_proj_b2_batched_reduce_m1_kernel, dim3((D + 7) / 8, 1), dim3(256), 0, stream,
                       hidden_all, descs, n_tasks, D, FF, out);
    HIP_CHECK(hipGetLastError());
}

void launch_expert_b2_swiglu(const float* x, int M, int D, int FF,
                             const uint8_t* b2_w1, const uint8_t* b2_w2, const uint8_t* b2_w3,
                             const float* route_w, float swiglu_limit,
                             float* hidden_scratch, float* out, hipStream_t stream) {
    if (M == 1) {
        hipLaunchKernelGGL(gate_up_swiglu_b2_kernel, dim3((FF + 7) / 8, 1), dim3(256), 0, stream,
                           x, M, D, FF, b2_w1, b2_w3, swiglu_limit, hidden_scratch);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(down_proj_b2_kernel, dim3((D + 7) / 8, 1), dim3(256), 0, stream,
                           hidden_scratch, M, D, FF, b2_w2, route_w, out);
        HIP_CHECK(hipGetLastError());
    } else {
        hipLaunchKernelGGL(gate_up_swiglu_b2_multi_kernel, dim3((FF + 7) / 8, (M + 7) / 8), dim3(256), 0, stream,
                           x, M, D, FF, b2_w1, b2_w3, swiglu_limit, hidden_scratch);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(down_proj_b2_multi_kernel, dim3((D + 7) / 8, (M + 7) / 8), dim3(256), 0, stream,
                           hidden_scratch, M, D, FF, b2_w2, route_w, out);
        HIP_CHECK(hipGetLastError());
    }
}

void launch_expert_b2_swiglu_accum(const float* x, int M, int D, int FF,
                                   const uint8_t* b2_w1, const uint8_t* b2_w2, const uint8_t* b2_w3,
                                   const float* route_w, const int* tok_ids, float swiglu_limit,
                                   float* hidden_scratch, float* out_accum, hipStream_t stream) {
    if (M == 1) {
        hipLaunchKernelGGL(gate_up_swiglu_b2_kernel, dim3((FF + 7) / 8, 1), dim3(256), 0, stream,
                           x, M, D, FF, b2_w1, b2_w3, swiglu_limit, hidden_scratch);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(down_proj_b2_accum_kernel, dim3((D + 7) / 8, 1), dim3(256), 0, stream,
                           hidden_scratch, M, D, FF, b2_w2, route_w, tok_ids, out_accum);
        HIP_CHECK(hipGetLastError());
    } else {
        hipLaunchKernelGGL(gate_up_swiglu_b2_multi_kernel, dim3((FF + 7) / 8, (M + 7) / 8), dim3(256), 0, stream,
                           x, M, D, FF, b2_w1, b2_w3, swiglu_limit, hidden_scratch);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(down_proj_b2_accum_multi_kernel, dim3((D + 7) / 8, (M + 7) / 8), dim3(256), 0, stream,
                           hidden_scratch, M, D, FF, b2_w2, route_w, tok_ids, out_accum);
        HIP_CHECK(hipGetLastError());
    }
}

void launch_sparse_attn(const float* q, const float* kv, const float* attn_sink,
                        const int32_t* topk_idxs, int B, int M, int H, int D, int S, int topk,
                        float softmax_scale, float* out, hipStream_t stream) {
    const std::size_t smem_bytes = (192 + 2 * static_cast<std::size_t>(D)) * sizeof(float);
    hipLaunchKernelGGL(sparse_attn_kernel, dim3(H, M, B), dim3(256), smem_bytes, stream,
                       q, kv, attn_sink, topk_idxs, B, M, H, D, S, topk, softmax_scale, out);
    HIP_CHECK(hipGetLastError());
}

void launch_hc_split_sinkhorn(const float* mixes, const float* hc_scale, const float* hc_base,
                              int N_tok, int hc_mult, int iters, float eps,
                              float* pre_out, float* post_out, float* comb_out, hipStream_t stream) {
    const int threads = 64;
    const int blocks = (N_tok + threads - 1) / threads;
    hipLaunchKernelGGL(hc_split_sinkhorn_kernel, dim3(blocks), dim3(threads), 0, stream,
                       mixes, hc_scale, hc_base, N_tok, hc_mult, iters, eps, pre_out, post_out, comb_out);
    HIP_CHECK(hipGetLastError());
}

void launch_rmsnorm(const float* x, const float* w, int M, int D, float eps, float* out, hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_kernel, dim3(M), dim3(256), 0, stream, x, w, M, D, eps, out);
    HIP_CHECK(hipGetLastError());
}

void launch_yarn_rope(float* x, const float* freqs_cos, const float* freqs_sin,
                      int B, int S, int H, int rd, int stride_d, bool inverse, hipStream_t stream) {
    const int half = rd / 2;
    const int threads = (half < 256) ? half : 256;
    hipLaunchKernelGGL(yarn_rope_kernel, dim3(H, S, B), dim3(threads), 0, stream,
                       x, freqs_cos, freqs_sin, B, S, H, rd, stride_d, inverse);
    HIP_CHECK(hipGetLastError());
}

void launch_moe_gate_topk(const float* logits, const float* bias, int M, int E, int topk,
                          float route_scale, float* weights_out, int32_t* idx_out, hipStream_t stream) {
    const std::size_t smem_bytes = static_cast<std::size_t>(E) * 2 * sizeof(float);
    hipLaunchKernelGGL(moe_gate_topk_kernel, dim3(M), dim3(256), smem_bytes, stream,
                       logits, bias, M, E, topk, route_scale, weights_out, idx_out);
    HIP_CHECK(hipGetLastError());
}

void launch_engram_fuse(float* h, const float* key, const float* value,
                        const float* q_w, const float* k_w,
                        int N_tok, int hc_mult, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(engram_fuse_kernel, dim3(hc_mult, N_tok), dim3(256), 0, stream,
                       h, key, value, q_w, k_w, N_tok, hc_mult, D, eps);
    HIP_CHECK(hipGetLastError());
}

}  // namespace promethevs::gpu::hip_kernels
