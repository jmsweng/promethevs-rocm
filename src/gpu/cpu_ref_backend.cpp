#include "gpu/cpu_ref_backend.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "cpu/avx2_b2_fp4.hpp"
#include "formats/b2_format.hpp"
#include "formats/e2m1_e4m3.hpp"

namespace promethevs::gpu {

namespace {

inline uint8_t e4m3_encode(float v) {
    if (std::isnan(v)) return 0x7Fu;
    const uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
    const float av = std::fabs(v);
    if (av >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (av < 0.015625f) {  // < 2^-6: subnormal range m * 2^-9
        const float scaled = av * 512.0f;
        const float fl = std::floor(scaled);
        const float frac = scaled - fl;
        int m = static_cast<int>(fl);
        if (frac > 0.5f || (frac == 0.5f && (m & 1) != 0)) {
            ++m;
        }
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    const uint32_t u = std::bit_cast<uint32_t>(av);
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

inline float bf16_round(float v) {
    if (std::isnan(v)) return v;
    uint32_t u = std::bit_cast<uint32_t>(v);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    return std::bit_cast<float>(u);
}

// Scalar Contract E1 block-32 dot product using the exact 4-lane double reduction
// order (s0+s2) + (s1+s3) so AVX2 and Scalar match bit-for-bit.
inline double dot_fp4_block32_scalar(const uint8_t* codes16, const float* x) {
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < 16; ++i) {
        const uint8_t b = codes16[i];
        const double w0 = static_cast<double>(hv41rq::E2M1[b & 0xFu]);
        const double w1 = static_cast<double>(hv41rq::E2M1[b >> 4]);
        const int idx0 = 2 * i;
        const int idx1 = 2 * i + 1;
        s[idx0 & 3] += w0 * static_cast<double>(x[idx0]);
        s[idx1 & 3] += w1 * static_cast<double>(x[idx1]);
    }
    return (s[0] + s[2]) + (s[1] + s[3]);
}

inline double dot_b2_row32_scalar(const uint8_t* c_row8, const int16_t gv[4], const float* x) {
    uint8_t levels[32];
    hv41b2::unpack_levels(c_row8, levels);
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < 32; ++i) {
        const double w = static_cast<double>(gv[levels[i]]);
        s[i & 3] += w * static_cast<double>(x[i]);
    }
    return (s[0] + s[2]) + (s[1] + s[3]);
}

inline void gemm_fp4_scalar(const float* x, const uint8_t* codes, const uint8_t* scales,
                            int M, int N, int K, float* out) {
    const std::size_t kh = static_cast<std::size_t>(K) / 2;
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<std::size_t>(m) * K;
#pragma omp parallel for schedule(static) if (N >= 64)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            const std::size_t row = static_cast<std::size_t>(n);
            for (std::size_t cb = 0; cb < kb; ++cb) {
                const double blk = dot_fp4_block32_scalar(codes + row * kh + cb * 16, xm + cb * 32);
                const double sc = static_cast<double>(hv41rq::E8M0_TABLE[scales[row * kb + cb]]);
                acc += blk * sc;
            }
            out[static_cast<std::size_t>(m) * N + row] = static_cast<float>(acc * 0.5);
        }
    }
}

inline void gemm_b2_scalar(const float* x, const uint8_t* b2_sec,
                           int M, int N, int K, float* out) {
    const std::size_t ncb = static_cast<std::size_t>(K) / 32;
    const std::size_t n_row_tiles = static_cast<std::size_t>(N) / 8;
    const std::size_t nt = n_row_tiles * ncb;
    const uint8_t* codes_base = b2_sec;
    const uint8_t* meta_base = b2_sec + nt * hv41b2::CODES_PER_TILE;

    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<std::size_t>(m) * K;
        float* om = out + static_cast<std::size_t>(m) * N;
#pragma omp parallel for schedule(static) if (n_row_tiles >= 8)
        for (long rt = 0; rt < static_cast<long>(n_row_tiles); ++rt) {
            double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (std::size_t cb = 0; cb < ncb; ++cb) {
                const std::size_t t = static_cast<std::size_t>(rt) * ncb + cb;
                const uint8_t* ctile = codes_base + t * hv41b2::CODES_PER_TILE;
                const uint8_t* mtile = meta_base + t * hv41b2::META_PER_TILE;
                uint32_t ranks[8];
                hv41b2::unpack_ranks(mtile, ranks);
                for (int r = 0; r < 8; ++r) {
                    const int16_t* gv = hv41b2::g_subsets.gv[ranks[r] & 0x7FFu];
                    const double blk = dot_b2_row32_scalar(ctile + r * 8, gv, xm + cb * 32);
                    const double sc = static_cast<double>(hv41rq::E8M0_TABLE[mtile[11 + r]]);
                    acc[r] += blk * sc;
                }
            }
            const int row0 = static_cast<int>(rt) * 8;
            for (int r = 0; r < 8; ++r) {
                om[row0 + r] = static_cast<float>(acc[r] * 0.5);
            }
        }
    }
}

inline float swiglu_val(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = std::min(gate, limit);
        up = std::clamp(up, -limit, limit);
    }
    const float sig = 1.0f / (1.0f + std::exp(-gate));
    return (gate * sig) * up;
}

}  // namespace

void CpuRefBackend::act_quant_fp8(const float* x, int M, int K,
                                  uint8_t* q_out, float* s_out) {
    const int kb = K / 32;
#pragma omp parallel for schedule(static) if (M * kb >= 32)
    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<std::size_t>(m) * K;
        uint8_t* qm = q_out + static_cast<std::size_t>(m) * K;
        float* sm = s_out + static_cast<std::size_t>(m) * kb;
        for (int b = 0; b < kb; ++b) {
            float amax = 1e-4f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(xm[b * 32 + i]));
            }
            const uint8_t sb = hv41rq::pow2_ceil_ue8m0(amax, 1.0f / 448.0f);
            const float s = hv41rq::E8M0_TABLE[sb];
            sm[b] = s;
            const float inv_s = 1.0f / s;
            for (int i = 0; i < 32; ++i) {
                qm[b * 32 + i] = e4m3_encode(xm[b * 32 + i] * inv_s);
            }
        }
    }
}

void CpuRefBackend::fp4_act_quant_inplace(float* x, int M, int K,
                                          int block_size, bool e4m3_scale) {
    const int nb = K / block_size;
    constexpr float kE8M0Floor = 6.0f * 1.1754943508222875e-38f;  // 6 * 2^-126
    constexpr float kE4M3Floor = 6.0f * 0.001953125f;             // 6 * 2^-9

#pragma omp parallel for schedule(static) if (M * nb >= 32)
    for (int m = 0; m < M; ++m) {
        float* xm = x + static_cast<std::size_t>(m) * K;
        for (int b = 0; b < nb; ++b) {
            float* blk = xm + b * block_size;
            float amax = 0.0f;
            for (int i = 0; i < block_size; ++i) {
                amax = std::max(amax, std::fabs(blk[i]));
            }
            float s_half = 1.0f;
            if (!e4m3_scale) {
                amax = std::max(amax, kE8M0Floor);
                const uint8_t sb = hv41rq::pow2_ceil_ue8m0(amax, 1.0f / 12.0f);
                s_half = hv41rq::E8M0_TABLE[sb];
            } else {
                amax = std::max(amax, kE4M3Floor);
                const uint8_t sb = e4m3_encode(amax / 6.0f);
                const float s_full = std::max(hv41rq::E4M3_TABLE[sb], 0.001953125f);
                s_half = 0.5f * s_full;
            }
            const float inv_s = 1.0f / s_half;
            for (int i = 0; i < block_size; ++i) {
                blk[i] = hv41rq::ties_to_even_e2m1_round(blk[i] * inv_s) * s_half;
            }
        }
    }
}

void CpuRefBackend::linear_fp8(const uint8_t* a_q, const float* a_s,
                               const uint8_t* w_q, const float* w_s,
                               int M, int N, int K, float* out,
                               StreamKind stream) {
    (void)stream;
    const int kb_cnt = K / 32;
    for (int m = 0; m < M; ++m) {
        const uint8_t* am = a_q + static_cast<std::size_t>(m) * K;
        const float* asm_ = a_s + static_cast<std::size_t>(m) * kb_cnt;
        float* om = out + static_cast<std::size_t>(m) * N;
#pragma omp parallel for schedule(static) if (N >= 64)
        for (int n = 0; n < N; ++n) {
            const uint8_t* wn = w_q + static_cast<std::size_t>(n) * K;
            const float* wsn = w_s + static_cast<std::size_t>(n / 32) * kb_cnt;
            double acc = 0.0;
            for (int kb = 0; kb < kb_cnt; ++kb) {
                double blk = 0.0;
                const int k0 = kb * 32;
                for (int i = 0; i < 32; ++i) {
                    blk += static_cast<double>(hv41rq::E4M3_TABLE[am[k0 + i]]) *
                           static_cast<double>(hv41rq::E4M3_TABLE[wn[k0 + i]]);
                }
                acc += blk * static_cast<double>(asm_[kb]) * static_cast<double>(wsn[kb]);
            }
            om[n] = static_cast<float>(acc);
        }
    }
}

void CpuRefBackend::linear_fp8_f32(const float* x,
                                   const uint8_t* w_q, const float* w_s,
                                   int M, int N, int K, float* out,
                                   StreamKind stream) {
    std::vector<uint8_t> a_q(static_cast<std::size_t>(M) * K);
    std::vector<float> a_s(static_cast<std::size_t>(M) * (K / 32));
    act_quant_fp8(x, M, K, a_q.data(), a_s.data());
    linear_fp8(a_q.data(), a_s.data(), w_q, w_s, M, N, K, out, stream);
}

void CpuRefBackend::grouped_wo_a_fp8_f32(const float* x,
                                         const uint8_t* w_q, const float* w_s,
                                         int M, int G, int out_g, int in_g, float* out,
                                         StreamKind stream) {
    const int total_in = G * in_g;
    const int total_out = G * out_g;
    std::vector<float> x_g(static_cast<std::size_t>(M) * in_g);
    std::vector<float> y_g(static_cast<std::size_t>(M) * out_g);
    const std::size_t wq_stride = static_cast<std::size_t>(out_g) * in_g;
    const std::size_t ws_stride = ((static_cast<std::size_t>(out_g) + 31) / 32) * (in_g / 32);
    for (int g = 0; g < G; ++g) {
        for (int m = 0; m < M; ++m) {
            std::copy_n(x + static_cast<std::size_t>(m) * total_in + static_cast<std::size_t>(g) * in_g,
                        in_g, x_g.data() + static_cast<std::size_t>(m) * in_g);
        }
        linear_fp8_f32(x_g.data(),
                       w_q + static_cast<std::size_t>(g) * wq_stride,
                       w_s + static_cast<std::size_t>(g) * ws_stride,
                       M, out_g, in_g, y_g.data(), stream);
        for (int m = 0; m < M; ++m) {
            std::copy_n(y_g.data() + static_cast<std::size_t>(m) * out_g,
                        out_g, out + static_cast<std::size_t>(m) * total_out + static_cast<std::size_t>(g) * out_g);
        }
    }
}

void CpuRefBackend::linear_f32(const float* x, const float* w,
                               int M, int N, int K, float* out,
                               StreamKind stream) {
    (void)stream;
#pragma omp parallel for schedule(static) if (static_cast<long long>(M) * N >= 1024)
    for (int n = 0; n < N; ++n) {
        const float* wn = w + static_cast<std::size_t>(n) * K;
        for (int m = 0; m < M; ++m) {
            const float* am = x + static_cast<std::size_t>(m) * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += am[k] * wn[k];
            }
            out[static_cast<std::size_t>(m) * N + n] = acc;
        }
    }
}

void CpuRefBackend::expert_b2_swiglu_batch(const B2ExpertTask* tasks, int n_tasks,
                                           int M_tot, int D, int FF, float swiglu_limit,
                                           float* out_accum, StreamKind stream) {
    (void)M_tot;
    std::vector<float> tmp;
    for (int t = 0; t < n_tasks; ++t) {
        const auto& tk = tasks[t];
        if (tk.M_e <= 0) continue;
        tmp.resize(static_cast<std::size_t>(tk.M_e) * D);
        expert_b2_swiglu(tk.x, tk.M_e, D, FF, tk.b2_w1, tk.b2_w2, tk.b2_w3,
                         tk.route_w, swiglu_limit, tmp.data(), stream);
        for (int i = 0; i < tk.M_e; ++i) {
            float* dst = out_accum + static_cast<std::size_t>(tk.tok_ids[i]) * D;
            const float* src = tmp.data() + static_cast<std::size_t>(i) * D;
            for (int d = 0; d < D; ++d) dst[d] += src[d];
        }
    }
}

void CpuRefBackend::shared_expert_fp8_swiglu(const float* x, int M, int D, int FF,
                                             const uint8_t* w1_q, const float* w1_s,
                                             const uint8_t* w2_q, const float* w2_s,
                                             const uint8_t* w3_q, const float* w3_s,
                                             float swiglu_limit, float* out,
                                             StreamKind stream) {
    std::vector<float> sg(static_cast<std::size_t>(M) * FF);
    std::vector<float> su(static_cast<std::size_t>(M) * FF);
    std::vector<float> sh(static_cast<std::size_t>(M) * FF);
    linear_fp8_f32(x, w1_q, w1_s, M, FF, D, sg.data(), stream);
    linear_fp8_f32(x, w3_q, w3_s, M, FF, D, su.data(), stream);
    for (std::size_t i = 0; i < sh.size(); ++i) sh[i] = swiglu_val(sg[i], su[i], swiglu_limit);
    linear_fp8_f32(sh.data(), w2_q, w2_s, M, D, FF, out, stream);
}

void CpuRefBackend::attn_out_proj_fp8(const float* attn_out, int M, int G, int out_g, int in_g, int D,
                                      const uint8_t* woa_q, const float* woa_s,
                                      const uint8_t* wob_q, const float* wob_s,
                                      float* out, StreamKind stream) {
    const int wo_out = G * out_g;
    std::vector<float> o_lora(static_cast<std::size_t>(M) * wo_out);
    grouped_wo_a_fp8_f32(attn_out, woa_q, woa_s, M, G, out_g, in_g, o_lora.data(), stream);
    linear_fp8_f32(o_lora.data(), wob_q, wob_s, M, D, wo_out, out, stream);
}

void CpuRefBackend::expert_fp4_swiglu(const float* x, int M, int D, int FF,
                                      const uint8_t* w1_c, const uint8_t* w1_s,
                                      const uint8_t* w2_c, const uint8_t* w2_s,
                                      const uint8_t* w3_c, const uint8_t* w3_s,
                                      const float* route_w, float swiglu_limit,
                                      float* out, StreamKind stream) {
    (void)stream;
    std::vector<float> gate(static_cast<std::size_t>(M) * FF);
    std::vector<float> up(static_cast<std::size_t>(M) * FF);
    std::vector<float> hidden(static_cast<std::size_t>(M) * FF);

    if (use_avx2_) {
        promethevs::cpu::gemm_fp4(x, w1_c, w1_s, M, FF, D, gate.data());
        promethevs::cpu::gemm_fp4(x, w3_c, w3_s, M, FF, D, up.data());
    } else {
        gemm_fp4_scalar(x, w1_c, w1_s, M, FF, D, gate.data());
        gemm_fp4_scalar(x, w3_c, w3_s, M, FF, D, up.data());
    }

    for (std::size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = swiglu_val(gate[i], up[i], swiglu_limit);
    }

    if (use_avx2_) {
        promethevs::cpu::gemm_fp4(hidden.data(), w2_c, w2_s, M, D, FF, out);
    } else {
        gemm_fp4_scalar(hidden.data(), w2_c, w2_s, M, D, FF, out);
    }

    if (route_w) {
        for (int m = 0; m < M; ++m) {
            const float rw = route_w[m];
            float* om = out + static_cast<std::size_t>(m) * D;
            for (int d = 0; d < D; ++d) {
                om[d] *= rw;
            }
        }
    }
}

void CpuRefBackend::expert_b2_swiglu(const float* x, int M, int D, int FF,
                                     const uint8_t* b2_w1, const uint8_t* b2_w2,
                                     const uint8_t* b2_w3, const float* route_w,
                                     float swiglu_limit, float* out,
                                     StreamKind stream) {
    (void)stream;
    std::vector<float> gate(static_cast<std::size_t>(M) * FF);
    std::vector<float> up(static_cast<std::size_t>(M) * FF);
    std::vector<float> hidden(static_cast<std::size_t>(M) * FF);

    if (use_avx2_) {
        promethevs::cpu::gemm_b2(x, b2_w1, M, FF, D, gate.data());
        promethevs::cpu::gemm_b2(x, b2_w3, M, FF, D, up.data());
    } else {
        gemm_b2_scalar(x, b2_w1, M, FF, D, gate.data());
        gemm_b2_scalar(x, b2_w3, M, FF, D, up.data());
    }

    for (std::size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = swiglu_val(gate[i], up[i], swiglu_limit);
    }

    if (use_avx2_) {
        promethevs::cpu::gemm_b2(hidden.data(), b2_w2, M, D, FF, out);
    } else {
        gemm_b2_scalar(hidden.data(), b2_w2, M, D, FF, out);
    }

    if (route_w) {
        for (int m = 0; m < M; ++m) {
            const float rw = route_w[m];
            float* om = out + static_cast<std::size_t>(m) * D;
            for (int d = 0; d < D; ++d) {
                om[d] *= rw;
            }
        }
    }
}

void CpuRefBackend::sparse_attn(const float* q, const float* kv,
                                const float* attn_sink, const int32_t* topk_idxs,
                                int B, int M, int H, int D, int S, int topk,
                                float softmax_scale, float* out,
                                StreamKind stream) {
    (void)stream;
    for (int b = 0; b < B; ++b) {
        const float* kv_b = kv + static_cast<std::size_t>(b) * S * D;
        for (int m = 0; m < M; ++m) {
            const int32_t* idx_bm = topk_idxs + (static_cast<std::size_t>(b) * M + m) * topk;
            for (int h = 0; h < H; ++h) {
                const float* q_bmh = q + ((static_cast<std::size_t>(b) * M + m) * H + h) * D;
                float* o_bmh = out + ((static_cast<std::size_t>(b) * M + m) * H + h) * D;

                float m_old = -std::numeric_limits<float>::infinity();
                float sum_exp = 0.0f;
                std::vector<float> acc(D, 0.0f);

                for (int blk = 0; blk < topk; blk += 64) {
                    const int blk_end = std::min(blk + 64, topk);
                    float scores[64];
                    float m_blk = -std::numeric_limits<float>::infinity();
                    for (int j = blk; j < blk_end; ++j) {
                        const int32_t pos = idx_bm[j];
                        if (pos >= 0 && pos < S) {
                            const float* kv_p = kv_b + static_cast<std::size_t>(pos) * D;
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) {
                                dot += q_bmh[d] * kv_p[d];
                            }
                            const float sc = dot * softmax_scale;
                            scores[j - blk] = sc;
                            m_blk = std::max(m_blk, sc);
                        } else {
                            scores[j - blk] = -std::numeric_limits<float>::infinity();
                        }
                    }

                    const float m_new = std::max(m_old, m_blk);
                    if (std::isfinite(m_new)) {
                        const float rescale = std::isfinite(m_old) ? std::exp(m_old - m_new) : 0.0f;
                        sum_exp *= rescale;
                        for (int d = 0; d < D; ++d) {
                            acc[d] *= rescale;
                        }
                        for (int j = blk; j < blk_end; ++j) {
                            const int32_t pos = idx_bm[j];
                            if (pos >= 0 && pos < S) {
                                const float p = bf16_round(std::exp(scores[j - blk] - m_new));
                                sum_exp += p;
                                const float* kv_p = kv_b + static_cast<std::size_t>(pos) * D;
                                for (int d = 0; d < D; ++d) {
                                    acc[d] += p * kv_p[d];
                                }
                            }
                        }
                        m_old = m_new;
                    }
                }

                if (attn_sink) {
                    if (std::isfinite(m_old)) {
                        sum_exp += std::exp(attn_sink[h] - m_old);
                    } else {
                        sum_exp += 1.0f;
                    }
                }

                const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                for (int d = 0; d < D; ++d) {
                    o_bmh[d] = acc[d] * inv_sum;
                }
            }
        }
    }
}

void CpuRefBackend::hc_split_sinkhorn(const float* mixes, const float* hc_scale,
                                      const float* hc_base, int N_tok, int hc_mult,
                                      int iters, float eps,
                                      float* pre_out, float* post_out, float* comb_out,
                                      StreamKind stream) {
    (void)stream;
    const int comb_sz = hc_mult * hc_mult;
    const int stride = 2 * hc_mult + comb_sz;
    const float s_pre = hc_scale ? hc_scale[0] : 1.0f;
    const float s_post = hc_scale ? hc_scale[1] : 1.0f;
    const float s_comb = hc_scale ? hc_scale[2] : 1.0f;

    for (int t = 0; t < N_tok; ++t) {
        const float* mt = mixes + static_cast<std::size_t>(t) * stride;
        float* pre_t = pre_out + static_cast<std::size_t>(t) * hc_mult;
        float* post_t = post_out + static_cast<std::size_t>(t) * hc_mult;
        float* comb_t = comb_out + static_cast<std::size_t>(t) * comb_sz;

        for (int i = 0; i < hc_mult; ++i) {
            const float b_pre = hc_base ? hc_base[i] : 0.0f;
            const float b_post = hc_base ? hc_base[hc_mult + i] : 0.0f;
            const float z_pre = mt[i] * s_pre + b_pre;
            const float z_post = mt[hc_mult + i] * s_post + b_post;
            pre_t[i] = 1.0f / (1.0f + std::exp(-z_pre)) + eps;
            post_t[i] = 2.0f / (1.0f + std::exp(-z_post));
        }

        // Per-row softmax + eps (matches DeepSeek-V4.1 inference/kernel.py hc_split_sinkhorn_kernel)
        for (int r = 0; r < hc_mult; ++r) {
            float rmax = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < hc_mult; ++c) {
                const int idx = r * hc_mult + c;
                const float b_c = hc_base ? hc_base[2 * hc_mult + idx] : 0.0f;
                const float v = mt[2 * hc_mult + idx] * s_comb + b_c;
                comb_t[idx] = v;
                rmax = std::max(rmax, v);
            }
            float rsum = 0.0f;
            for (int c = 0; c < hc_mult; ++c) {
                const int idx = r * hc_mult + c;
                const float ev = std::exp(comb_t[idx] - rmax);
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
            // Row normalize
            for (int r = 0; r < hc_mult; ++r) {
                float rsum = 0.0f;
                for (int c = 0; c < hc_mult; ++c) rsum += comb_t[r * hc_mult + c];
                const float inv = 1.0f / (rsum + eps);
                for (int c = 0; c < hc_mult; ++c) comb_t[r * hc_mult + c] *= inv;
            }
            // Column normalize
            for (int c = 0; c < hc_mult; ++c) {
                float csum = 0.0f;
                for (int r = 0; r < hc_mult; ++r) csum += comb_t[r * hc_mult + c];
                const float inv = 1.0f / (csum + eps);
                for (int r = 0; r < hc_mult; ++r) comb_t[r * hc_mult + c] *= inv;
            }
        }
    }
}

void CpuRefBackend::rmsnorm(const float* x, const float* w, int M, int D,
                            float eps, float* out, StreamKind stream) {
    (void)stream;
#pragma omp parallel for schedule(static) if (M >= 8)
    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<std::size_t>(m) * D;
        float* om = out + static_cast<std::size_t>(m) * D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            const double v = static_cast<double>(xm[d]);
            ss += v * v;
        }
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps)));
        for (int d = 0; d < D; ++d) {
            const float wi = w ? w[d] : 1.0f;
            om[d] = xm[d] * inv_rms * wi;
        }
    }
}

void CpuRefBackend::yarn_rope(float* x, const float* freqs_cos, const float* freqs_sin,
                              int B, int S, int H, int rd, int stride_d, bool inverse,
                              StreamKind stream) {
    (void)stream;
    const int half = rd / 2;
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            const float* cs = freqs_cos + static_cast<std::size_t>(s) * half;
            const float* sn = freqs_sin + static_cast<std::size_t>(s) * half;
            for (int h = 0; h < H; ++h) {
                float* xh = x + ((static_cast<std::size_t>(b) * S + s) * H + h) * stride_d;
                for (int i = 0; i < half; ++i) {
                    const float x0 = xh[i];
                    const float x1 = xh[i + half];
                    const float c = cs[i];
                    const float sv = inverse ? -sn[i] : sn[i];
                    xh[i] = x0 * c - x1 * sv;
                    xh[i + half] = x0 * sv + x1 * c;
                }
            }
        }
    }
}

void CpuRefBackend::moe_gate_topk(const float* logits, const float* bias,
                                  int M, int E, int topk, float route_scale,
                                  float* weights_out, int32_t* idx_out,
                                  StreamKind stream) {
    (void)stream;
    std::vector<float> scores(E);
    std::vector<int> order(E);
    for (int m = 0; m < M; ++m) {
        const float* lm = logits + static_cast<std::size_t>(m) * E;
        for (int e = 0; e < E; ++e) {
            const float lv = lm[e];
            const float sp = (lv > 20.0f) ? lv : std::log1pf(std::exp(lv));
            scores[e] = std::sqrt(std::max(sp, 0.0f));
            order[e] = e;
        }
        std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                          [&](int a, int b) {
                              const float sa = scores[a] + (bias ? bias[a] : 0.0f);
                              const float sb = scores[b] + (bias ? bias[b] : 0.0f);
                              if (sa != sb) return sa > sb;
                              return a < b;
                          });
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            wsum += scores[order[k]];
        }
        const float inv = (wsum > 0.0f) ? (route_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            idx_out[static_cast<std::size_t>(m) * topk + k] = order[k];
            weights_out[static_cast<std::size_t>(m) * topk + k] = scores[order[k]] * inv;
        }
    }
}

void CpuRefBackend::engram_fuse(float* h, const float* key, const float* value,
                                const float* q_w, const float* k_w,
                                int N_tok, int hc_mult, int D, float eps,
                                StreamKind stream) {
    (void)stream;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    for (int t = 0; t < N_tok; ++t) {
        const float* kt = key + static_cast<std::size_t>(t) * D;
        const float* vt = value + static_cast<std::size_t>(t) * D;

        double k_ss = 0.0;
        for (int d = 0; d < D; ++d) {
            const double kv_d = static_cast<double>(kt[d]);
            k_ss += kv_d * kv_d;
        }
        const float k_inv_rms = static_cast<float>(
            1.0 / std::sqrt(k_ss / static_cast<double>(D) + static_cast<double>(eps)));

        for (int m = 0; m < hc_mult; ++m) {
            float* hm = h + (static_cast<std::size_t>(t) * hc_mult + m) * D;
            double q_ss = 0.0;
            for (int d = 0; d < D; ++d) {
                const double qv_d = static_cast<double>(hm[d]);
                q_ss += qv_d * qv_d;
            }
            const float q_inv_rms = static_cast<float>(
                1.0 / std::sqrt(q_ss / static_cast<double>(D) + static_cast<double>(eps)));

            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
                const float qn = hm[d] * q_inv_rms * (q_w ? q_w[d] : 1.0f);
                const float kn = kt[d] * k_inv_rms * (k_w ? k_w[d] : 1.0f);
                dot += static_cast<double>(qn) * static_cast<double>(kn);
            }
            const float alpha = 1.0f / (1.0f + std::exp(-static_cast<float>(dot) * inv_sqrt_d));
            for (int d = 0; d < D; ++d) {
                hm[d] += alpha * vt[d];
            }
        }
    }
}

}  // namespace promethevs::gpu
