#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "cpu/avx2_b2_fp4.hpp"
#include "formats/b2_format.hpp"
#include "formats/e2m1_e4m3.hpp"
#include "formats/plane_format.hpp"
#include "gpu/cpu_ref_backend.hpp"

#ifdef PROMETHEVS_HAS_HIP
#include "gpu/hip_backend.hpp"
#endif

namespace {

int g_failures = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void check_bit_exact(const float* a, const float* b, std::size_t n, const char* msg) {
    for (std::size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::fprintf(stderr, "[FAIL] %s: bit mismatch at %zu: %g (0x%08x) vs %g (0x%08x)\n",
                         msg, i, a[i], ua, b[i], ub);
            ++g_failures;
            return;
        }
    }
}

[[maybe_unused]] void check_close(const float* a, const float* b, std::size_t n,
                 float atol, float rtol, const char* msg) {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    std::size_t worst_i = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        const float denom = std::max(std::fabs(a[i]), std::fabs(b[i]));
        const float rel = (denom > 1e-6f) ? (diff / denom) : diff;
        if (diff > max_abs) {
            max_abs = diff;
            worst_i = i;
        }
        if (rel > max_rel) max_rel = rel;
        if (std::isnan(diff) || (diff > atol && rel > rtol)) {
            std::fprintf(stderr, "[FAIL] %s: at %zu got %g vs ref %g (abs=%g rel=%g)\n",
                         msg, i, a[i], b[i], diff, rel);
            ++g_failures;
            return;
        }
    }
    (void)worst_i;
}

template <typename T>
[[maybe_unused]] void check_eq_vec(const std::vector<T>& a, const std::vector<T>& b, const char* msg) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "[FAIL] %s: size mismatch %zu vs %zu\n", msg, a.size(), b.size());
        ++g_failures;
        return;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "[FAIL] %s: mismatch at %zu\n", msg, i);
            ++g_failures;
            return;
        }
    }
}

std::vector<float> rand_floats(std::mt19937& rng, std::size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

void fill_random_fp4(std::mt19937& rng, int N, int K,
                     std::vector<uint8_t>& codes, std::vector<uint8_t>& scales) {
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> sc_dist(122, 130);
    codes.resize(static_cast<std::size_t>(N) * (K / 2));
    scales.resize(static_cast<std::size_t>(N) * (K / 32));
    for (auto& c : codes) {
        c = static_cast<uint8_t>(nib_dist(rng) | (nib_dist(rng) << 4));
    }
    for (auto& s : scales) {
        s = static_cast<uint8_t>(sc_dist(rng));
    }
}

void test_cpu_avx2_and_b2_equivalence() {
    std::printf("--- Testing CPU AVX2 dot8 & b2v1 vs Contract E1 Scalar ---\n");
    std::mt19937 rng(42);
    promethevs::gpu::CpuRefBackend ref_scalar(false);
    promethevs::gpu::CpuRefBackend ref_avx2(true);

    const int D = 128;
    const int FF = 256;

    std::vector<uint8_t> w1_c, w1_s, w2_c, w2_s, w3_c, w3_s;
    fill_random_fp4(rng, FF, D, w1_c, w1_s);
    fill_random_fp4(rng, D, FF, w2_c, w2_s);
    fill_random_fp4(rng, FF, D, w3_c, w3_s);

    // Encode to b2v1 and decode back to canonical FP4 to verify exact equivalence.
    std::vector<uint8_t> b2_w1(hv41b2::section_bytes(FF, D));
    std::vector<uint8_t> b2_w2(hv41b2::section_bytes(D, FF));
    std::vector<uint8_t> b2_w3(hv41b2::section_bytes(FF, D));
    check_true(hv41b2::encode_matrix(w1_c.data(), w1_s.data(), FF, D, 0, 0, 1, b2_w1.data()) == 0, "encode w1");
    check_true(hv41b2::encode_matrix(w2_c.data(), w2_s.data(), D, FF, 0, 0, 2, b2_w2.data()) == 0, "encode w2");
    check_true(hv41b2::encode_matrix(w3_c.data(), w3_s.data(), FF, D, 0, 0, 3, b2_w3.data()) == 0, "encode w3");

    std::vector<uint8_t> dec1_c(w1_c.size()), dec1_s(w1_s.size());
    std::vector<uint8_t> dec2_c(w2_c.size()), dec2_s(w2_s.size());
    std::vector<uint8_t> dec3_c(w3_c.size()), dec3_s(w3_s.size());
    check_true(hv41b2::decode_matrix(b2_w1.data(), b2_w1.size(), FF, D, dec1_c.data(), dec1_s.data()) == 0, "decode w1");
    check_true(hv41b2::decode_matrix(b2_w2.data(), b2_w2.size(), D, FF, dec2_c.data(), dec2_s.data()) == 0, "decode w2");
    check_true(hv41b2::decode_matrix(b2_w3.data(), b2_w3.size(), FF, D, dec3_c.data(), dec3_s.data()) == 0, "decode w3");

    for (int M : {1, 3, 5, 16}) {
        auto x = rand_floats(rng, static_cast<std::size_t>(M) * D);
        auto rw = rand_floats(rng, M, 0.2f, 1.0f);

        std::vector<float> out_fp4_sc(static_cast<std::size_t>(M) * D);
        std::vector<float> out_fp4_avx(static_cast<std::size_t>(M) * D);
        std::vector<float> out_b2_sc(static_cast<std::size_t>(M) * D);
        std::vector<float> out_b2_avx(static_cast<std::size_t>(M) * D);

        ref_scalar.expert_fp4_swiglu(x.data(), M, D, FF,
                                     dec1_c.data(), dec1_s.data(),
                                     dec2_c.data(), dec2_s.data(),
                                     dec3_c.data(), dec3_s.data(),
                                     rw.data(), 7.0f, out_fp4_sc.data());
        ref_avx2.expert_fp4_swiglu(x.data(), M, D, FF,
                                   dec1_c.data(), dec1_s.data(),
                                   dec2_c.data(), dec2_s.data(),
                                   dec3_c.data(), dec3_s.data(),
                                   rw.data(), 7.0f, out_fp4_avx.data());
        ref_scalar.expert_b2_swiglu(x.data(), M, D, FF,
                                    b2_w1.data(), b2_w2.data(), b2_w3.data(),
                                    rw.data(), 7.0f, out_b2_sc.data());
        ref_avx2.expert_b2_swiglu(x.data(), M, D, FF,
                                  b2_w1.data(), b2_w2.data(), b2_w3.data(),
                                  rw.data(), 7.0f, out_b2_avx.data());

        check_bit_exact(out_fp4_avx.data(), out_fp4_sc.data(), out_fp4_sc.size(), "avx2_fp4 vs scalar_fp4");
        check_bit_exact(out_b2_avx.data(), out_b2_sc.data(), out_b2_sc.size(), "avx2_b2 vs scalar_b2");
        check_bit_exact(out_b2_avx.data(), out_fp4_avx.data(), out_fp4_avx.size(), "b2 vs fp4 equivalence");
    }

    // Batch invariance: M=5 == 5x M=1 for avx2_b2_fp4
    auto x5 = rand_floats(rng, 5 * D);
    std::vector<float> g5(5 * FF), g5_b2(5 * FF);
    promethevs::cpu::gemm_fp4(x5.data(), dec1_c.data(), dec1_s.data(), 5, FF, D, g5.data());
    promethevs::cpu::gemm_b2(x5.data(), b2_w1.data(), 5, FF, D, g5_b2.data());
    for (int i = 0; i < 5; ++i) {
        std::vector<float> g1(FF), g1_b2(FF);
        promethevs::cpu::gemm_fp4(x5.data() + i * D, dec1_c.data(), dec1_s.data(), 1, FF, D, g1.data());
        promethevs::cpu::gemm_b2(x5.data() + i * D, b2_w1.data(), 1, FF, D, g1_b2.data());
        check_bit_exact(g5.data() + i * FF, g1.data(), FF, "cpu fp4 batch invariance");
        check_bit_exact(g5_b2.data() + i * FF, g1_b2.data(), FF, "cpu b2 batch invariance");
    }
    std::printf("[PASS] CPU AVX2 dot8, b2v1 equivalence, and batch invariance\n");
}

#ifdef PROMETHEVS_HAS_HIP
void test_hip_parity() {
    std::printf("--- Testing HipBackend vs CpuRefBackend on Live ROCm GPU ---\n");
    promethevs::gpu::HipBackend hip(0);
    promethevs::gpu::CpuRefBackend cpu(false);

    std::printf("HIP Device: %s | Arch: %s | Free VRAM: %.1f MiB / %.1f MiB\n",
                hip.device_name().c_str(), hip.gcn_arch_name().c_str(),
                static_cast<double>(hip.free_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(hip.total_vram_bytes()) / (1024.0 * 1024.0));

    std::mt19937 rng(123);

    for (int M : {1, 3, 5, 16}) {
        const int K = 128;
        const int N = 128;

        // 1. act_quant_fp8
        {
            auto x = rand_floats(rng, static_cast<std::size_t>(M) * K, -10.0f, 10.0f);
            std::vector<uint8_t> q_cpu(M * K), q_hip(M * K);
            std::vector<float> s_cpu(M * (K / 32)), s_hip(M * (K / 32));
            cpu.act_quant_fp8(x.data(), M, K, q_cpu.data(), s_cpu.data());
            hip.act_quant_fp8(x.data(), M, K, q_hip.data(), s_hip.data());
            check_eq_vec(q_hip, q_cpu, "act_quant_fp8 q");
            check_bit_exact(s_hip.data(), s_cpu.data(), s_cpu.size(), "act_quant_fp8 s");
        }

        // 2. fp4_act_quant_inplace (both E8M0/32 and E4M3/16)
        {
            auto x_orig = rand_floats(rng, static_cast<std::size_t>(M) * K, -5.0f, 5.0f);
            auto x_cpu = x_orig, x_hip = x_orig;
            cpu.fp4_act_quant_inplace(x_cpu.data(), M, K, 32, false);
            hip.fp4_act_quant_inplace(x_hip.data(), M, K, 32, false);
            check_close(x_hip.data(), x_cpu.data(), x_cpu.size(), 1e-6f, 1e-6f, "fp4_act_quant_inplace e8m0");

            x_cpu = x_orig; x_hip = x_orig;
            cpu.fp4_act_quant_inplace(x_cpu.data(), M, K, 16, true);
            hip.fp4_act_quant_inplace(x_hip.data(), M, K, 16, true);
            check_close(x_hip.data(), x_cpu.data(), x_cpu.size(), 1e-6f, 1e-6f, "fp4_act_quant_inplace e4m3");
        }

        // 3. linear_fp8 + WMMA prefill (M >= 16)
        {
            auto a_f = rand_floats(rng, static_cast<std::size_t>(M) * K);
            auto w_f = rand_floats(rng, static_cast<std::size_t>(N) * K);
            std::vector<uint8_t> a_q(M * K), w_q(N * K);
            std::vector<float> a_s(M * (K / 32)), w_s(N * (K / 32));
            cpu.act_quant_fp8(a_f.data(), M, K, a_q.data(), a_s.data());
            cpu.act_quant_fp8(w_f.data(), N, K, w_q.data(), w_s.data());
            // Collapse w_s to [N/32, K/32]
            std::vector<float> w_s32((N / 32) * (K / 32));
            for (int nb = 0; nb < N / 32; ++nb)
                for (int kb = 0; kb < K / 32; ++kb)
                    w_s32[nb * (K / 32) + kb] = w_s[(nb * 32) * (K / 32) + kb];

            std::vector<float> o_cpu(M * N), o_hip(M * N);
            cpu.linear_fp8(a_q.data(), a_s.data(), w_q.data(), w_s32.data(), M, N, K, o_cpu.data());
            hip.linear_fp8(a_q.data(), a_s.data(), w_q.data(), w_s32.data(), M, N, K, o_hip.data());
            check_close(o_hip.data(), o_cpu.data(), o_cpu.size(), 1e-5f, 1e-5f, "linear_fp8");

            if (M == 5) {
                for (int i = 0; i < 5; ++i) {
                    std::vector<float> o_1(N);
                    hip.linear_fp8(a_q.data() + i * K, a_s.data() + i * (K / 32),
                                   w_q.data(), w_s32.data(), 1, N, K, o_1.data());
                    check_bit_exact(o_hip.data() + i * N, o_1.data(), N, "hip linear_fp8 batch invariance");
                }
            }
            if (M >= 16) {
                std::vector<float> o_wmma(M * N);
                const bool used_wmma = hip.linear_fp8_wmma(
                    a_q.data(), a_s.data(), w_q.data(), w_s32.data(), M, N, K, o_wmma.data());
                check_true(used_wmma, "gfx1201 linear_fp8_wmma active");
                check_close(o_wmma.data(), o_cpu.data(), o_cpu.size(), 1e-3f, 1e-3f, "linear_fp8_wmma");
            }
        }

        // 4. expert_fp4_swiglu & expert_b2_swiglu
        {
            const int D = 128, FF = 256;
            std::vector<uint8_t> w1_c, w1_s, w2_c, w2_s, w3_c, w3_s;
            fill_random_fp4(rng, FF, D, w1_c, w1_s);
            fill_random_fp4(rng, D, FF, w2_c, w2_s);
            fill_random_fp4(rng, FF, D, w3_c, w3_s);

            std::vector<uint8_t> b2_w1(hv41b2::section_bytes(FF, D));
            std::vector<uint8_t> b2_w2(hv41b2::section_bytes(D, FF));
            std::vector<uint8_t> b2_w3(hv41b2::section_bytes(FF, D));
            hv41b2::encode_matrix(w1_c.data(), w1_s.data(), FF, D, 0, 0, 1, b2_w1.data());
            hv41b2::encode_matrix(w2_c.data(), w2_s.data(), D, FF, 0, 0, 2, b2_w2.data());
            hv41b2::encode_matrix(w3_c.data(), w3_s.data(), FF, D, 0, 0, 3, b2_w3.data());

            std::vector<uint8_t> d1c(w1_c.size()), d1s(w1_s.size());
            std::vector<uint8_t> d2c(w2_c.size()), d2s(w2_s.size());
            std::vector<uint8_t> d3c(w3_c.size()), d3s(w3_s.size());
            hv41b2::decode_matrix(b2_w1.data(), b2_w1.size(), FF, D, d1c.data(), d1s.data());
            hv41b2::decode_matrix(b2_w2.data(), b2_w2.size(), D, FF, d2c.data(), d2s.data());
            hv41b2::decode_matrix(b2_w3.data(), b2_w3.size(), FF, D, d3c.data(), d3s.data());

            auto x = rand_floats(rng, static_cast<std::size_t>(M) * D);
            auto rw = rand_floats(rng, M, 0.2f, 1.0f);
            std::vector<float> o_cpu(M * D), o_hip_fp4(M * D), o_hip_b2(M * D);
            cpu.expert_fp4_swiglu(x.data(), M, D, FF, d1c.data(), d1s.data(),
                                  d2c.data(), d2s.data(), d3c.data(), d3s.data(),
                                  rw.data(), 7.0f, o_cpu.data());
            hip.expert_fp4_swiglu(x.data(), M, D, FF, d1c.data(), d1s.data(),
                                  d2c.data(), d2s.data(), d3c.data(), d3s.data(),
                                  rw.data(), 7.0f, o_hip_fp4.data());
            hip.expert_b2_swiglu(x.data(), M, D, FF, b2_w1.data(), b2_w2.data(), b2_w3.data(),
                                 rw.data(), 7.0f, o_hip_b2.data());
            check_close(o_hip_fp4.data(), o_cpu.data(), o_cpu.size(), 2e-3f, 1e-3f, "hip expert_fp4_swiglu");
            check_close(o_hip_b2.data(), o_cpu.data(), o_cpu.size(), 2e-3f, 1e-3f, "hip expert_b2_swiglu");
            check_bit_exact(o_hip_b2.data(), o_hip_fp4.data(), o_hip_fp4.size(), "hip b2 vs fp4 equivalence");
        }
    }

    // 5. sparse_attn (B=2, M=3, H=4, D=64, S=128, topk=96)
    {
        const int B = 2, M = 3, H = 4, D = 64, S = 128, topk = 96;
        auto q = rand_floats(rng, B * M * H * D);
        auto kv = rand_floats(rng, B * S * D);
        auto sink = rand_floats(rng, H, -1.0f, 1.0f);
        std::vector<int32_t> idxs(B * M * topk);
        std::uniform_int_distribution<int32_t> idx_dist(0, S - 1);
        for (auto& v : idxs) v = idx_dist(rng);

        std::vector<float> o_cpu(B * M * H * D), o_hip(B * M * H * D);
        cpu.sparse_attn(q.data(), kv.data(), sink.data(), idxs.data(), B, M, H, D, S, topk, 0.125f, o_cpu.data());
        hip.sparse_attn(q.data(), kv.data(), sink.data(), idxs.data(), B, M, H, D, S, topk, 0.125f, o_hip.data());
        check_close(o_hip.data(), o_cpu.data(), o_cpu.size(), 1e-5f, 1e-5f, "sparse_attn");
    }

    // 6. hc_split_sinkhorn
    {
        const int N_tok = 16, hc_mult = 4, iters = 20;
        const int stride = 2 * hc_mult + hc_mult * hc_mult;
        auto mixes = rand_floats(rng, N_tok * stride);
        auto scale = rand_floats(rng, 3, 0.5f, 1.5f);
        auto base = rand_floats(rng, stride, -0.5f, 0.5f);
        std::vector<float> pre_c(N_tok * hc_mult), post_c(N_tok * hc_mult), comb_c(N_tok * hc_mult * hc_mult);
        std::vector<float> pre_h(N_tok * hc_mult), post_h(N_tok * hc_mult), comb_h(N_tok * hc_mult * hc_mult);
        cpu.hc_split_sinkhorn(mixes.data(), scale.data(), base.data(), N_tok, hc_mult, iters, 1e-6f,
                              pre_c.data(), post_c.data(), comb_c.data());
        hip.hc_split_sinkhorn(mixes.data(), scale.data(), base.data(), N_tok, hc_mult, iters, 1e-6f,
                              pre_h.data(), post_h.data(), comb_h.data());
        check_close(pre_h.data(), pre_c.data(), pre_c.size(), 1e-6f, 1e-6f, "hc_split_sinkhorn pre");
        check_close(post_h.data(), post_c.data(), post_c.size(), 1e-6f, 1e-6f, "hc_split_sinkhorn post");
        check_close(comb_h.data(), comb_c.data(), comb_c.size(), 1e-5f, 1e-5f, "hc_split_sinkhorn comb");
    }

    // 7. rmsnorm
    {
        const int M = 5, D = 256;
        auto x = rand_floats(rng, M * D);
        auto w = rand_floats(rng, D, 0.5f, 1.5f);
        std::vector<float> o_cpu(M * D), o_hip(M * D);
        cpu.rmsnorm(x.data(), w.data(), M, D, 1e-6f, o_cpu.data());
        hip.rmsnorm(x.data(), w.data(), M, D, 1e-6f, o_hip.data());
        check_close(o_hip.data(), o_cpu.data(), o_cpu.size(), 1e-6f, 1e-6f, "rmsnorm");
    }

    // 8. yarn_rope (forward + inverse)
    {
        const int B = 2, S = 5, H = 4, rd = 64, stride_d = 96;
        auto x_orig = rand_floats(rng, B * S * H * stride_d);
        auto cos_v = rand_floats(rng, S * (rd / 2), -1.0f, 1.0f);
        auto sin_v = rand_floats(rng, S * (rd / 2), -1.0f, 1.0f);
        auto x_cpu = x_orig, x_hip = x_orig;
        cpu.yarn_rope(x_cpu.data(), cos_v.data(), sin_v.data(), B, S, H, rd, stride_d, false);
        hip.yarn_rope(x_hip.data(), cos_v.data(), sin_v.data(), B, S, H, rd, stride_d, false);
        check_close(x_hip.data(), x_cpu.data(), x_cpu.size(), 1e-6f, 1e-6f, "yarn_rope fwd");
        cpu.yarn_rope(x_cpu.data(), cos_v.data(), sin_v.data(), B, S, H, rd, stride_d, true);
        hip.yarn_rope(x_hip.data(), cos_v.data(), sin_v.data(), B, S, H, rd, stride_d, true);
        check_close(x_hip.data(), x_cpu.data(), x_cpu.size(), 1e-6f, 1e-6f, "yarn_rope inv");
    }

    // 9. moe_gate_topk
    {
        const int M = 5, E = 64, topk = 8;
        auto logits = rand_floats(rng, M * E, -4.0f, 4.0f);
        auto bias = rand_floats(rng, E, -0.5f, 0.5f);
        std::vector<float> w_cpu(M * topk), w_hip(M * topk);
        std::vector<int32_t> i_cpu(M * topk), i_hip(M * topk);
        cpu.moe_gate_topk(logits.data(), bias.data(), M, E, topk, 2.5f, w_cpu.data(), i_cpu.data());
        hip.moe_gate_topk(logits.data(), bias.data(), M, E, topk, 2.5f, w_hip.data(), i_hip.data());
        check_eq_vec(i_hip, i_cpu, "moe_gate_topk idx");
        check_close(w_hip.data(), w_cpu.data(), w_cpu.size(), 1e-6f, 1e-6f, "moe_gate_topk weights");
    }

    // 10. engram_fuse
    {
        const int N_tok = 5, hc_mult = 4, D = 128;
        auto h_orig = rand_floats(rng, N_tok * hc_mult * D);
        auto key = rand_floats(rng, N_tok * D);
        auto val = rand_floats(rng, N_tok * D);
        auto qw = rand_floats(rng, D, 0.5f, 1.5f);
        auto kw = rand_floats(rng, D, 0.5f, 1.5f);
        auto h_cpu = h_orig, h_hip = h_orig;
        cpu.engram_fuse(h_cpu.data(), key.data(), val.data(), qw.data(), kw.data(), N_tok, hc_mult, D, 1e-6f);
        hip.engram_fuse(h_hip.data(), key.data(), val.data(), qw.data(), kw.data(), N_tok, hc_mult, D, 1e-6f);
        check_close(h_hip.data(), h_cpu.data(), h_cpu.size(), 1e-5f, 1e-5f, "engram_fuse");
    }

    // 11. GPU plv1 bit-exact restore (including -0 nibble 8)
    {
        const uint32_t N = 128, K = 256;
        std::vector<uint8_t> src_c, src_s;
        fill_random_fp4(rng, N, K, src_c, src_s);
        // Inject explicit -0 (nibble 8) and +0 (nibble 0) entries to test zero_sign=1!
        for (std::size_t i = 0; i < src_c.size(); i += 7) {
            src_c[i] = static_cast<uint8_t>((i & 1) ? 0x80u : 0x08u);
        }
        std::vector<uint8_t> b2_sec(hv41b2::section_bytes(N, K));
        hv41b2::encode_matrix(src_c.data(), src_s.data(), N, K, 0, 0, 0, b2_sec.data());
        std::vector<uint8_t> pl_sec;
        const int enc_rc = hv41pl::encode_section(
            src_c.data(), src_s.data(), b2_sec.data(), N, K, true, 0, 0, 0, pl_sec);
        check_true(enc_rc == 0, "plv1 encode_section");

        hv41pl::Tables tab(hv41pl::default_codebook());
        hip.set_plv1_lut(&tab.lut[0][0], hv41b2::NSUB * 16);

        std::vector<uint8_t> gpu_c(src_c.size(), 0), gpu_s(src_s.size(), 0);
        const bool ok = hip.restore_plv1_matrix_gpu(
            b2_sec.data(), b2_sec.size(), pl_sec.data(), pl_sec.size(),
            N, K, gpu_c.data(), gpu_s.data());
        check_true(ok, "restore_plv1_matrix_gpu");
        check_eq_vec(gpu_c, src_c, "gpu plv1 restore codes bit-exact");
        check_eq_vec(gpu_s, src_s, "gpu plv1 restore scales bit-exact");
    }

    std::printf("[PASS] All HipBackend parity tests passed! Free VRAM: %.1f MiB\n",
                static_cast<double>(hip.free_vram_bytes()) / (1024.0 * 1024.0));
}
#endif

}  // namespace

int main() {
    test_cpu_avx2_and_b2_equivalence();
#ifdef PROMETHEVS_HAS_HIP
    test_hip_parity();
#endif
    if (g_failures > 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL PARITY TESTS PASSED!\n");
    return 0;
}
