#include "model/deepseek_v41.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "formats/e2m1_e4m3.hpp"
#include "formats/safetensors.hpp"

namespace promethevs::model {

namespace {

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    return std::bit_cast<float>(u);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(u);
}

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float rand_uniform(uint64_t& state, float lo, float hi) {
    const uint64_t r = splitmix64(state) >> 11;
    const float u = static_cast<float>(r) * (1.0f / 9007199254740992.0f);
    return lo + (hi - lo) * u;
}

inline float swiglu_scalar(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = std::min(gate, limit);
        up = std::clamp(up, -limit, limit);
    }
    const float sig = 1.0f / (1.0f + std::exp(-gate));
    return (gate * sig) * up;
}

inline void matmul_f32_nt(const float* a, const float* w, int M, int N, int K, float* out) {
    for (int m = 0; m < M; ++m) {
        const float* am = a + static_cast<std::size_t>(m) * K;
        float* om = out + static_cast<std::size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wn = w + static_cast<std::size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(am[k]) * static_cast<double>(wn[k]);
            }
            om[n] = static_cast<float>(acc);
        }
    }
}

bool read_tensor_f32(const promethevs::fmt::SafetensorsIndex& idx,
                     const std::string& name,
                     std::vector<float>& out,
                     bool required = true) {
    auto tv = idx.get_tensor(name);
    if (!tv.valid()) {
        return !required;
    }
    std::size_t count = 1;
    for (int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
    out.resize(count);
    using DType = promethevs::fmt::DType;
    if (tv.dtype == DType::F32) {
        std::memcpy(out.data(), tv.ptr, count * sizeof(float));
    } else if (tv.dtype == DType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.ptr);
        for (std::size_t i = 0; i < count; ++i) out[i] = bf16_to_f32(src[i]);
    } else if (tv.dtype == DType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.ptr);
        for (std::size_t i = 0; i < count; ++i) out[i] = f16_to_f32(src[i]);
    } else if (tv.dtype == DType::F8_E8M0 || tv.dtype == DType::U8) {
        for (std::size_t i = 0; i < count; ++i) out[i] = hv41rq::E8M0_TABLE[tv.ptr[i]];
    } else if (tv.dtype == DType::F8_E4M3) {
        for (std::size_t i = 0; i < count; ++i) out[i] = hv41rq::E4M3_TABLE[tv.ptr[i]];
    } else {
        return false;
    }
    return true;
}

bool read_linear_fp8(const promethevs::fmt::SafetensorsIndex& idx,
                     const std::string& prefix,
                     int expected_N,
                     int expected_K,
                     DeepSeekV41Model::LinearFP8& out,
                     bool required = true) {
    auto tv = idx.get_tensor(prefix + ".weight");
    if (!tv.valid()) {
        return !required;
    }
    out.N = expected_N;
    out.K = expected_K;

    using DType = promethevs::fmt::DType;
    if (tv.dtype == DType::F8_E4M3 || tv.dtype == DType::U8) {
        const std::size_t n_bytes = static_cast<std::size_t>(expected_N) * expected_K;
        if (tv.nbytes != n_bytes) return false;
        out.w_q.resize(n_bytes);
        std::memcpy(out.w_q.data(), tv.ptr, n_bytes);

        std::vector<float> scales;
        if (!read_tensor_f32(idx, prefix + ".scale", scales, false) || scales.empty()) {
            if (!read_tensor_f32(idx, prefix + ".weight_scale_inv", scales, false) || scales.empty()) {
                const std::size_t nb = (static_cast<std::size_t>(expected_N) + 31) / 32;
                const std::size_t kb = static_cast<std::size_t>(expected_K) / 32;
                scales.assign(nb * kb, 1.0f);
            }
        }
        out.w_s = std::move(scales);
        out.f32.clear();
        return true;
    }

    out.w_q.clear();
    out.w_s.clear();
    return read_tensor_f32(idx, prefix + ".weight", out.f32, required);
}

bool read_fp4_expert(const promethevs::fmt::SafetensorsIndex& idx,
                     const std::string& prefix,
                     DeepSeekV41Model::FP4Expert& exp) {
    auto load_pair = [&](const std::string& wname,
                         std::vector<uint8_t>& codes,
                         std::vector<uint8_t>& scales) -> bool {
        auto tc = idx.get_tensor(prefix + "." + wname + ".weight");
        auto ts = idx.get_tensor(prefix + "." + wname + ".scale");
        if (!ts.valid()) ts = idx.get_tensor(prefix + "." + wname + ".weight_scale_inv");
        if (!tc.valid() || !ts.valid()) return false;
        codes.assign(tc.ptr, tc.ptr + tc.nbytes);
        scales.assign(ts.ptr, ts.ptr + ts.nbytes);
        return true;
    };
    return load_pair("w1", exp.w1_c, exp.w1_s) &&
           load_pair("w2", exp.w2_c, exp.w2_s) &&
           load_pair("w3", exp.w3_c, exp.w3_s);
}

void make_synthetic_linear(DeepSeekV41Model::LinearFP8& lin, int N, int K, uint64_t& rng, float scale = 0.05f) {
    lin.N = N;
    lin.K = K;
    lin.f32.clear();
    lin.w_q.resize(static_cast<std::size_t>(N) * K);
    const std::size_t nb = (static_cast<std::size_t>(N) + 31) / 32;
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    lin.w_s.assign(nb * kb, scale);
    static constexpr uint8_t kCodes[8] = {0x00, 0x30, 0x38, 0x34, 0xB0, 0xB8, 0xB4, 0x28};
    for (std::size_t i = 0; i < lin.w_q.size(); ++i) {
        lin.w_q[i] = kCodes[splitmix64(rng) & 7u];
    }
}

void make_synthetic_fp4_expert(DeepSeekV41Model::FP4Expert& exp, int D, int FF, uint64_t& rng) {
    auto fill_mat = [&](int rows, int cols, std::vector<uint8_t>& c, std::vector<uint8_t>& s) {
        c.resize(static_cast<std::size_t>(rows) * (cols / 2));
        s.resize(static_cast<std::size_t>(rows) * (cols / 32));
        for (std::size_t i = 0; i < c.size(); ++i) {
            const uint8_t lo = static_cast<uint8_t>(splitmix64(rng) & 0xFu);
            const uint8_t hi = static_cast<uint8_t>(splitmix64(rng) & 0xFu);
            c[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        std::fill(s.begin(), s.end(), uint8_t{122});
    };
    fill_mat(FF, D, exp.w1_c, exp.w1_s);
    fill_mat(D, FF, exp.w2_c, exp.w2_s);
    fill_mat(FF, D, exp.w3_c, exp.w3_s);
}

}  // namespace

DeepSeekV41Model::DeepSeekV41Model(MoEModelConfig cfg,
                                   gpu::ComputeBackend* backend,
                                   storage::ExpertCache* cache)
    : cfg_(std::move(cfg)), backend_(backend), cache_(cache) {
    if (!backend_) {
        throw std::invalid_argument("DeepSeekV41Model: backend must not be null");
    }
    layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
    mtp_layers_.resize(static_cast<std::size_t>(std::max(1, cfg_.n_mtp_layers)));
    engrams_.resize(cfg_.engram_layer_ids.size());
    for (std::size_t i = 0; i < cfg_.engram_layer_ids.size(); ++i) {
        engrams_[i].layer_id = cfg_.engram_layer_ids[i];
        engrams_[i].num_embeddings = (i < cfg_.engram_num_embeddings.size())
                                         ? cfg_.engram_num_embeddings[i]
                                         : 128;
        engrams_[i].emb_dim = cfg_.engram_n_heads * cfg_.engram_head_dim;
        engram_layer_map_[cfg_.engram_layer_ids[i]] = static_cast<int>(i);
    }
    precompute_yarn_rope();
    init_engram_hash();
}

void DeepSeekV41Model::precompute_yarn_rope() {
    const int rd = cfg_.qk_rope_head_dim;
    const int half = rd / 2;
    const int max_s = std::max(1, cfg_.max_seq_len);

    auto compute_table = [&](float theta, int orig_len, float factor,
                             std::vector<float>& cos_out, std::vector<float>& sin_out) {
        cos_out.resize(static_cast<std::size_t>(max_s) * half);
        sin_out.resize(static_cast<std::size_t>(max_s) * half);
        std::vector<double> inv_freq(half);
        const double pi = 3.14159265358979323846;

        for (int i = 0; i < half; ++i) {
            const double base = 1.0 / std::pow(static_cast<double>(theta),
                                               static_cast<double>(2 * i) / static_cast<double>(rd));
            if (orig_len > 0 && factor > 1.0f) {
                auto find_corr = [&](float n_rot) -> double {
                    return (static_cast<double>(rd) *
                            std::log(static_cast<double>(orig_len) / (static_cast<double>(n_rot) * 2.0 * pi))) /
                           (2.0 * std::log(static_cast<double>(theta)));
                };
                const double low = std::floor(find_corr(cfg_.beta_fast));
                const double high = std::ceil(find_corr(cfg_.beta_slow));
                const double span = std::max(high - low, 1e-3);
                const double ramp = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
                inv_freq[i] = (1.0 - ramp) * (base / static_cast<double>(factor)) + ramp * base;
            } else {
                inv_freq[i] = base;
            }
        }
        const float mscale = (orig_len > 0 && factor > 1.0f)
                                 ? static_cast<float>(0.1 * std::log(static_cast<double>(factor)) + 1.0)
                                 : 1.0f;
        for (int pos = 0; pos < max_s; ++pos) {
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(pos) * inv_freq[i];
                cos_out[static_cast<std::size_t>(pos) * half + i] = static_cast<float>(std::cos(ang)) * mscale;
                sin_out[static_cast<std::size_t>(pos) * half + i] = static_cast<float>(std::sin(ang)) * mscale;
            }
        }
    };

    compute_table(cfg_.rope_theta, 0, 1.0f, rope_cos_, rope_sin_);
    compute_table(cfg_.compress_rope_theta, cfg_.original_seq_len, cfg_.rope_factor,
                  comp_rope_cos_, comp_rope_sin_);
}

void DeepSeekV41Model::init_engram_hash(uint64_t seed) {
    uint64_t s = seed;
    for (auto& eng : engrams_) {
        eng.hash_multipliers.resize(static_cast<std::size_t>(cfg_.engram_max_ngram_size));
        for (int n = 0; n < cfg_.engram_max_ngram_size; ++n) {
            eng.hash_multipliers[static_cast<std::size_t>(n)] = splitmix64(s) | 1ULL;
        }
    }
}

void DeepSeekV41Model::attach_b2_expert(int layer, int expert,
                                        std::vector<uint8_t> b2_w1,
                                        std::vector<uint8_t> b2_w2,
                                        std::vector<uint8_t> b2_w3) {
    if (layer < 0 || layer >= cfg_.n_layers) return;
    auto& lw = layers_[static_cast<std::size_t>(layer)];
    if (expert < 0 || expert >= static_cast<int>(lw.routed_b2.size())) return;
    auto& be = lw.routed_b2[static_cast<std::size_t>(expert)];
    be.w1 = std::move(b2_w1);
    be.w2 = std::move(b2_w2);
    be.w3 = std::move(b2_w3);
    be.attached = true;
}

bool DeepSeekV41Model::load_from_safetensors(const std::string& model_dirs, std::string* err) {
    promethevs::fmt::SafetensorsIndex idx;
    if (!idx.open(model_dirs, "model.safetensors.index.json", err)) {
        return false;
    }

    const int D = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate_size;

    if (!read_tensor_f32(idx, "embed.weight", embed_weight_, true)) {
        if (err) *err = "Missing embed.weight";
        return false;
    }
    if (!read_tensor_f32(idx, "norm.weight", norm_weight_, true)) {
        if (err) *err = "Missing norm.weight";
        return false;
    }
    if (!read_linear_fp8(idx, "head", cfg_.vocab_size, D, head_weight_, true)) {
        if (err) *err = "Missing head.weight";
        return false;
    }

    auto is_in = [](const std::vector<int>& v, int val) {
        return std::find(v.begin(), v.end(), val) != v.end();
    };

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[static_cast<std::size_t>(l)];
        const std::string p = "layers." + std::to_string(l);

        if (!read_tensor_f32(idx, p + ".attn_hc_mix.weight", lw.attn_hc_mix, true) ||
            !read_tensor_f32(idx, p + ".attn_hc_scale", lw.attn_hc_scale, true) ||
            !read_tensor_f32(idx, p + ".attn_hc_base", lw.attn_hc_base, true) ||
            !read_tensor_f32(idx, p + ".ffn_hc_mix.weight", lw.ffn_hc_mix, true) ||
            !read_tensor_f32(idx, p + ".ffn_hc_scale", lw.ffn_hc_scale, true) ||
            !read_tensor_f32(idx, p + ".ffn_hc_base", lw.ffn_hc_base, true)) {
            if (err) *err = "Missing HC weights in layer " + std::to_string(l);
            return false;
        }

        if (!read_tensor_f32(idx, p + ".attn_norm.weight", lw.attn_norm, true) ||
            !read_linear_fp8(idx, p + ".attn.wq_a", cfg_.q_lora_rank, D, lw.wq_a, true) ||
            !read_tensor_f32(idx, p + ".attn.q_norm.weight", lw.q_norm, true) ||
            !read_linear_fp8(idx, p + ".attn.wq_b", cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank, lw.wq_b, true) ||
            !read_linear_fp8(idx, p + ".attn.wkv", cfg_.head_dim, D, lw.wkv, true) ||
            !read_linear_fp8(idx, p + ".attn.wo_a", cfg_.o_lora_rank, cfg_.n_heads * cfg_.head_dim / cfg_.o_groups, lw.wo_a, true) ||
            !read_linear_fp8(idx, p + ".attn.wo_b", D, cfg_.o_lora_rank, lw.wo_b, true)) {
            if (err) *err = "Missing attention weights in layer " + std::to_string(l);
            return false;
        }
        read_tensor_f32(idx, p + ".attn.attn_sink", lw.attn_sink, false);

        const int cr = (l < static_cast<int>(cfg_.compress_ratios.size())) ? cfg_.compress_ratios[l] : 0;
        if (cr > 0 && idx.has_tensor(p + ".attn.compressor.proj.weight")) {
            lw.has_compressor = true;
            read_linear_fp8(idx, p + ".attn.compressor.proj", cfg_.head_dim, cfg_.head_dim, lw.comp_proj, true);
            read_tensor_f32(idx, p + ".attn.compressor.score", lw.comp_score, false);
        }
        if (is_in(cfg_.index_source_layers, l) && idx.has_tensor(p + ".attn.indexer.wq.weight")) {
            lw.has_indexer = true;
            read_linear_fp8(idx, p + ".attn.indexer.wq", cfg_.index_n_heads * cfg_.index_head_dim, D, lw.idx_wq, true);
            read_linear_fp8(idx, p + ".attn.indexer.wk", cfg_.index_head_dim, D, lw.idx_wk, true);
        }

        if (!read_tensor_f32(idx, p + ".ffn_norm.weight", lw.ffn_norm, true) ||
            !read_tensor_f32(idx, p + ".moe.gate.weight", lw.gate_w, true)) {
            if (err) *err = "Missing MoE gate/norm in layer " + std::to_string(l);
            return false;
        }
        read_tensor_f32(idx, p + ".moe.gate.bias", lw.gate_bias, false);

        lw.routed_fp4.resize(static_cast<std::size_t>(cfg_.n_routed_experts));
        lw.routed_b2.resize(static_cast<std::size_t>(cfg_.n_routed_experts));
        for (int e = 0; e < cfg_.n_routed_experts; ++e) {
            if (!read_fp4_expert(idx, p + ".moe.experts." + std::to_string(e),
                                 lw.routed_fp4[static_cast<std::size_t>(e)])) {
                if (err) *err = "Missing FP4 expert " + std::to_string(e) + " in layer " + std::to_string(l);
                return false;
            }
        }
        if (!read_linear_fp8(idx, p + ".moe.shared_experts.w1", FF, D, lw.shared_w1, true) ||
            !read_linear_fp8(idx, p + ".moe.shared_experts.w2", D, FF, lw.shared_w2, true) ||
            !read_linear_fp8(idx, p + ".moe.shared_experts.w3", FF, D, lw.shared_w3, true)) {
            if (err) *err = "Missing shared_experts in layer " + std::to_string(l);
            return false;
        }
    }

    for (std::size_t k = 0; k < engrams_.size(); ++k) {
        auto& eng = engrams_[k];
        const std::string p = "engram." + std::to_string(k);
        auto tv = idx.get_tensor(p + ".table.weight");
        if (tv.valid()) {
            eng.table_q.assign(tv.ptr, tv.ptr + tv.nbytes);
            if (!read_tensor_f32(idx, p + ".table.scale", eng.table_s, false) || eng.table_s.empty()) {
                eng.table_s.assign(static_cast<std::size_t>(eng.num_embeddings) * (eng.emb_dim / 32), 1.0f);
            }
            if (!read_linear_fp8(idx, p + ".wkv", 2 * D, eng.emb_dim, eng.wkv, true) ||
                !read_tensor_f32(idx, p + ".q_w", eng.q_w, true) ||
                !read_tensor_f32(idx, p + ".k_w", eng.k_w, true)) {
                if (err) *err = "Missing Engram weights for index " + std::to_string(k);
                return false;
            }
        }
    }

    {
        std::string first_dir = model_dirs;
        const std::size_t semi = first_dir.find(';');
        if (semi != std::string::npos) first_dir = first_dir.substr(0, semi);
        while (first_dir.size() > 1 && first_dir.back() == '/') first_dir.pop_back();
        std::ifstream hf(first_dir + "/engram_hash.bin", std::ios::binary);
        if (hf.is_open()) {
            uint32_t magic = 0, ver = 0, n_eng = 0, max_ng = 0;
            hf.read(reinterpret_cast<char*>(&magic), 4);
            hf.read(reinterpret_cast<char*>(&ver), 4);
            hf.read(reinterpret_cast<char*>(&n_eng), 4);
            hf.read(reinterpret_cast<char*>(&max_ng), 4);
            if (hf.good() && magic == 0x454E4748u && ver == 1 &&
                n_eng == engrams_.size() && max_ng == static_cast<uint32_t>(cfg_.engram_max_ngram_size)) {
                for (auto& eng : engrams_) {
                    eng.hash_multipliers.resize(max_ng);
                    hf.read(reinterpret_cast<char*>(eng.hash_multipliers.data()),
                            static_cast<std::streamsize>(max_ng * sizeof(uint64_t)));
                }
            }
        }
    }

    for (int j = 0; j < static_cast<int>(mtp_layers_.size()); ++j) {
        auto& dw = mtp_layers_[static_cast<std::size_t>(j)];
        const std::string p = "mtp." + std::to_string(j);
        if (!idx.has_tensor(p + ".attn_norm.weight")) continue;

        read_tensor_f32(idx, p + ".attn_norm.weight", dw.attn_norm, true);
        read_linear_fp8(idx, p + ".attn.wq_a", cfg_.q_lora_rank, D, dw.wq_a, true);
        read_tensor_f32(idx, p + ".attn.q_norm.weight", dw.q_norm, true);
        read_linear_fp8(idx, p + ".attn.wq_b", cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank, dw.wq_b, true);
        read_linear_fp8(idx, p + ".attn.wkv", cfg_.head_dim, D, dw.wkv, true);
        read_linear_fp8(idx, p + ".attn.wo_a", cfg_.o_lora_rank, cfg_.n_heads * cfg_.head_dim / cfg_.o_groups, dw.wo_a, true);
        read_linear_fp8(idx, p + ".attn.wo_b", D, cfg_.o_lora_rank, dw.wo_b, true);

        read_tensor_f32(idx, p + ".ffn_norm.weight", dw.ffn_norm, true);
        read_tensor_f32(idx, p + ".moe.gate.weight", dw.gate_w, true);
        read_tensor_f32(idx, p + ".moe.gate.bias", dw.gate_bias, false);

        dw.routed_fp4.resize(static_cast<std::size_t>(cfg_.dspark_n_routed_experts));
        for (int e = 0; e < cfg_.dspark_n_routed_experts; ++e) {
            read_fp4_expert(idx, p + ".moe.experts." + std::to_string(e),
                            dw.routed_fp4[static_cast<std::size_t>(e)]);
        }
        read_linear_fp8(idx, p + ".moe.shared_experts.w1", FF, D, dw.shared_w1, true);
        read_linear_fp8(idx, p + ".moe.shared_experts.w2", D, FF, dw.shared_w2, true);
        read_linear_fp8(idx, p + ".moe.shared_experts.w3", FF, D, dw.shared_w3, true);

        read_tensor_f32(idx, p + ".hidden_proj.weight", dw.hidden_proj, true);
        read_tensor_f32(idx, p + ".markov_u.weight", dw.markov_u, true);
        read_tensor_f32(idx, p + ".markov_v.weight", dw.markov_v, true);
        read_tensor_f32(idx, p + ".conf.weight", dw.conf_w, true);
        std::vector<float> cb;
        if (read_tensor_f32(idx, p + ".conf.bias", cb, false) && !cb.empty()) {
            dw.conf_b = cb[0];
        }
    }

    return true;
}

void DeepSeekV41Model::init_synthetic_weights(uint64_t seed) {
    uint64_t rng = seed;
    const int D = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate_size;
    const int hc = cfg_.hc_mult;
    const int hc_mix_rows = 2 * hc + hc * hc;

    embed_weight_.resize(static_cast<std::size_t>(cfg_.vocab_size) * D);
    for (float& v : embed_weight_) v = rand_uniform(rng, -0.1f, 0.1f);

    norm_weight_.assign(static_cast<std::size_t>(D), 1.0f);
    make_synthetic_linear(head_weight_, cfg_.vocab_size, D, rng, 0.05f);

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[static_cast<std::size_t>(l)];
        lw.attn_hc_mix.resize(static_cast<std::size_t>(hc_mix_rows) * hc * D);
        for (float& v : lw.attn_hc_mix) v = rand_uniform(rng, -0.02f, 0.02f);
        lw.attn_hc_scale.assign({0.1f, 0.1f, 0.1f});
        lw.attn_hc_base.assign(static_cast<std::size_t>(hc_mix_rows), 0.0f);

        lw.ffn_hc_mix.resize(static_cast<std::size_t>(hc_mix_rows) * hc * D);
        for (float& v : lw.ffn_hc_mix) v = rand_uniform(rng, -0.02f, 0.02f);
        lw.ffn_hc_scale.assign({0.1f, 0.1f, 0.1f});
        lw.ffn_hc_base.assign(static_cast<std::size_t>(hc_mix_rows), 0.0f);

        lw.attn_norm.assign(static_cast<std::size_t>(D), 1.0f);
        make_synthetic_linear(lw.wq_a, cfg_.q_lora_rank, D, rng, 0.04f);
        lw.q_norm.assign(static_cast<std::size_t>(cfg_.q_lora_rank), 1.0f);
        make_synthetic_linear(lw.wq_b, cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank, rng, 0.04f);
        make_synthetic_linear(lw.wkv, cfg_.head_dim, D, rng, 0.04f);
        make_synthetic_linear(lw.wo_a, cfg_.o_lora_rank, (cfg_.n_heads / cfg_.o_groups) * cfg_.head_dim, rng, 0.04f);
        make_synthetic_linear(lw.wo_b, D, cfg_.o_lora_rank, rng, 0.04f);

        lw.ffn_norm.assign(static_cast<std::size_t>(D), 1.0f);
        lw.gate_w.resize(static_cast<std::size_t>(cfg_.n_routed_experts) * D);
        for (float& v : lw.gate_w) v = rand_uniform(rng, -0.1f, 0.1f);
        lw.gate_bias.assign(static_cast<std::size_t>(cfg_.n_routed_experts), 0.0f);

        lw.routed_fp4.resize(static_cast<std::size_t>(cfg_.n_routed_experts));
        lw.routed_b2.resize(static_cast<std::size_t>(cfg_.n_routed_experts));
        for (int e = 0; e < cfg_.n_routed_experts; ++e) {
            make_synthetic_fp4_expert(lw.routed_fp4[static_cast<std::size_t>(e)], D, FF, rng);
        }
        make_synthetic_linear(lw.shared_w1, FF, D, rng, 0.04f);
        make_synthetic_linear(lw.shared_w2, D, FF, rng, 0.04f);
        make_synthetic_linear(lw.shared_w3, FF, D, rng, 0.04f);
    }

    for (auto& eng : engrams_) {
        eng.table_q.resize(static_cast<std::size_t>(eng.num_embeddings) * eng.emb_dim);
        for (uint8_t& q : eng.table_q) q = (splitmix64(rng) & 1u) ? 0x38u : 0xB8u;
        eng.table_s.assign(static_cast<std::size_t>(eng.num_embeddings) * (eng.emb_dim / 32), 0.05f);
        make_synthetic_linear(eng.wkv, 2 * D, eng.emb_dim, rng, 0.04f);
        eng.q_w.assign(static_cast<std::size_t>(D), 1.0f);
        eng.k_w.assign(static_cast<std::size_t>(D), 1.0f);
    }

    for (auto& dw : mtp_layers_) {
        dw.attn_norm.assign(static_cast<std::size_t>(D), 1.0f);
        make_synthetic_linear(dw.wq_a, cfg_.q_lora_rank, D, rng, 0.04f);
        dw.q_norm.assign(static_cast<std::size_t>(cfg_.q_lora_rank), 1.0f);
        make_synthetic_linear(dw.wq_b, cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank, rng, 0.04f);
        make_synthetic_linear(dw.wkv, cfg_.head_dim, D, rng, 0.04f);
        make_synthetic_linear(dw.wo_a, cfg_.o_lora_rank, (cfg_.n_heads / cfg_.o_groups) * cfg_.head_dim, rng, 0.04f);
        make_synthetic_linear(dw.wo_b, D, cfg_.o_lora_rank, rng, 0.04f);

        dw.ffn_norm.assign(static_cast<std::size_t>(D), 1.0f);
        dw.gate_w.resize(static_cast<std::size_t>(cfg_.dspark_n_routed_experts) * D);
        for (float& v : dw.gate_w) v = rand_uniform(rng, -0.1f, 0.1f);
        dw.gate_bias.assign(static_cast<std::size_t>(cfg_.dspark_n_routed_experts), 0.0f);
        dw.routed_fp4.resize(static_cast<std::size_t>(cfg_.dspark_n_routed_experts));
        for (int e = 0; e < cfg_.dspark_n_routed_experts; ++e) {
            make_synthetic_fp4_expert(dw.routed_fp4[static_cast<std::size_t>(e)], D, FF, rng);
        }
        make_synthetic_linear(dw.shared_w1, FF, D, rng, 0.04f);
        make_synthetic_linear(dw.shared_w2, D, FF, rng, 0.04f);
        make_synthetic_linear(dw.shared_w3, FF, D, rng, 0.04f);

        const int n_tgt = std::max(1, static_cast<int>(cfg_.dspark_target_layer_ids.size()));
        dw.hidden_proj.resize(static_cast<std::size_t>(D) * n_tgt * D);
        for (float& v : dw.hidden_proj) v = rand_uniform(rng, -0.05f, 0.05f);
        dw.markov_u.resize(static_cast<std::size_t>(cfg_.dspark_markov_rank) * D);
        for (float& v : dw.markov_u) v = rand_uniform(rng, -0.05f, 0.05f);
        dw.markov_v.resize(static_cast<std::size_t>(cfg_.vocab_size) * cfg_.dspark_markov_rank);
        for (float& v : dw.markov_v) v = rand_uniform(rng, -0.05f, 0.05f);
        dw.conf_w.resize(static_cast<std::size_t>(D));
        for (float& v : dw.conf_w) v = rand_uniform(rng, -0.1f, 0.1f);
        dw.conf_b = 0.0f;
    }
}

void DeepSeekV41Model::run_linear(const LinearFP8& w, const float* x, int M, float* out,
                                  gpu::StreamKind stream) const {
    if (!w.w_q.empty()) {
        std::vector<uint8_t> a_q(static_cast<std::size_t>(M) * w.K);
        std::vector<float> a_s(static_cast<std::size_t>(M) * (w.K / 32));
        backend_->act_quant_fp8(x, M, w.K, a_q.data(), a_s.data());
        backend_->linear_fp8(a_q.data(), a_s.data(), w.w_q.data(), w.w_s.data(), M, w.N, w.K, out, stream);
    } else if (!w.f32.empty()) {
        matmul_f32_nt(x, w.f32.data(), M, w.N, w.K, out);
    }
}

void DeepSeekV41Model::run_grouped_wo_a(const LinearFP8& wo_a, const float* x, int M, float* out,
                                        gpu::StreamKind stream) const {
    const int G = cfg_.o_groups;
    const int in_g = (cfg_.n_heads / G) * cfg_.head_dim;
    const int out_g = cfg_.o_lora_rank / G;

    if (!wo_a.w_q.empty()) {
        std::vector<float> x_g(static_cast<std::size_t>(M) * in_g);
        std::vector<uint8_t> a_q(static_cast<std::size_t>(M) * in_g);
        std::vector<float> a_s(static_cast<std::size_t>(M) * (in_g / 32));
        std::vector<float> y_g(static_cast<std::size_t>(M) * out_g);

        const std::size_t wq_stride = static_cast<std::size_t>(out_g) * in_g;
        const std::size_t ws_stride = ((static_cast<std::size_t>(out_g) + 31) / 32) * (in_g / 32);

        for (int g = 0; g < G; ++g) {
            for (int m = 0; m < M; ++m) {
                std::memcpy(x_g.data() + static_cast<std::size_t>(m) * in_g,
                            x + static_cast<std::size_t>(m) * (G * in_g) + static_cast<std::size_t>(g) * in_g,
                            static_cast<std::size_t>(in_g) * sizeof(float));
            }
            backend_->act_quant_fp8(x_g.data(), M, in_g, a_q.data(), a_s.data());
            backend_->linear_fp8(a_q.data(), a_s.data(),
                                 wo_a.w_q.data() + static_cast<std::size_t>(g) * wq_stride,
                                 wo_a.w_s.data() + static_cast<std::size_t>(g) * ws_stride,
                                 M, out_g, in_g, y_g.data(), stream);
            for (int m = 0; m < M; ++m) {
                std::memcpy(out + static_cast<std::size_t>(m) * cfg_.o_lora_rank + static_cast<std::size_t>(g) * out_g,
                            y_g.data() + static_cast<std::size_t>(m) * out_g,
                            static_cast<std::size_t>(out_g) * sizeof(float));
            }
        }
    } else if (!wo_a.f32.empty()) {
        for (int g = 0; g < G; ++g) {
            const float* wg = wo_a.f32.data() + static_cast<std::size_t>(g) * out_g * in_g;
            for (int m = 0; m < M; ++m) {
                const float* xm = x + static_cast<std::size_t>(m) * (G * in_g) + static_cast<std::size_t>(g) * in_g;
                float* om = out + static_cast<std::size_t>(m) * cfg_.o_lora_rank + static_cast<std::size_t>(g) * out_g;
                matmul_f32_nt(xm, wg, 1, out_g, in_g, om);
            }
        }
    }
}

void DeepSeekV41Model::run_engram(int engram_idx, const ForwardState& state,
                                  const int32_t* token_ids, int seqlen, int start_pos,
                                  float* h, gpu::StreamKind stream) const {
    const auto& eng = engrams_[static_cast<std::size_t>(engram_idx)];
    if (eng.table_q.empty()) return;

    const int D = cfg_.hidden_size;
    const int emb_dim = eng.emb_dim;
    const int kb = emb_dim / 32;
    std::vector<float> emb_buf(static_cast<std::size_t>(seqlen) * emb_dim, 0.0f);

    for (int t = 0; t < seqlen; ++t) {
        const int pos = start_pos + t;
        uint64_t hval = 0;
        const int max_n = cfg_.engram_max_ngram_size;
        for (int n = 0; n < max_n; ++n) {
            const int p = pos - n;
            int32_t tok = cfg_.engram_pad_token_id;
            if (p >= 0) {
                if (p >= start_pos && (p - start_pos) < seqlen) {
                    tok = token_ids[p - start_pos];
                } else if (p < static_cast<int>(state.engram_token_history.size())) {
                    tok = state.engram_token_history[static_cast<std::size_t>(p)];
                }
            }
            hval ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) *
                    eng.hash_multipliers[static_cast<std::size_t>(n)];
        }
        const int row = static_cast<int>(hval % static_cast<uint64_t>(eng.num_embeddings));
        const uint8_t* q_row = eng.table_q.data() + static_cast<std::size_t>(row) * emb_dim;
        const float* s_row = eng.table_s.data() + static_cast<std::size_t>(row) * kb;
        float* dst = emb_buf.data() + static_cast<std::size_t>(t) * emb_dim;
        for (int b = 0; b < kb; ++b) {
            const float sc = s_row[b];
            for (int i = 0; i < 32; ++i) {
                dst[b * 32 + i] = hv41rq::E4M3_TABLE[q_row[b * 32 + i]] * sc;
            }
        }
    }

    std::vector<float> kv(static_cast<std::size_t>(seqlen) * 2 * D);
    run_linear(eng.wkv, emb_buf.data(), seqlen, kv.data(), stream);

    std::vector<float> key(static_cast<std::size_t>(seqlen) * D);
    std::vector<float> val(static_cast<std::size_t>(seqlen) * D);
    for (int t = 0; t < seqlen; ++t) {
        std::memcpy(key.data() + static_cast<std::size_t>(t) * D,
                    kv.data() + static_cast<std::size_t>(t) * 2 * D,
                    static_cast<std::size_t>(D) * sizeof(float));
        std::memcpy(val.data() + static_cast<std::size_t>(t) * D,
                    kv.data() + static_cast<std::size_t>(t) * 2 * D + D,
                    static_cast<std::size_t>(D) * sizeof(float));
    }
    backend_->engram_fuse(h, key.data(), val.data(), eng.q_w.data(), eng.k_w.data(),
                          seqlen, cfg_.hc_mult, D, cfg_.norm_eps, stream);
}

void DeepSeekV41Model::run_hc_pre(const std::vector<float>& mix_w,
                                  const std::vector<float>& scale,
                                  const std::vector<float>& base,
                                  const float* h, int N_tok,
                                  std::vector<float>& pre_out,
                                  std::vector<float>& post_out,
                                  std::vector<float>& comb_out,
                                  std::vector<float>& h_in,
                                  gpu::StreamKind stream) const {
    const int hc = cfg_.hc_mult;
    const int D = cfg_.hidden_size;
    const int mix_rows = 2 * hc + hc * hc;

    std::vector<float> mixes(static_cast<std::size_t>(N_tok) * mix_rows);
    matmul_f32_nt(h, mix_w.data(), N_tok, mix_rows, hc * D, mixes.data());

    pre_out.resize(static_cast<std::size_t>(N_tok) * hc);
    post_out.resize(static_cast<std::size_t>(N_tok) * hc);
    comb_out.resize(static_cast<std::size_t>(N_tok) * hc * hc);
    backend_->hc_split_sinkhorn(mixes.data(), scale.data(), base.data(),
                                N_tok, hc, cfg_.hc_sinkhorn_iters, cfg_.hc_eps,
                                pre_out.data(), post_out.data(), comb_out.data(), stream);

    h_in.assign(static_cast<std::size_t>(N_tok) * D, 0.0f);
    for (int t = 0; t < N_tok; ++t) {
        for (int m = 0; m < hc; ++m) {
            const float w = pre_out[static_cast<std::size_t>(t) * hc + m];
            const float* hm = h + (static_cast<std::size_t>(t) * hc + m) * D;
            float* dst = h_in.data() + static_cast<std::size_t>(t) * D;
            for (int d = 0; d < D; ++d) {
                dst[d] += w * hm[d];
            }
        }
    }
}

void DeepSeekV41Model::apply_hc_post(const float* comb, const float* post,
                                     const float* sub_out, float* h,
                                     int N_tok, int hc_mult, int D) {
    std::vector<float> h_new(static_cast<std::size_t>(hc_mult) * D);
    for (int t = 0; t < N_tok; ++t) {
        const float* ct = comb + static_cast<std::size_t>(t) * hc_mult * hc_mult;
        const float* pt = post + static_cast<std::size_t>(t) * hc_mult;
        const float* st = sub_out + static_cast<std::size_t>(t) * D;
        float* ht = h + static_cast<std::size_t>(t) * hc_mult * D;

        for (int m = 0; m < hc_mult; ++m) {
            float* dst = h_new.data() + static_cast<std::size_t>(m) * D;
            const float pm = pt[m];
            for (int d = 0; d < D; ++d) {
                dst[d] = pm * st[d];
            }
            for (int k = 0; k < hc_mult; ++k) {
                const float cmk = ct[m * hc_mult + k];
                const float* hk = ht + static_cast<std::size_t>(k) * D;
                for (int d = 0; d < D; ++d) {
                    dst[d] += cmk * hk[d];
                }
            }
        }
        std::memcpy(ht, h_new.data(), static_cast<std::size_t>(hc_mult) * D * sizeof(float));
    }
}

void DeepSeekV41Model::forward_tokens(ForwardState& state,
                                      const int32_t* token_ids,
                                      int seqlen,
                                      int start_pos,
                                      ExecMode mode,
                                      gpu::StreamKind stream,
                                      std::vector<float>& out_logits,
                                      std::vector<float>* out_main_hidden) {
    if (state.layers.empty()) {
        state.init(cfg_);
    }
    if (static_cast<int>(state.engram_token_history.size()) < start_pos + seqlen) {
        state.engram_token_history.resize(static_cast<std::size_t>(start_pos + seqlen),
                                          cfg_.engram_pad_token_id);
    }
    for (int t = 0; t < seqlen; ++t) {
        state.engram_token_history[static_cast<std::size_t>(start_pos + t)] = token_ids[t];
    }

    const int D = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate_size;
    const int hc = cfg_.hc_mult;
    const int H = cfg_.n_heads;
    const int HD = cfg_.head_dim;
    const int RD = cfg_.qk_rope_head_dim;
    const int half_rd = RD / 2;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> h(static_cast<std::size_t>(seqlen) * hc * D);
    for (int t = 0; t < seqlen; ++t) {
        const float* emb = embed_weight_.data() + static_cast<std::size_t>(token_ids[t]) * D;
        for (int m = 0; m < hc; ++m) {
            std::memcpy(h.data() + (static_cast<std::size_t>(t) * hc + m) * D,
                        emb, static_cast<std::size_t>(D) * sizeof(float));
        }
    }

    const int n_tgt = static_cast<int>(cfg_.dspark_target_layer_ids.size());
    if (out_main_hidden) {
        out_main_hidden->assign(static_cast<std::size_t>(seqlen) * std::max(1, n_tgt) * D, 0.0f);
    }

    std::vector<float> pre_out, post_out, comb_out, h_in;
    std::vector<float> norm_buf(static_cast<std::size_t>(seqlen) * D);
    std::vector<float> q_a(static_cast<std::size_t>(seqlen) * cfg_.q_lora_rank);
    std::vector<float> q(static_cast<std::size_t>(seqlen) * H * HD);
    std::vector<float> kv_new(static_cast<std::size_t>(seqlen) * HD);
    std::vector<float> attn_out(static_cast<std::size_t>(seqlen) * H * HD);
    std::vector<float> o_lora(static_cast<std::size_t>(seqlen) * cfg_.o_lora_rank);
    std::vector<float> sub_out(static_cast<std::size_t>(seqlen) * D);

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto eng_it = engram_layer_map_.find(l);
        if (eng_it != engram_layer_map_.end()) {
            run_engram(eng_it->second, state, token_ids, seqlen, start_pos, h.data(), stream);
        }

        if (out_main_hidden) {
            auto tgt_it = std::find(cfg_.dspark_target_layer_ids.begin(),
                                    cfg_.dspark_target_layer_ids.end(), l);
            if (tgt_it != cfg_.dspark_target_layer_ids.end()) {
                const int ti = static_cast<int>(tgt_it - cfg_.dspark_target_layer_ids.begin());
                const float inv_hc = 1.0f / static_cast<float>(hc);
                for (int t = 0; t < seqlen; ++t) {
                    float* dst = out_main_hidden->data() +
                                 (static_cast<std::size_t>(t) * n_tgt + ti) * D;
                    for (int d = 0; d < D; ++d) {
                        float sum = 0.0f;
                        for (int m = 0; m < hc; ++m) {
                            sum += h[(static_cast<std::size_t>(t) * hc + m) * D + d];
                        }
                        dst[d] = sum * inv_hc;
                    }
                }
            }
        }

        const auto& lw = layers_[static_cast<std::size_t>(l)];
        auto& lk = state.layers[static_cast<std::size_t>(l)];

        run_hc_pre(lw.attn_hc_mix, lw.attn_hc_scale, lw.attn_hc_base,
                   h.data(), seqlen, pre_out, post_out, comb_out, h_in, stream);

        backend_->rmsnorm(h_in.data(), lw.attn_norm.data(), seqlen, D, cfg_.norm_eps, norm_buf.data(), stream);

        run_linear(lw.wq_a, norm_buf.data(), seqlen, q_a.data(), stream);
        backend_->rmsnorm(q_a.data(), lw.q_norm.data(), seqlen, cfg_.q_lora_rank, cfg_.norm_eps, q_a.data(), stream);
        run_linear(lw.wq_b, q_a.data(), seqlen, q.data(), stream);

        const int cr = (l < static_cast<int>(cfg_.compress_ratios.size())) ? cfg_.compress_ratios[l] : 0;
        const float* cos_tbl = (cr > 0) ? comp_rope_cos_.data() : rope_cos_.data();
        const float* sin_tbl = (cr > 0) ? comp_rope_sin_.data() : rope_sin_.data();

        backend_->yarn_rope(q.data(),
                            cos_tbl + static_cast<std::size_t>(start_pos) * half_rd,
                            sin_tbl + static_cast<std::size_t>(start_pos) * half_rd,
                            1, seqlen, H, RD, HD, false, stream);

        run_linear(lw.wkv, norm_buf.data(), seqlen, kv_new.data(), stream);
        backend_->yarn_rope(kv_new.data(),
                            cos_tbl + static_cast<std::size_t>(start_pos) * half_rd,
                            sin_tbl + static_cast<std::size_t>(start_pos) * half_rd,
                            1, seqlen, 1, RD, HD, false, stream);

        {
            std::vector<uint8_t> kv_q(static_cast<std::size_t>(seqlen) * HD);
            std::vector<float> kv_s(static_cast<std::size_t>(seqlen) * (HD / 32));
            backend_->act_quant_fp8(kv_new.data(), seqlen, HD, kv_q.data(), kv_s.data());
            for (int t = 0; t < seqlen; ++t) {
                const int slot = (start_pos + t) % cfg_.window_size;
                float* dst = lk.window_kv.data() + static_cast<std::size_t>(slot) * HD;
                const uint8_t* q_row = kv_q.data() + static_cast<std::size_t>(t) * HD;
                const float* s_row = kv_s.data() + static_cast<std::size_t>(t) * (HD / 32);
                for (int b = 0; b < HD / 32; ++b) {
                    const float sc = s_row[b];
                    for (int i = 0; i < 32; ++i) {
                        dst[b * 32 + i] = hv41rq::E4M3_TABLE[q_row[b * 32 + i]] * sc;
                    }
                }
            }
        }

        if (cr > 0) {
            for (int t = 0; t < seqlen; ++t) {
                const float* src = kv_new.data() + static_cast<std::size_t>(t) * HD;
                for (int d = 0; d < HD; ++d) {
                    lk.comp_kv_state[static_cast<std::size_t>(d)] += src[d];
                }
                ++lk.comp_partial_count;
                if (lk.comp_partial_count == cr) {
                    const float inv_cr = 1.0f / static_cast<float>(cr);
                    for (int d = 0; d < HD; ++d) {
                        lk.comp_kv_state[static_cast<std::size_t>(d)] *= inv_cr;
                    }
                    backend_->fp4_act_quant_inplace(lk.comp_kv_state.data(), 1, HD, 16, true);
                    if (lk.comp_len * HD < static_cast<int>(lk.comp_kv.size())) {
                        std::memcpy(lk.comp_kv.data() + static_cast<std::size_t>(lk.comp_len) * HD,
                                    lk.comp_kv_state.data(),
                                    static_cast<std::size_t>(HD) * sizeof(float));
                        ++lk.comp_len;
                    }
                    std::fill(lk.comp_kv_state.begin(), lk.comp_kv_state.end(), 0.0f);
                    lk.comp_partial_count = 0;
                }
            }
        }

        const int S_win = cfg_.window_size;
        const int topk = std::min(cfg_.window_size, cfg_.index_topk > 0 ? cfg_.index_topk : cfg_.window_size);
        std::vector<int32_t> topk_idxs(static_cast<std::size_t>(seqlen) * topk, -1);

        if (lw.has_indexer) {
            std::vector<float> idx_q(static_cast<std::size_t>(seqlen) * cfg_.index_n_heads * cfg_.index_head_dim);
            std::vector<float> idx_k(static_cast<std::size_t>(seqlen) * cfg_.index_head_dim);
            run_linear(lw.idx_wq, norm_buf.data(), seqlen, idx_q.data(), stream);
            run_linear(lw.idx_wk, norm_buf.data(), seqlen, idx_k.data(), stream);
            for (int t = 0; t < seqlen; ++t) {
                std::memcpy(lk.index_k_cache.data() + static_cast<std::size_t>(start_pos + t) * cfg_.index_head_dim,
                            idx_k.data() + static_cast<std::size_t>(t) * cfg_.index_head_dim,
                            static_cast<std::size_t>(cfg_.index_head_dim) * sizeof(float));
            }
        }

        for (int t = 0; t < seqlen; ++t) {
            const int cur_pos = start_pos + t;
            const int first_valid = std::max(0, cur_pos - cfg_.window_size + 1);
            const int count = std::min(topk, cur_pos - first_valid + 1);
            for (int j = 0; j < count; ++j) {
                const int p = cur_pos - j;
                topk_idxs[static_cast<std::size_t>(t) * topk + j] = p % S_win;
            }
        }

        backend_->sparse_attn(q.data(), lk.window_kv.data(),
                              lw.attn_sink.empty() ? nullptr : lw.attn_sink.data(),
                              topk_idxs.data(), 1, seqlen, H, HD, S_win, topk,
                              softmax_scale, attn_out.data(), stream);

        backend_->yarn_rope(attn_out.data(),
                            cos_tbl + static_cast<std::size_t>(start_pos) * half_rd,
                            sin_tbl + static_cast<std::size_t>(start_pos) * half_rd,
                            1, seqlen, H, RD, HD, true, stream);

        run_grouped_wo_a(lw.wo_a, attn_out.data(), seqlen, o_lora.data(), stream);
        run_linear(lw.wo_b, o_lora.data(), seqlen, sub_out.data(), stream);

        apply_hc_post(comb_out.data(), post_out.data(), sub_out.data(), h.data(), seqlen, hc, D);

        run_hc_pre(lw.ffn_hc_mix, lw.ffn_hc_scale, lw.ffn_hc_base,
                   h.data(), seqlen, pre_out, post_out, comb_out, h_in, stream);

        backend_->rmsnorm(h_in.data(), lw.ffn_norm.data(), seqlen, D, cfg_.norm_eps, norm_buf.data(), stream);

        const int E = cfg_.n_routed_experts;
        const int K_act = cfg_.n_activated_experts;
        std::vector<float> router_logits(static_cast<std::size_t>(seqlen) * E);
        matmul_f32_nt(norm_buf.data(), lw.gate_w.data(), seqlen, E, D, router_logits.data());

        std::vector<float> route_w(static_cast<std::size_t>(seqlen) * K_act);
        std::vector<int32_t> route_idx(static_cast<std::size_t>(seqlen) * K_act);
        backend_->moe_gate_topk(router_logits.data(),
                                lw.gate_bias.empty() ? nullptr : lw.gate_bias.data(),
                                seqlen, E, K_act, cfg_.route_scale,
                                route_w.data(), route_idx.data(), stream);

        std::fill(sub_out.begin(), sub_out.end(), 0.0f);
        std::vector<float> exp_out(static_cast<std::size_t>(D));

        for (int t = 0; t < seqlen; ++t) {
            const float* xt = norm_buf.data() + static_cast<std::size_t>(t) * D;
            float* ot = sub_out.data() + static_cast<std::size_t>(t) * D;
            for (int k = 0; k < K_act; ++k) {
                const int eid = route_idx[static_cast<std::size_t>(t) * K_act + k];
                const float rw = route_w[static_cast<std::size_t>(t) * K_act + k];
                if (mode == ExecMode::Cheap && rw < expert_skip_threshold_) {
                    continue;
                }
                const auto& be = lw.routed_b2[static_cast<std::size_t>(eid)];
                if (mode == ExecMode::Cheap && be.attached) {
                    backend_->expert_b2_swiglu(xt, 1, D, FF,
                                               be.w1.data(), be.w2.data(), be.w3.data(),
                                               &rw, cfg_.swiglu_limit, exp_out.data(), stream);
                } else {
                    const auto& fe = lw.routed_fp4[static_cast<std::size_t>(eid)];
                    backend_->expert_fp4_swiglu(xt, 1, D, FF,
                                                fe.w1_c.data(), fe.w1_s.data(),
                                                fe.w2_c.data(), fe.w2_s.data(),
                                                fe.w3_c.data(), fe.w3_s.data(),
                                                &rw, cfg_.swiglu_limit, exp_out.data(), stream);
                }
                for (int d = 0; d < D; ++d) {
                    ot[d] += exp_out[static_cast<std::size_t>(d)];
                }
            }
        }

        {
            std::vector<float> sg(static_cast<std::size_t>(seqlen) * FF);
            std::vector<float> su(static_cast<std::size_t>(seqlen) * FF);
            std::vector<float> sh(static_cast<std::size_t>(seqlen) * FF);
            std::vector<float> so(static_cast<std::size_t>(seqlen) * D);
            run_linear(lw.shared_w1, norm_buf.data(), seqlen, sg.data(), stream);
            run_linear(lw.shared_w3, norm_buf.data(), seqlen, su.data(), stream);
            for (std::size_t i = 0; i < sh.size(); ++i) {
                sh[i] = swiglu_scalar(sg[i], su[i], cfg_.swiglu_limit);
            }
            run_linear(lw.shared_w2, sh.data(), seqlen, so.data(), stream);
            for (std::size_t i = 0; i < sub_out.size(); ++i) {
                sub_out[i] += so[i];
            }
        }

        apply_hc_post(comb_out.data(), post_out.data(), sub_out.data(), h.data(), seqlen, hc, D);
    }

    std::vector<float> h_final(static_cast<std::size_t>(seqlen) * D, 0.0f);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int t = 0; t < seqlen; ++t) {
        float* dst = h_final.data() + static_cast<std::size_t>(t) * D;
        for (int m = 0; m < hc; ++m) {
            const float* hm = h.data() + (static_cast<std::size_t>(t) * hc + m) * D;
            for (int d = 0; d < D; ++d) {
                dst[d] += hm[d] * inv_hc;
            }
        }
    }
    backend_->rmsnorm(h_final.data(), norm_weight_.data(), seqlen, D, cfg_.norm_eps, norm_buf.data(), stream);
    out_logits.resize(static_cast<std::size_t>(seqlen) * cfg_.vocab_size);
    run_linear(head_weight_, norm_buf.data(), seqlen, out_logits.data(), stream);

    state.seq_pos = start_pos + seqlen;
}

void DeepSeekV41Model::forward_draft(ForwardState& state,
                                     int32_t anchor_token,
                                     const float* main_hidden,
                                     int start_pos,
                                     ExecMode mode,
                                     gpu::StreamKind stream,
                                     std::vector<int32_t>& out_tokens,
                                     std::vector<float>& out_conf) {
    (void)mode;
    if (state.dspark_window_kv.empty()) {
        state.init(cfg_);
    }
    const auto& dw = mtp_layers_[0];
    const int D = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate_size;
    const int H = cfg_.n_heads;
    const int HD = cfg_.head_dim;
    const int RD = cfg_.qk_rope_head_dim;
    const int half_rd = RD / 2;
    const int B_blk = cfg_.dspark_block_size;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    auto& dkv = state.dspark_window_kv[0];

    const int n_tgt = std::max(1, static_cast<int>(cfg_.dspark_target_layer_ids.size()));

    auto project_anchor = [&](int32_t tok, const float* mh, std::vector<float>& out) {
        out.resize(static_cast<std::size_t>(D));
        const float* emb = embed_weight_.data() + static_cast<std::size_t>(tok) * D;
        if (mh && !dw.hidden_proj.empty()) {
            matmul_f32_nt(mh, dw.hidden_proj.data(), 1, D, n_tgt * D, out.data());
            for (int d = 0; d < D; ++d) out[static_cast<std::size_t>(d)] += emb[d];
        } else {
            std::memcpy(out.data(), emb, static_cast<std::size_t>(D) * sizeof(float));
        }
    };

    if (start_pos == 0) {
        std::vector<float> x(static_cast<std::size_t>(D));
        project_anchor(anchor_token, main_hidden, x);
        std::vector<float> xn(static_cast<std::size_t>(D));
        backend_->rmsnorm(x.data(), dw.attn_norm.data(), 1, D, cfg_.norm_eps, xn.data(), stream);
        std::vector<float> kv(static_cast<std::size_t>(HD));
        run_linear(dw.wkv, xn.data(), 1, kv.data(), stream);
        backend_->yarn_rope(kv.data(), rope_cos_.data(), rope_sin_.data(), 1, 1, 1, RD, HD, false, stream);
        std::memcpy(dkv.data(), kv.data(), static_cast<std::size_t>(HD) * sizeof(float));
        state.dspark_pos = 1;
        out_tokens.clear();
        out_conf.clear();
        return;
    }

    std::vector<float> h(static_cast<std::size_t>(B_blk) * D);
    {
        std::vector<float> x0;
        project_anchor(anchor_token, main_hidden, x0);
        std::memcpy(h.data(), x0.data(), static_cast<std::size_t>(D) * sizeof(float));
        for (int b = 1; b < B_blk; ++b) {
            const float* noise_emb = embed_weight_.data() +
                                     static_cast<std::size_t>(cfg_.dspark_noise_token_id) * D;
            std::memcpy(h.data() + static_cast<std::size_t>(b) * D, noise_emb,
                        static_cast<std::size_t>(D) * sizeof(float));
        }
    }

    std::vector<float> xn(static_cast<std::size_t>(B_blk) * D);
    backend_->rmsnorm(h.data(), dw.attn_norm.data(), B_blk, D, cfg_.norm_eps, xn.data(), stream);

    std::vector<float> q_a(static_cast<std::size_t>(B_blk) * cfg_.q_lora_rank);
    std::vector<float> q(static_cast<std::size_t>(B_blk) * H * HD);
    std::vector<float> kv_new(static_cast<std::size_t>(B_blk) * HD);
    run_linear(dw.wq_a, xn.data(), B_blk, q_a.data(), stream);
    backend_->rmsnorm(q_a.data(), dw.q_norm.data(), B_blk, cfg_.q_lora_rank, cfg_.norm_eps, q_a.data(), stream);
    run_linear(dw.wq_b, q_a.data(), B_blk, q.data(), stream);
    run_linear(dw.wkv, xn.data(), B_blk, kv_new.data(), stream);

    backend_->yarn_rope(q.data(),
                        rope_cos_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        rope_sin_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        1, B_blk, H, RD, HD, false, stream);
    backend_->yarn_rope(kv_new.data(),
                        rope_cos_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        rope_sin_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        1, B_blk, 1, RD, HD, false, stream);

    for (int b = 0; b < B_blk; ++b) {
        const int slot = (start_pos + b) % cfg_.window_size;
        std::memcpy(dkv.data() + static_cast<std::size_t>(slot) * HD,
                    kv_new.data() + static_cast<std::size_t>(b) * HD,
                    static_cast<std::size_t>(HD) * sizeof(float));
    }

    const int S_win = cfg_.window_size;
    std::vector<int32_t> topk_idxs(static_cast<std::size_t>(B_blk) * S_win, -1);
    for (int b = 0; b < B_blk; ++b) {
        const int cur_pos = start_pos + b;
        const int first_valid = std::max(0, cur_pos - S_win + 1);
        const int count = cur_pos - first_valid + 1;
        for (int j = 0; j < count; ++j) {
            topk_idxs[static_cast<std::size_t>(b) * S_win + j] = (cur_pos - j) % S_win;
        }
    }

    std::vector<float> attn_out(static_cast<std::size_t>(B_blk) * H * HD);
    backend_->sparse_attn(q.data(), dkv.data(), nullptr, topk_idxs.data(),
                          1, B_blk, H, HD, S_win, S_win, softmax_scale, attn_out.data(), stream);
    backend_->yarn_rope(attn_out.data(),
                        rope_cos_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        rope_sin_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        1, B_blk, H, RD, HD, true, stream);

    std::vector<float> o_lora(static_cast<std::size_t>(B_blk) * cfg_.o_lora_rank);
    std::vector<float> sub_out(static_cast<std::size_t>(B_blk) * D);
    run_grouped_wo_a(dw.wo_a, attn_out.data(), B_blk, o_lora.data(), stream);
    run_linear(dw.wo_b, o_lora.data(), B_blk, sub_out.data(), stream);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += sub_out[i];

    backend_->rmsnorm(h.data(), dw.ffn_norm.data(), B_blk, D, cfg_.norm_eps, xn.data(), stream);
    const int E = cfg_.dspark_n_routed_experts;
    const int K_act = cfg_.dspark_n_activated_experts;
    std::vector<float> logits(static_cast<std::size_t>(B_blk) * E);
    matmul_f32_nt(xn.data(), dw.gate_w.data(), B_blk, E, D, logits.data());
    std::vector<float> rw(static_cast<std::size_t>(B_blk) * K_act);
    std::vector<int32_t> ridx(static_cast<std::size_t>(B_blk) * K_act);
    backend_->moe_gate_topk(logits.data(), dw.gate_bias.empty() ? nullptr : dw.gate_bias.data(),
                            B_blk, E, K_act, cfg_.route_scale, rw.data(), ridx.data(), stream);

    std::fill(sub_out.begin(), sub_out.end(), 0.0f);
    std::vector<float> exp_out(static_cast<std::size_t>(D));
    for (int b = 0; b < B_blk; ++b) {
        const float* xb = xn.data() + static_cast<std::size_t>(b) * D;
        float* ob = sub_out.data() + static_cast<std::size_t>(b) * D;
        for (int k = 0; k < K_act; ++k) {
            const int eid = ridx[static_cast<std::size_t>(b) * K_act + k];
            const float w = rw[static_cast<std::size_t>(b) * K_act + k];
            const auto& fe = dw.routed_fp4[static_cast<std::size_t>(eid)];
            backend_->expert_fp4_swiglu(xb, 1, D, FF,
                                        fe.w1_c.data(), fe.w1_s.data(),
                                        fe.w2_c.data(), fe.w2_s.data(),
                                        fe.w3_c.data(), fe.w3_s.data(),
                                        &w, cfg_.swiglu_limit, exp_out.data(), stream);
            for (int d = 0; d < D; ++d) ob[d] += exp_out[static_cast<std::size_t>(d)];
        }
    }
    {
        std::vector<float> sg(static_cast<std::size_t>(B_blk) * FF);
        std::vector<float> su(static_cast<std::size_t>(B_blk) * FF);
        std::vector<float> sh(static_cast<std::size_t>(B_blk) * FF);
        std::vector<float> so(static_cast<std::size_t>(B_blk) * D);
        run_linear(dw.shared_w1, xn.data(), B_blk, sg.data(), stream);
        run_linear(dw.shared_w3, xn.data(), B_blk, su.data(), stream);
        for (std::size_t i = 0; i < sh.size(); ++i) sh[i] = swiglu_scalar(sg[i], su[i], cfg_.swiglu_limit);
        run_linear(dw.shared_w2, sh.data(), B_blk, so.data(), stream);
        for (std::size_t i = 0; i < sub_out.size(); ++i) sub_out[i] += so[i];
    }
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += sub_out[i];

    std::vector<float> u_out(static_cast<std::size_t>(B_blk) * cfg_.dspark_markov_rank);
    std::vector<float> v_logits(static_cast<std::size_t>(B_blk) * cfg_.vocab_size);
    matmul_f32_nt(h.data(), dw.markov_u.data(), B_blk, cfg_.dspark_markov_rank, D, u_out.data());
    matmul_f32_nt(u_out.data(), dw.markov_v.data(), B_blk, cfg_.vocab_size, cfg_.dspark_markov_rank, v_logits.data());

    out_tokens.resize(static_cast<std::size_t>(B_blk));
    out_conf.resize(static_cast<std::size_t>(B_blk));
    for (int b = 0; b < B_blk; ++b) {
        const float* lg = v_logits.data() + static_cast<std::size_t>(b) * cfg_.vocab_size;
        int best_id = 0;
        float best_val = lg[0];
        for (int v = 1; v < cfg_.vocab_size; ++v) {
            if (lg[v] > best_val) {
                best_val = lg[v];
                best_id = v;
            }
        }
        out_tokens[static_cast<std::size_t>(b)] = best_id;

        const float* hb = h.data() + static_cast<std::size_t>(b) * D;
        double dot = static_cast<double>(dw.conf_b);
        for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(hb[d]) * static_cast<double>(dw.conf_w[static_cast<std::size_t>(d)]);
        }
        out_conf[static_cast<std::size_t>(b)] = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
    }

    state.dspark_pos = start_pos + B_blk;
}

}  // namespace promethevs::model
