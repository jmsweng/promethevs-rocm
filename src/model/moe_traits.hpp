#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu/backend.hpp"

namespace promethevs::model {

enum class ExpertWeightFormat {
    FP4_E2M1_E8M0,
    FP8_E4M3,
    BF16,
};

enum class ExecMode {
    Cheap,
    Exact,
};

struct MoEModelConfig {
    int vocab_size = 129280;
    int hidden_size = 5120;
    int moe_intermediate_size = 2304;
    int n_layers = 61;
    int n_mtp_layers = 1;
    int n_heads = 128;
    int head_dim = 128;
    int qk_rope_head_dim = 64;
    int q_lora_rank = 1536;
    int o_lora_rank = 512;
    int o_groups = 16;

    int n_routed_experts = 256;
    int n_activated_experts = 8;

    int dspark_n_routed_experts = 64;
    int dspark_n_activated_experts = 4;
    int dspark_block_size = 4;
    int dspark_noise_token_id = 0;
    int dspark_markov_rank = 512;
    std::vector<int> dspark_target_layer_ids = {30, 60};

    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-4f;
    float norm_eps = 1e-6f;
    float swiglu_limit = 7.0f;
    float route_scale = 1.0f;

    int window_size = 512;
    std::vector<int> compress_ratios;
    std::vector<int> kv_source_layers;
    std::vector<int> index_source_layers;
    int index_n_heads = 64;
    int index_head_dim = 128;
    int index_topk = 2048;
    int candidate_source_layer = 0;
    int candidate_topk_blocks = 128;
    int candidate_block_size = 16;

    float rope_theta = 10000.0f;
    float compress_rope_theta = 10000.0f;
    int original_seq_len = 4096;
    float rope_factor = 40.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;

    std::vector<int> engram_layer_ids;
    std::vector<int> engram_num_embeddings;
    int engram_max_ngram_size = 3;
    int engram_vocab_size = 16000000;
    int engram_n_heads = 8;
    int engram_head_dim = 128;
    int engram_pad_token_id = 0;
    int engram_compressed_vocab_size = 129280;

    int max_seq_len = 4096;
    bool v41_1214_exact = false;
    ExpertWeightFormat expert_format = ExpertWeightFormat::FP4_E2M1_E8M0;

    static MoEModelConfig deepseek_v41_flash_1017() {
        MoEModelConfig cfg;
        cfg.vocab_size = 129280;
        cfg.hidden_size = 5120;
        cfg.moe_intermediate_size = 2304;
        cfg.n_layers = 61;
        cfg.n_mtp_layers = 1;
        cfg.n_heads = 128;
        cfg.head_dim = 128;
        cfg.qk_rope_head_dim = 64;
        cfg.q_lora_rank = 1536;
        cfg.o_lora_rank = 512;
        cfg.o_groups = 16;
        cfg.n_routed_experts = 256;
        cfg.n_activated_experts = 8;
        cfg.dspark_n_routed_experts = 64;
        cfg.dspark_n_activated_experts = 4;
        cfg.dspark_block_size = 4;
        cfg.dspark_noise_token_id = 0;
        cfg.dspark_markov_rank = 512;
        cfg.dspark_target_layer_ids = {30, 60};
        cfg.hc_mult = 4;
        cfg.hc_sinkhorn_iters = 20;
        cfg.hc_eps = 1e-4f;
        cfg.norm_eps = 1e-6f;
        cfg.swiglu_limit = 7.0f;
        cfg.route_scale = 1.0f;
        cfg.window_size = 512;
        cfg.compress_ratios.assign(static_cast<std::size_t>(cfg.n_layers + 1), 0);
        cfg.index_n_heads = 64;
        cfg.index_head_dim = 128;
        cfg.index_topk = 2048;
        cfg.candidate_source_layer = 0;
        cfg.candidate_topk_blocks = 128;
        cfg.candidate_block_size = 16;
        cfg.rope_theta = 10000.0f;
        cfg.compress_rope_theta = 10000.0f;
        cfg.original_seq_len = 4096;
        cfg.rope_factor = 40.0f;
        cfg.beta_fast = 32.0f;
        cfg.beta_slow = 1.0f;
        cfg.engram_layer_ids = {1, 15};
        cfg.engram_num_embeddings = {131072, 131072};
        cfg.engram_max_ngram_size = 3;
        cfg.engram_n_heads = 8;
        cfg.engram_head_dim = 128;
        cfg.engram_pad_token_id = 0;
        cfg.engram_compressed_vocab_size = 129280;
        cfg.max_seq_len = 4096;
        return cfg;
    }

    static MoEModelConfig deepseek_v41_flash_1214() {
        MoEModelConfig cfg;
        cfg.vocab_size = 129280;
        cfg.hidden_size = 5120;
        cfg.moe_intermediate_size = 2304;
        cfg.n_layers = 40;
        cfg.n_mtp_layers = 3;
        cfg.n_heads = 64;
        cfg.head_dim = 512;
        cfg.qk_rope_head_dim = 64;
        cfg.q_lora_rank = 1280;
        cfg.o_lora_rank = 1024;
        cfg.o_groups = 8;
        cfg.n_routed_experts = 384;
        cfg.n_activated_experts = 6;
        cfg.dspark_n_routed_experts = 128;
        cfg.dspark_n_activated_experts = 3;
        cfg.dspark_block_size = 5;
        cfg.dspark_noise_token_id = 128799;
        cfg.dspark_markov_rank = 256;
        cfg.dspark_target_layer_ids = {37, 38, 39};
        cfg.hc_mult = 4;
        cfg.hc_sinkhorn_iters = 20;
        cfg.hc_eps = 1e-6f;
        cfg.norm_eps = 1e-20f;
        cfg.swiglu_limit = 10.0f;
        cfg.route_scale = 1.5f;
        cfg.window_size = 128;
        cfg.compress_ratios = {
            0, 0,
            2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            0, 0, 0
        };
        cfg.kv_source_layers = {2, 8, 14, 20};
        cfg.index_source_layers = {2, 8, 14, 20, 24, 28, 32, 36};
        cfg.index_n_heads = 32;
        cfg.index_head_dim = 128;
        cfg.index_topk = 512;
        cfg.candidate_source_layer = 20;
        cfg.candidate_topk_blocks = 2048;
        cfg.candidate_block_size = 8;
        cfg.rope_theta = 10000.0f;
        cfg.compress_rope_theta = 160000.0f;
        cfg.original_seq_len = 65536;
        cfg.rope_factor = 16.0f;
        cfg.beta_fast = 32.0f;
        cfg.beta_slow = 1.0f;
        cfg.engram_layer_ids = {1, 14};
        cfg.engram_num_embeddings = {384006168, 384016682};
        cfg.engram_max_ngram_size = 4;
        cfg.engram_vocab_size = 16000000;
        cfg.engram_n_heads = 8;
        cfg.engram_head_dim = 256;
        cfg.engram_pad_token_id = 2;
        cfg.engram_compressed_vocab_size = 99092;
        cfg.max_seq_len = 4096;
        cfg.v41_1214_exact = true;
        return cfg;
    }

    static MoEModelConfig from_json(const std::string& json_text) {
        MoEModelConfig cfg = deepseek_v41_flash_1214();
        // Minimal self-contained JSON parser supporting flat configs, nested text_config, and rope_scaling.
        const char* p = json_text.data();
        const char* end = p + json_text.size();

        auto skip_ws = [&]() {
            while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
        };
        auto parse_str = [&](std::string& out) -> bool {
            skip_ws();
            if (p >= end || *p != '"') return false;
            ++p;
            out.clear();
            while (p < end && *p != '"') {
                if (*p == '\\' && p + 1 < end) {
                    ++p;
                }
                out.push_back(*p++);
            }
            if (p >= end || *p != '"') return false;
            ++p;
            return true;
        };
        auto parse_num = [&](double& val) -> bool {
            skip_ws();
            if (p >= end) return false;
            char* next = nullptr;
            val = std::strtod(p, &next);
            if (next == p) return false;
            p = next;
            return true;
        };
        auto skip_val = [&](auto& self) -> void {
            skip_ws();
            if (p >= end) return;
            if (*p == '"') {
                std::string dummy;
                parse_str(dummy);
            } else if (*p == '{') {
                ++p;
                skip_ws();
                if (p < end && *p == '}') { ++p; return; }
                while (p < end) {
                    std::string k;
                    if (!parse_str(k)) break;
                    skip_ws();
                    if (p < end && *p == ':') ++p;
                    self(self);
                    skip_ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; break; }
                    break;
                }
            } else if (*p == '[') {
                ++p;
                skip_ws();
                if (p < end && *p == ']') { ++p; return; }
                while (p < end) {
                    self(self);
                    skip_ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == ']') { ++p; break; }
                    break;
                }
            } else {
                while (p < end && *p != ',' && *p != '}' && *p != ']' &&
                       !std::isspace(static_cast<unsigned char>(*p))) {
                    ++p;
                }
            }
        };
        auto parse_int_arr = [&](std::vector<int>& out) -> bool {
            skip_ws();
            if (p >= end || *p != '[') return false;
            ++p;
            out.clear();
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                double v = 0.0;
                if (!parse_num(v)) return false;
                out.push_back(static_cast<int>(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        };

        auto parse_object = [&](auto& self, bool is_rope_scaling) -> void {
            skip_ws();
            if (p >= end || *p != '{') return;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return; }

            std::string key;
            while (p < end) {
                if (!parse_str(key)) break;
                skip_ws();
                if (p >= end || *p != ':') break;
                ++p;
                skip_ws();

                auto set_int = [&](int& target) {
                    double v = 0.0;
                    if (parse_num(v)) target = static_cast<int>(v);
                };
                auto set_float = [&](float& target) {
                    double v = 0.0;
                    if (parse_num(v)) target = static_cast<float>(v);
                };

                if (is_rope_scaling) {
                    if (key == "factor") set_float(cfg.rope_factor);
                    else if (key == "original_max_position_embeddings") set_int(cfg.original_seq_len);
                    else if (key == "beta_fast") set_float(cfg.beta_fast);
                    else if (key == "beta_slow") set_float(cfg.beta_slow);
                    else skip_val(skip_val);
                } else if (key == "text_config") {
                    self(self, false);
                } else if (key == "rope_scaling") {
                    self(self, true);
                } else if (key == "vocab_size") set_int(cfg.vocab_size);
                else if (key == "hidden_size" || key == "dim") set_int(cfg.hidden_size);
                else if (key == "moe_intermediate_size" || key == "moe_inter_dim") set_int(cfg.moe_intermediate_size);
                else if (key == "n_layers" || key == "num_hidden_layers") set_int(cfg.n_layers);
                else if (key == "n_mtp_layers" || key == "num_nextn_predict_layers") set_int(cfg.n_mtp_layers);
                else if (key == "n_heads" || key == "num_attention_heads") set_int(cfg.n_heads);
                else if (key == "head_dim") set_int(cfg.head_dim);
                else if (key == "qk_rope_head_dim" || key == "rope_head_dim") set_int(cfg.qk_rope_head_dim);
                else if (key == "q_lora_rank") set_int(cfg.q_lora_rank);
                else if (key == "o_lora_rank") set_int(cfg.o_lora_rank);
                else if (key == "o_groups") set_int(cfg.o_groups);
                else if (key == "n_routed_experts") set_int(cfg.n_routed_experts);
                else if (key == "n_activated_experts" || key == "num_experts_per_tok") set_int(cfg.n_activated_experts);
                else if (key == "dspark_n_routed_experts") set_int(cfg.dspark_n_routed_experts);
                else if (key == "dspark_n_activated_experts" || key == "dspark_num_experts_per_tok") set_int(cfg.dspark_n_activated_experts);
                else if (key == "dspark_block_size") set_int(cfg.dspark_block_size);
                else if (key == "dspark_noise_token_id") set_int(cfg.dspark_noise_token_id);
                else if (key == "dspark_markov_rank") set_int(cfg.dspark_markov_rank);
                else if (key == "dspark_target_layer_ids") parse_int_arr(cfg.dspark_target_layer_ids);
                else if (key == "hc_mult") set_int(cfg.hc_mult);
                else if (key == "hc_sinkhorn_iters") set_int(cfg.hc_sinkhorn_iters);
                else if (key == "hc_eps") set_float(cfg.hc_eps);
                else if (key == "norm_eps" || key == "rms_norm_eps") set_float(cfg.norm_eps);
                else if (key == "swiglu_limit") set_float(cfg.swiglu_limit);
                else if (key == "route_scale" || key == "routed_scaling_factor") set_float(cfg.route_scale);
                else if (key == "window_size" || key == "sliding_window") set_int(cfg.window_size);
                else if (key == "compress_ratios") parse_int_arr(cfg.compress_ratios);
                else if (key == "kv_source_layers" || key == "kv_source_layer_ids") parse_int_arr(cfg.kv_source_layers);
                else if (key == "index_source_layers" || key == "index_source_layer_ids") parse_int_arr(cfg.index_source_layers);
                else if (key == "index_n_heads") set_int(cfg.index_n_heads);
                else if (key == "index_head_dim") set_int(cfg.index_head_dim);
                else if (key == "index_topk") set_int(cfg.index_topk);
                else if (key == "candidate_source_layer" || key == "candidate_source_layer_id") set_int(cfg.candidate_source_layer);
                else if (key == "candidate_topk_blocks") set_int(cfg.candidate_topk_blocks);
                else if (key == "candidate_block_size") set_int(cfg.candidate_block_size);
                else if (key == "rope_theta") set_float(cfg.rope_theta);
                else if (key == "compress_rope_theta") set_float(cfg.compress_rope_theta);
                else if (key == "original_seq_len") set_int(cfg.original_seq_len);
                else if (key == "rope_factor") set_float(cfg.rope_factor);
                else if (key == "beta_fast") set_float(cfg.beta_fast);
                else if (key == "beta_slow") set_float(cfg.beta_slow);
                else if (key == "engram_layer_ids") parse_int_arr(cfg.engram_layer_ids);
                else if (key == "engram_num_embeddings") parse_int_arr(cfg.engram_num_embeddings);
                else if (key == "engram_max_ngram_size") set_int(cfg.engram_max_ngram_size);
                else if (key == "engram_vocab_size") set_int(cfg.engram_vocab_size);
                else if (key == "engram_n_heads") set_int(cfg.engram_n_heads);
                else if (key == "engram_head_dim") set_int(cfg.engram_head_dim);
                else if (key == "engram_pad_token_id" || key == "engram_pad_id") set_int(cfg.engram_pad_token_id);
                else if (key == "engram_compressed_vocab_size") set_int(cfg.engram_compressed_vocab_size);
                else if (key == "max_seq_len") set_int(cfg.max_seq_len);
                else skip_val(skip_val);

                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                break;
            }
        };

        skip_ws();
        if (p >= end || *p != '{') {
            throw std::runtime_error("MoEModelConfig::from_json: expected '{'");
        }
        parse_object(parse_object, false);
        return cfg;
    }
};

struct ForwardState {
    struct LayerKVState {
        // Sliding-window KV ring buffer: [window_size, head_dim]
        std::vector<float> window_kv;
        // Compressed KV cache: [max_compressed_len, head_dim]
        std::vector<float> comp_kv;
        // Compressor partial block accumulators
        std::vector<float> comp_kv_state;     // [head_dim]
        std::vector<float> comp_score_state;  // [1] or [compress_ratio]
        int comp_partial_count = 0;
        int comp_len = 0;
        int comp_ratio = 0;
        // Indexer K cache: [max_seq_len, index_head_dim]
        std::vector<float> index_k_cache;
    };

    int max_seq_len = 0;
    int seq_pos = 0;
    int dspark_pos = 0;

    std::vector<LayerKVState> layers;
    // DSpark MTP sliding-window KV ring buffers: [n_mtp_layers][window_size, head_dim]
    std::vector<std::vector<float>> dspark_window_kv;
    // Engram compressed token history: [max_seq_len]
    std::vector<int32_t> engram_token_history;

    void init(const MoEModelConfig& cfg, int max_seq = -1) {
        max_seq_len = (max_seq > 0) ? max_seq : cfg.max_seq_len;
        seq_pos = 0;
        dspark_pos = 0;
        layers.resize(static_cast<std::size_t>(cfg.n_layers));
        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& lk = layers[static_cast<std::size_t>(l)];
            lk.window_kv.assign(
                static_cast<std::size_t>(cfg.window_size) * static_cast<std::size_t>(cfg.head_dim), 0.0f);
            const int cr = (l < static_cast<int>(cfg.compress_ratios.size())) ? cfg.compress_ratios[l] : 0;
            const int max_comp = (cr > 0) ? ((max_seq_len + cr - 1) / cr + 1) : 0;
            lk.comp_kv.assign(
                static_cast<std::size_t>(max_comp) * static_cast<std::size_t>(cfg.head_dim), 0.0f);
            lk.comp_kv_state.assign(
                static_cast<std::size_t>(std::max(1, cr)) * static_cast<std::size_t>(cfg.head_dim), 0.0f);
            lk.comp_score_state.assign(
                static_cast<std::size_t>(std::max(1, cr)) * static_cast<std::size_t>(cfg.head_dim), 0.0f);
            lk.comp_partial_count = 0;
            lk.comp_len = 0;
            lk.comp_ratio = cr;
            lk.index_k_cache.assign(
                static_cast<std::size_t>(max_seq_len) * static_cast<std::size_t>(cfg.index_head_dim), 0.0f);
        }
        dspark_window_kv.resize(static_cast<std::size_t>(std::max(1, cfg.n_mtp_layers)));
        for (auto& dkv : dspark_window_kv) {
            dkv.assign(static_cast<std::size_t>(cfg.window_size) * static_cast<std::size_t>(cfg.head_dim), 0.0f);
        }
        engram_token_history.clear();
        engram_token_history.reserve(static_cast<std::size_t>(max_seq_len));
    }

    void reset() {
        seq_pos = 0;
        dspark_pos = 0;
        for (auto& lk : layers) {
            std::fill(lk.window_kv.begin(), lk.window_kv.end(), 0.0f);
            std::fill(lk.comp_kv.begin(), lk.comp_kv.end(), 0.0f);
            std::fill(lk.comp_kv_state.begin(), lk.comp_kv_state.end(), 0.0f);
            std::fill(lk.comp_score_state.begin(), lk.comp_score_state.end(), 0.0f);
            lk.comp_partial_count = 0;
            lk.comp_len = 0;
            std::fill(lk.index_k_cache.begin(), lk.index_k_cache.end(), 0.0f);
        }
        for (auto& dkv : dspark_window_kv) {
            std::fill(dkv.begin(), dkv.end(), 0.0f);
        }
        engram_token_history.clear();
    }

    void rewind(int p0) {
        if (p0 < 0) p0 = 0;
        if (p0 < seq_pos) {
            seq_pos = p0;
        }
        if (p0 < dspark_pos) {
            dspark_pos = p0;
        }
        if (static_cast<int>(engram_token_history.size()) > p0) {
            engram_token_history.resize(static_cast<std::size_t>(p0));
        }
        // Reset partial compressor state and trim comp_len to match rewound position.
        for (auto& lk : layers) {
            lk.comp_partial_count = 0;
            lk.comp_len = (lk.comp_ratio > 0) ? (p0 / lk.comp_ratio) : 0;
            std::fill(lk.comp_kv_state.begin(), lk.comp_kv_state.end(), 0.0f);
            std::fill(lk.comp_score_state.begin(), lk.comp_score_state.end(), 0.0f);
        }
    }

    void copy_from(const ForwardState& src) {
        max_seq_len = src.max_seq_len;
        seq_pos = src.seq_pos;
        dspark_pos = src.dspark_pos;
        layers = src.layers;
        dspark_window_kv = src.dspark_window_kv;
        engram_token_history = src.engram_token_history;
    }
};

class MoEModel {
public:
    virtual ~MoEModel() = default;

    virtual const MoEModelConfig& config() const = 0;

    virtual void forward_tokens(ForwardState& state,
                                const int32_t* token_ids,
                                int seqlen,
                                int start_pos,
                                ExecMode mode,
                                gpu::StreamKind stream,
                                std::vector<float>& out_logits,
                                std::vector<float>* out_main_hidden = nullptr) = 0;

    virtual void seed_draft_kv(ForwardState& state,
                               const float* main_hidden,
                               int seqlen,
                               int start_pos,
                               gpu::StreamKind stream) {
        (void)state; (void)main_hidden; (void)seqlen; (void)start_pos; (void)stream;
    }

    virtual void forward_draft(ForwardState& state,
                               int32_t anchor_token,
                               const float* main_hidden,
                               int start_pos,
                               ExecMode mode,
                               gpu::StreamKind stream,
                               std::vector<int32_t>& out_tokens,
                               std::vector<float>& out_conf) = 0;
};

}  // namespace promethevs::model
