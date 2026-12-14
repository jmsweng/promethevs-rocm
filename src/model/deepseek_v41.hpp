#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu/backend.hpp"
#include "model/moe_traits.hpp"
#include "storage/expert_cache.hpp"

namespace promethevs::model {

class DeepSeekV41Model final : public MoEModel {
public:
    struct LinearFP8 {
        int N = 0;
        int K = 0;
        std::vector<uint8_t> w_q;   // [N, K] E4M3
        std::vector<float> w_s;     // [ceil(N/32), K/32]
        std::vector<float> f32;     // optional fallback if unquantized

        bool empty() const { return w_q.empty() && f32.empty(); }
    };

    struct FP4Expert {
        std::vector<uint8_t> w1_c;
        std::vector<uint8_t> w1_s;
        std::vector<uint8_t> w2_c;
        std::vector<uint8_t> w2_s;
        std::vector<uint8_t> w3_c;
        std::vector<uint8_t> w3_s;

        bool empty() const { return w1_c.empty() || w2_c.empty() || w3_c.empty(); }
    };

    struct B2Expert {
        std::vector<uint8_t> w1;
        std::vector<uint8_t> w2;
        std::vector<uint8_t> w3;
        bool attached = false;
    };

    struct EngramWeights {
        int layer_id = -1;
        int num_embeddings = 0;
        int emb_dim = 0;
        std::vector<uint8_t> table_q;  // [num_embeddings, emb_dim] E4M3
        std::vector<float> table_s;    // [num_embeddings, emb_dim / 32]
        LinearFP8 wkv;                 // [2 * hidden_size, emb_dim]
        std::vector<float> q_w;        // [hidden_size]
        std::vector<float> k_w;        // [hidden_size]
        std::vector<uint64_t> hash_multipliers;
    };

    struct LayerWeights {
        // Hyper-Connections (attention + ffn)
        std::vector<float> attn_hc_mix;    // [2*hc_mult + hc_mult^2, hc_mult * D]
        std::vector<float> attn_hc_scale;  // [3]
        std::vector<float> attn_hc_base;   // [2*hc_mult + hc_mult^2]

        std::vector<float> ffn_hc_mix;     // [2*hc_mult + hc_mult^2, hc_mult * D]
        std::vector<float> ffn_hc_scale;   // [3]
        std::vector<float> ffn_hc_base;    // [2*hc_mult + hc_mult^2]

        // Attention
        std::vector<float> attn_norm;  // [D]
        LinearFP8 wq_a;                // [q_lora_rank, D]
        std::vector<float> q_norm;     // [q_lora_rank]
        LinearFP8 wq_b;                // [n_heads * head_dim, q_lora_rank]
        LinearFP8 wkv;                 // [head_dim, D]
        std::vector<float> attn_sink;  // [n_heads] (optional)
        LinearFP8 wo_a;                // [o_groups * (o_lora_rank/o_groups), (n_heads/o_groups)*head_dim]
        LinearFP8 wo_b;                // [D, o_lora_rank]

        // Optional Compressor & Indexer
        bool has_compressor = false;
        LinearFP8 comp_proj;           // [head_dim, head_dim]
        std::vector<float> comp_score; // [head_dim]

        bool has_indexer = false;
        LinearFP8 idx_wq;              // [index_n_heads * index_head_dim, D]
        LinearFP8 idx_wk;              // [index_head_dim, D]

        // MoE
        std::vector<float> ffn_norm;   // [D]
        std::vector<float> gate_w;     // [n_routed_experts, D]
        std::vector<float> gate_bias;  // [n_routed_experts]
        std::vector<FP4Expert> routed_fp4;
        std::vector<B2Expert> routed_b2;
        LinearFP8 shared_w1;           // [FF, D]
        LinearFP8 shared_w2;           // [D, FF]
        LinearFP8 shared_w3;           // [FF, D]
    };

    struct DSparkWeights {
        std::vector<float> attn_norm;  // [D]
        LinearFP8 wq_a;
        std::vector<float> q_norm;
        LinearFP8 wq_b;
        LinearFP8 wkv;
        LinearFP8 wo_a;
        LinearFP8 wo_b;

        std::vector<float> ffn_norm;
        std::vector<float> gate_w;     // [dspark_n_routed_experts, D]
        std::vector<float> gate_bias;  // [dspark_n_routed_experts]
        std::vector<FP4Expert> routed_fp4;
        LinearFP8 shared_w1;
        LinearFP8 shared_w2;
        LinearFP8 shared_w3;

        std::vector<float> hidden_proj;  // [D, D * num_target_layers]
        std::vector<float> markov_u;     // [dspark_markov_rank, D]
        std::vector<float> markov_v;     // [vocab_size, dspark_markov_rank]
        std::vector<float> conf_w;       // [D]
        float conf_b = 0.0f;
    };

    DeepSeekV41Model(MoEModelConfig cfg,
                     gpu::ComputeBackend* backend,
                     storage::ExpertCache* cache = nullptr);
    ~DeepSeekV41Model() override = default;

    const MoEModelConfig& config() const override { return cfg_; }

    bool load_from_safetensors(const std::string& model_dirs,
                               std::string* err = nullptr);

    void attach_b2_expert(int layer, int expert,
                          std::vector<uint8_t> b2_w1,
                          std::vector<uint8_t> b2_w2,
                          std::vector<uint8_t> b2_w3);

    void set_expert_skip(float threshold) { expert_skip_threshold_ = threshold; }

    void init_engram_hash(uint64_t seed = 0x517cc1b727220a95ULL);

    // Deterministic synthetic weights for unit/parity tests without disk checkpoints.
    void init_synthetic_weights(uint64_t seed = 42);

    void forward_tokens(ForwardState& state,
                        const int32_t* token_ids,
                        int seqlen,
                        int start_pos,
                        ExecMode mode,
                        gpu::StreamKind stream,
                        std::vector<float>& out_logits,
                        std::vector<float>* out_main_hidden = nullptr) override;

    void forward_draft(ForwardState& state,
                       int32_t anchor_token,
                       const float* main_hidden,
                       int start_pos,
                       ExecMode mode,
                       gpu::StreamKind stream,
                       std::vector<int32_t>& out_tokens,
                       std::vector<float>& out_conf) override;

private:
    void precompute_yarn_rope();

    void run_linear(const LinearFP8& w, const float* x, int M, float* out,
                    gpu::StreamKind stream) const;

    void run_grouped_wo_a(const LinearFP8& wo_a, const float* x, int M, float* out,
                          gpu::StreamKind stream) const;

    void run_engram(int engram_idx, const ForwardState& state,
                    const int32_t* token_ids, int seqlen, int start_pos,
                    float* h, gpu::StreamKind stream) const;

    void run_hc_pre(const std::vector<float>& mix_w,
                    const std::vector<float>& scale,
                    const std::vector<float>& base,
                    const float* h, int N_tok,
                    std::vector<float>& pre_out,
                    std::vector<float>& post_out,
                    std::vector<float>& comb_out,
                    std::vector<float>& h_in,
                    gpu::StreamKind stream) const;

    static void apply_hc_post(const float* comb, const float* post,
                              const float* sub_out, float* h,
                              int N_tok, int hc_mult, int D);

    MoEModelConfig cfg_;
    gpu::ComputeBackend* backend_ = nullptr;
    storage::ExpertCache* cache_ = nullptr;
    float expert_skip_threshold_ = 0.0f;

    // Precomputed RoPE tables: [max_seq_len, qk_rope_head_dim / 2]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
    std::vector<float> comp_rope_cos_;
    std::vector<float> comp_rope_sin_;

    // Weights
    std::vector<float> embed_weight_;   // [vocab_size, D]
    std::vector<float> norm_weight_;    // [D]
    LinearFP8 head_weight_;             // [vocab_size, D]

    std::vector<LayerWeights> layers_;
    std::vector<EngramWeights> engrams_;
    std::unordered_map<int, int> engram_layer_map_;
    std::vector<DSparkWeights> mtp_layers_;
};

}  // namespace promethevs::model
