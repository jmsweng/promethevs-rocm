#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "formats/plane_format.hpp"
#include "formats/safetensors.hpp"
#include "gpu/backend.hpp"
#include "model/moe_traits.hpp"
#include "storage/expert_cache.hpp"
#include "storage/uring_io.hpp"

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
        int n_hash_cols = 1;
        std::vector<uint8_t> table_q;  // owned copy for synthetic/tiny models
        std::vector<float> table_s;    // owned copy for synthetic/tiny models
        const uint8_t* table_q_ptr = nullptr;     // zero-copy mmap ptr for real 1214
        const uint8_t* table_s_u8_ptr = nullptr;  // zero-copy mmap F8_E8M0 ptr for real 1214
        LinearFP8 wkv;                 // [2*D, emb_dim] legacy OR [(hc_mult+1)*D, n_hash_cols*head_dim] 1214
        std::vector<float> q_w;        // [D] legacy OR [hc_mult * D] 1214
        std::vector<float> k_w;        // [D] legacy OR [hc_mult * D] 1214
        std::vector<uint64_t> hash_multipliers;
        std::vector<int64_t> primes;   // [n_hash_cols] for 1214
        std::vector<int64_t> offsets;  // [n_hash_cols] for 1214
    };

    struct EngramMeta {
        bool loaded = false;
        uint32_t vocab_size = 0;
        uint32_t compressed_vocab_size = 0;
        uint32_t pad_compressed_id = 0;
        uint32_t n_engram_layers = 0;
        uint32_t max_ngram_size = 0;
        uint32_t n_heads = 0;
        std::vector<int32_t> token_map;
    };

    struct PlaneIndexLoc {
        int fd = -1;
        uint64_t offset = 0;
        uint64_t w1_bytes = 0;
        uint64_t w2_bytes = 0;
        uint64_t w3_bytes = 0;
    };

    struct PlaneStore {
        int fd = -1;
        std::vector<int> fds;
        std::unique_ptr<storage::UringReader> reader;
        std::unordered_map<uint32_t, PlaneIndexLoc> index;
        hv41pl::Codebook cb = hv41pl::default_codebook();
        std::unique_ptr<hv41pl::Tables> tables;
        ~PlaneStore();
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
        std::vector<float> kv_norm;    // [head_dim] (optional, used in 1214)
        std::vector<float> attn_sink;  // [n_heads] (optional)
        LinearFP8 wo_a;                // [wo_a_out, (n_heads/o_groups)*head_dim]
        LinearFP8 wo_b;                // [D, wo_a_out]

        // Optional Compressor & Indexer
        bool has_compressor = false;
        LinearFP8 comp_proj;           // [head_dim, D] (1214 wkv) or [head_dim, head_dim]
        LinearFP8 comp_wgate;          // [head_dim, D] (1214 wgate for cr > 1)
        std::vector<float> comp_norm;  // [head_dim] (1214 compressor.norm.weight)
        std::vector<float> comp_score; // [head_dim] (legacy)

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
        std::vector<float> attn_hc_mix;
        std::vector<float> attn_hc_scale;
        std::vector<float> attn_hc_base;
        std::vector<float> ffn_hc_mix;
        std::vector<float> ffn_hc_scale;
        std::vector<float> ffn_hc_base;

        std::vector<float> attn_norm;  // [D]
        LinearFP8 wq_a;
        std::vector<float> q_norm;
        LinearFP8 wq_b;
        LinearFP8 wkv;
        std::vector<float> kv_norm;
        std::vector<float> attn_sink;
        LinearFP8 wo_a;
        LinearFP8 wo_b;

        std::vector<float> ffn_norm;
        std::vector<float> gate_w;     // [dspark_n_routed_experts, D]
        std::vector<float> gate_bias;  // [dspark_n_routed_experts]
        std::vector<FP4Expert> routed_fp4;
        LinearFP8 shared_w1;
        LinearFP8 shared_w2;
        LinearFP8 shared_w3;

        // 1214 DSpark specific (mtp.0: main_proj/main_norm; mtp.last: norm/markov_head/confidence_head)
        LinearFP8 main_proj;             // [D, D * num_target_layers]
        std::vector<float> main_norm;    // [D]
        std::vector<float> norm;         // [D]
        std::vector<float> markov_embed; // [vocab_size, dspark_markov_rank]
        std::vector<float> markov_head;  // [vocab_size, dspark_markov_rank]
        std::vector<float> conf_proj;    // [D + dspark_markov_rank]

        // Legacy synthetic/1017 DSpark fields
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

    bool attach_plane_store(const std::string& pl_pack_path,
                            const std::string& pl_idx_path = "",
                            const std::string& cb_path = "",
                            std::string* err = nullptr);

    bool load_engram_meta(const std::string& path, std::string* err = nullptr);

    void set_b2_section_sizes(std::size_t w1_bytes,
                              std::size_t w2_bytes,
                              std::size_t w3_bytes);

    void set_expert_cache(storage::ExpertCache* cache) { cache_ = cache; }

    void attach_b2_expert(int layer, int expert,
                          std::vector<uint8_t> b2_w1,
                          std::vector<uint8_t> b2_w2,
                          std::vector<uint8_t> b2_w3);

    void set_expert_skip(float threshold) { expert_skip_threshold_ = threshold; }
    void set_has_mtp_b2(bool v) { has_mtp_b2_ = v; }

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

    void seed_draft_kv(ForwardState& state,
                       const float* main_hidden,
                       int seqlen,
                       int start_pos,
                       gpu::StreamKind stream) override;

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

    bool resolve_fp4_expert_from_index(int layer, int expert,
                                       const uint8_t*& w1_c, const uint8_t*& w1_s,
                                       const uint8_t*& w2_c, const uint8_t*& w2_s,
                                       const uint8_t*& w3_c, const uint8_t*& w3_s) const;

    bool restore_fp4_from_plane(int layer, int expert,
                                const uint8_t* b2_rec,
                                std::vector<uint8_t>& c1, std::vector<uint8_t>& s1,
                                std::vector<uint8_t>& c2, std::vector<uint8_t>& s2,
                                std::vector<uint8_t>& c3, std::vector<uint8_t>& s3) const;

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
    std::unique_ptr<promethevs::fmt::SafetensorsIndex> st_index_;
    std::unique_ptr<PlaneStore> plane_store_;
    std::size_t b2_w1_bytes_ = 0;
    std::size_t b2_w2_bytes_ = 0;
    std::size_t b2_w3_bytes_ = 0;
    EngramMeta engram_meta_;
    float expert_skip_threshold_ = 0.0f;
    bool has_mtp_b2_ = false;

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
