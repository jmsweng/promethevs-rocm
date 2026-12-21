#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>

#include "gpu/backend.hpp"

namespace promethevs::gpu {

class HipBackend final : public ComputeBackend {
public:
    explicit HipBackend(int device_id = 0);
    ~HipBackend() override;

    HipBackend(const HipBackend&) = delete;
    HipBackend& operator=(const HipBackend&) = delete;

    const char* name() const override { return "HipBackend"; }

    int device_id() const { return device_id_; }
    const std::string& device_name() const { return device_name_; }
    const std::string& gcn_arch_name() const { return gcn_arch_; }
    std::size_t free_vram_bytes() const;
    std::size_t total_vram_bytes() const { return total_vram_; }

    void* alloc_device(std::size_t bytes) override;
    void free_device(void* ptr) override;
    void copy_h2d(void* dst, const void* src, std::size_t bytes,
                  StreamKind stream = StreamKind::Copy) override;
    void copy_d2h(void* dst, const void* src, std::size_t bytes,
                  StreamKind stream = StreamKind::Copy) override;
    void sync_stream(StreamKind stream) override;
    void sync_all() override;

    void act_quant_fp8(const float* x, int M, int K,
                       uint8_t* q_out, float* s_out) override;

    void fp4_act_quant_inplace(float* x, int M, int K,
                               int block_size, bool e4m3_scale) override;

    void linear_fp8(const uint8_t* a_q, const float* a_s,
                    const uint8_t* w_q, const float* w_s,
                    int M, int N, int K, float* out,
                    StreamKind stream = StreamKind::Lane0) override;

    void linear_fp8_f32(const float* x,
                        const uint8_t* w_q, const float* w_s,
                        int M, int N, int K, float* out,
                        StreamKind stream = StreamKind::Lane0) override;

    void grouped_wo_a_fp8_f32(const float* x,
                              const uint8_t* w_q, const float* w_s,
                              int M, int G, int out_g, int in_g, float* out,
                              StreamKind stream = StreamKind::Lane0) override;

    void linear_f32(const float* x, const float* w,
                    int M, int N, int K, float* out,
                    StreamKind stream = StreamKind::Lane0) override;

    void expert_b2_swiglu_batch(const B2ExpertTask* tasks, int n_tasks,
                                int M_tot, int D, int FF, float swiglu_limit,
                                float* out_accum,
                                StreamKind stream = StreamKind::Lane0) override;

    void set_plv1_lut(const uint8_t* lut_1365x16, std::size_t bytes) override;

    bool expert_b2_plv1_swiglu_batch(const B2Plv1ExpertTask* tasks, int n_tasks,
                                     int M_tot, int D, int FF, float swiglu_limit,
                                     float* out_accum,
                                     StreamKind stream = StreamKind::Correction) override;

    bool expert_fp4_swiglu_batch(const Fp4ExpertTask* tasks, int n_tasks,
                                 int M_tot, int D, int FF, float swiglu_limit,
                                 float* out_accum,
                                 StreamKind stream = StreamKind::Correction) override;

    // Direct GPU plv1 restore helper for unit/parity testing.
    bool restore_plv1_matrix_gpu(const uint8_t* b2sec, std::size_t b2_bytes,
                                 const uint8_t* plsec, std::size_t pl_bytes,
                                 uint32_t N, uint32_t K,
                                 uint8_t* out_codes, uint8_t* out_scales,
                                 StreamKind stream = StreamKind::Correction);

    void shared_expert_fp8_swiglu(const float* x, int M, int D, int FF,
                                  const uint8_t* w1_q, const float* w1_s,
                                  const uint8_t* w2_q, const float* w2_s,
                                  const uint8_t* w3_q, const float* w3_s,
                                  float swiglu_limit, float* out,
                                  StreamKind stream = StreamKind::Lane0) override;

    void attn_out_proj_fp8(const float* attn_out, int M, int G, int out_g, int in_g, int D,
                           const uint8_t* woa_q, const float* woa_s,
                           const uint8_t* wob_q, const float* wob_s,
                           float* out, StreamKind stream = StreamKind::Lane0) override;

    bool attn_qkv_rope_1214_fp8(const float* h_in, const float* attn_norm,
                                const uint8_t* wqa_q, const float* wqa_s, int q_lora_rank,
                                const float* q_norm,
                                const uint8_t* wqb_q, const float* wqb_s, int H, int HD,
                                const uint8_t* wkv_q, const float* wkv_s,
                                const float* kv_norm,
                                const float* cos_tbl, const float* sin_tbl, int RD,
                                int M, int D, float eps,
                                float* out_kv_new, float* out_norm_opt,
                                StreamKind stream = StreamKind::Lane0) override;

    bool sparse_attn_rope_out_proj_1214_fp8(const float* kv, const float* attn_sink,
                                            const int32_t* topk_idxs,
                                            int M, int H, int HD, int S, int topk,
                                            float softmax_scale,
                                            const float* cos_tbl, const float* sin_tbl, int RD,
                                            int G, int out_g, int in_g, int D,
                                            const uint8_t* woa_q, const float* woa_s,
                                            const uint8_t* wob_q, const float* wob_s,
                                            float* out, StreamKind stream = StreamKind::Lane0) override;

    bool linear_fp8_wmma(const uint8_t* a_q, const float* a_s,
                         const uint8_t* w_q, const float* w_s,
                         int M, int N, int K, float* out,
                         StreamKind stream = StreamKind::Lane0);

    void expert_fp4_swiglu(const float* x, int M, int D, int FF,
                           const uint8_t* w1_c, const uint8_t* w1_s,
                           const uint8_t* w2_c, const uint8_t* w2_s,
                           const uint8_t* w3_c, const uint8_t* w3_s,
                           const float* route_w, float swiglu_limit,
                           float* out,
                           StreamKind stream = StreamKind::Correction) override;

    bool has_fp4_cached(uint64_t cache_key) const override;

    void expert_fp4_swiglu_keyed(uint64_t cache_key,
                                 const float* x, int M, int D, int FF,
                                 const uint8_t* w1_c, const uint8_t* w1_s,
                                 const uint8_t* w2_c, const uint8_t* w2_s,
                                 const uint8_t* w3_c, const uint8_t* w3_s,
                                 const float* route_w, float swiglu_limit,
                                 float* out,
                                 StreamKind stream = StreamKind::Correction) override;

    void expert_b2_swiglu(const float* x, int M, int D, int FF,
                          const uint8_t* b2_w1, const uint8_t* b2_w2,
                          const uint8_t* b2_w3, const float* route_w,
                          float swiglu_limit, float* out,
                          StreamKind stream = StreamKind::Lane0) override;

    void sparse_attn(const float* q, const float* kv,
                     const float* attn_sink, const int32_t* topk_idxs,
                     int B, int M, int H, int D, int S, int topk,
                     float softmax_scale, float* out,
                     StreamKind stream = StreamKind::Lane0) override;

    void hc_split_sinkhorn(const float* mixes, const float* hc_scale,
                           const float* hc_base, int N_tok, int hc_mult,
                           int iters, float eps,
                           float* pre_out, float* post_out, float* comb_out,
                           StreamKind stream = StreamKind::Lane0) override;

    void rmsnorm(const float* x, const float* w, int M, int D,
                 float eps, float* out,
                 StreamKind stream = StreamKind::Lane0) override;

    void yarn_rope(float* x, const float* freqs_cos, const float* freqs_sin,
                   int B, int S, int H, int rd, int stride_d, bool inverse,
                   StreamKind stream = StreamKind::Lane0) override;

    void moe_gate_topk(const float* logits, const float* bias,
                       int M, int E, int topk, float route_scale,
                       float* weights_out, int32_t* idx_out,
                       StreamKind stream = StreamKind::Lane0) override;

    void engram_fuse(float* h, const float* key, const float* value,
                     const float* q_w, const float* k_w,
                     int N_tok, int hc_mult, int D, float eps,
                     StreamKind stream = StreamKind::Lane0) override;

private:
    struct ScratchBuf {
        void* ptr = nullptr;
        std::size_t cap = 0;
        void* ensure(std::size_t bytes);
        void release();
    };

    struct PinnedBuf {
        void* ptr = nullptr;
        std::size_t cap = 0;
        void* ensure(std::size_t bytes);
        void release();
    };

    struct StreamScratch {
        std::mutex mu;
        std::array<ScratchBuf, 14> bufs{};
        ScratchBuf q_resident{};
        PinnedBuf pinned_h2d{};
        PinnedBuf pinned_d2h{};
    };

    struct DenseVramEntry {
        void* d_wq = nullptr;
        void* d_ws = nullptr;
        std::size_t wq_bytes = 0;
        std::size_t ws_bytes = 0;
        uint64_t sig = 0;
    };

    struct B2VramEntry {
        uint64_t key = 0;
        void* d_mem = nullptr;
        std::size_t s1 = 0;
        std::size_t s2 = 0;
        std::size_t total_bytes = 0;
    };

    struct DenseF32Entry {
        void* d_w = nullptr;
        std::size_t bytes = 0;
        uint64_t sig = 0;
        bool is_bf16 = false;
    };

    bool get_or_upload_dense(const uint8_t* w_q, std::size_t wq_bytes,
                             const float* w_s, std::size_t ws_bytes,
                             void* hip_stream,
                             const uint8_t*& out_dq, const float*& out_ds);

    bool get_or_upload_f32(const float* w, int N, int K, void* hip_stream,
                           const void*& out_dw, bool& out_is_bf16);

    struct Fp4VramEntry {
        uint64_t key = 0;
        void* d_mem = nullptr;
        std::size_t total_bytes = 0;
        uint64_t sig = 0;
    };

    bool get_or_upload_fp4(uint64_t cache_key,
                           const uint8_t* w1_c, const uint8_t* w1_s,
                           const uint8_t* w2_c, const uint8_t* w2_s,
                           const uint8_t* w3_c, const uint8_t* w3_s,
                           std::size_t w1c_b, std::size_t w1s_b,
                           std::size_t w2c_b, std::size_t w2s_b,
                           void* hip_stream,
                           const uint8_t*& out_w1c, const uint8_t*& out_w1s,
                           const uint8_t*& out_w2c, const uint8_t*& out_w2s,
                           const uint8_t*& out_w3c, const uint8_t*& out_w3s);

    bool get_or_upload_b2(const uint8_t* b2_w1, const uint8_t* b2_w2, const uint8_t* b2_w3,
                          std::size_t s1, std::size_t s2, void* hip_stream,
                          const uint8_t*& out_dw1, const uint8_t*& out_dw2, const uint8_t*& out_dw3,
                          uint8_t* pinned_slot = nullptr);

    int device_id_ = 0;
    std::string device_name_;
    std::string gcn_arch_;
    std::size_t total_vram_ = 0;
    std::array<void*, static_cast<std::size_t>(StreamKind::Count)> streams_{};
    std::array<StreamScratch, static_cast<std::size_t>(StreamKind::Count)> scratch_{};

    std::mutex dense_mu_;
    std::unordered_map<const void*, DenseVramEntry> dense_cache_;
    std::unordered_map<const void*, DenseF32Entry> dense_f32_cache_;
    std::size_t dense_used_bytes_ = 0;
    std::size_t dense_budget_bytes_ = 0;

    struct B2StreamSlot {
        void* d_mem = nullptr;
        std::size_t bytes = 0;
    };

    std::mutex b2_mu_;
    std::list<B2VramEntry> b2_lru_;
    std::unordered_map<uint64_t, std::list<B2VramEntry>::iterator> b2_map_;
    std::unordered_map<uint64_t, uint16_t> b2_seen_counts_;
    std::array<B2StreamSlot, 8> b2_stream_ring_{};
    std::size_t b2_stream_cursor_ = 0;
    std::size_t b2_used_bytes_ = 0;
    std::size_t b2_budget_bytes_ = 0;

    mutable std::mutex fp4_mu_;
    std::list<Fp4VramEntry> fp4_lru_;
    std::unordered_map<uint64_t, std::list<Fp4VramEntry>::iterator> fp4_map_;
    std::size_t fp4_used_bytes_ = 0;
    std::size_t fp4_budget_bytes_ = 0;

    void* d_plv1_lut_ = nullptr;
    std::size_t plv1_lut_bytes_ = 0;
};

}  // namespace promethevs::gpu
