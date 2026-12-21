#pragma once

#include "gpu/backend.hpp"

namespace promethevs::gpu {

class CpuRefBackend final : public ComputeBackend {
public:
    explicit CpuRefBackend(bool use_avx2 = false) : use_avx2_(use_avx2) {}
    ~CpuRefBackend() override = default;

    const char* name() const override {
        return use_avx2_ ? "CpuRefBackend(AVX2)" : "CpuRefBackend(Scalar-E1)";
    }

    bool use_avx2() const { return use_avx2_; }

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

    void expert_fp4_swiglu(const float* x, int M, int D, int FF,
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
    bool use_avx2_;
};

}  // namespace promethevs::gpu
