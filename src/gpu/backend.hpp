#pragma once

#include <cstddef>
#include <cstdint>

namespace promethevs::gpu {

enum class StreamKind : int {
    Lane0 = 0,
    Lane1,
    Lane2,
    Lane3,
    Lane4,
    Draft,
    Correction,
    Copy,
    Count
};

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    virtual const char* name() const = 0;

    // Device memory & stream helpers (no-op on host backends, implemented by HipBackend).
    virtual void* alloc_device(std::size_t bytes) {
        (void)bytes;
        return nullptr;
    }
    virtual void free_device(void* ptr) { (void)ptr; }
    virtual void copy_h2d(void* dst, const void* src, std::size_t bytes,
                          StreamKind stream = StreamKind::Copy) {
        (void)dst; (void)src; (void)bytes; (void)stream;
    }
    virtual void copy_d2h(void* dst, const void* src, std::size_t bytes,
                          StreamKind stream = StreamKind::Copy) {
        (void)dst; (void)src; (void)bytes; (void)stream;
    }
    virtual void sync_stream(StreamKind stream) { (void)stream; }
    virtual void sync_all() {}

    // Quantization
    virtual void act_quant_fp8(const float* x, int M, int K,
                               uint8_t* q_out, float* s_out) = 0;

    virtual void fp4_act_quant_inplace(float* x, int M, int K,
                                       int block_size, bool e4m3_scale) = 0;

    // Linear & Experts
    virtual void linear_fp8(const uint8_t* a_q, const float* a_s,
                            const uint8_t* w_q, const float* w_s,
                            int M, int N, int K, float* out,
                            StreamKind stream = StreamKind::Lane0) = 0;

    // Fused act_quant_fp8 + linear_fp8 directly from FP32 activations (default delegates).
    virtual void linear_fp8_f32(const float* x,
                                const uint8_t* w_q, const float* w_s,
                                int M, int N, int K, float* out,
                                StreamKind stream = StreamKind::Lane0) {
        (void)x; (void)w_q; (void)w_s; (void)M; (void)N; (void)K; (void)out; (void)stream;
    }

    // Fused grouped wo_a FP8 projection across G groups: x[M, G*in_g] @ w[G*out_g, in_g]^T -> out[M, G*out_g].
    virtual void grouped_wo_a_fp8_f32(const float* x,
                                      const uint8_t* w_q, const float* w_s,
                                      int M, int G, int out_g, int in_g, float* out,
                                      StreamKind stream = StreamKind::Lane0) {
        (void)x; (void)w_q; (void)w_s; (void)M; (void)G; (void)out_g; (void)in_g; (void)out; (void)stream;
    }

    // Dense FP32 linear projection: out[M, N] = x[M, K] @ w[N, K]^T (for lm_head, gate, hc_mixes).
    virtual void linear_f32(const float* x, const float* w,
                            int M, int N, int K, float* out,
                            StreamKind stream = StreamKind::Lane0) {
        (void)x; (void)w; (void)M; (void)N; (void)K; (void)out; (void)stream;
    }

    // Batched multi-expert b2 SwiGLU: accumulates K_exp experts directly into out[M_tot, D].
    struct B2ExpertTask {
        const uint8_t* b2_w1 = nullptr;
        const uint8_t* b2_w2 = nullptr;
        const uint8_t* b2_w3 = nullptr;
        const float* x = nullptr;
        const float* route_w = nullptr;
        const int* tok_ids = nullptr;
        int M_e = 0;
    };
    virtual void expert_b2_swiglu_batch(const B2ExpertTask* tasks, int n_tasks,
                                        int M_tot, int D, int FF, float swiglu_limit,
                                        float* out_accum,
                                        StreamKind stream = StreamKind::Lane0) {
        (void)tasks; (void)n_tasks; (void)M_tot; (void)D; (void)FF; (void)swiglu_limit;
        (void)out_accum; (void)stream;
    }

    // Fused GPU-resident shared expert: w1(x), w3(x), SwiGLU, w2(h) in 1 sync.
    virtual void shared_expert_fp8_swiglu(const float* x, int M, int D, int FF,
                                          const uint8_t* w1_q, const float* w1_s,
                                          const uint8_t* w2_q, const float* w2_s,
                                          const uint8_t* w3_q, const float* w3_s,
                                          float swiglu_limit, float* out,
                                          StreamKind stream = StreamKind::Lane0) {
        (void)x; (void)M; (void)D; (void)FF; (void)w1_q; (void)w1_s;
        (void)w2_q; (void)w2_s; (void)w3_q; (void)w3_s; (void)swiglu_limit;
        (void)out; (void)stream;
    }

    // Fused GPU-resident attention output projection: grouped_wo_a -> wo_b in 1 sync.
    virtual void attn_out_proj_fp8(const float* attn_out, int M, int G, int out_g, int in_g, int D,
                                   const uint8_t* woa_q, const float* woa_s,
                                   const uint8_t* wob_q, const float* wob_s,
                                   float* out, StreamKind stream = StreamKind::Lane0) {
        (void)attn_out; (void)M; (void)G; (void)out_g; (void)in_g; (void)D;
        (void)woa_q; (void)woa_s; (void)wob_q; (void)wob_s; (void)out; (void)stream;
    }

    virtual void expert_fp4_swiglu(const float* x, int M, int D, int FF,
                                   const uint8_t* w1_c, const uint8_t* w1_s,
                                   const uint8_t* w2_c, const uint8_t* w2_s,
                                   const uint8_t* w3_c, const uint8_t* w3_s,
                                   const float* route_w, float swiglu_limit,
                                   float* out,
                                   StreamKind stream = StreamKind::Correction) = 0;

    virtual bool has_fp4_cached(uint64_t cache_key) const {
        (void)cache_key;
        return false;
    }

    virtual void expert_fp4_swiglu_keyed(uint64_t cache_key,
                                         const float* x, int M, int D, int FF,
                                         const uint8_t* w1_c, const uint8_t* w1_s,
                                         const uint8_t* w2_c, const uint8_t* w2_s,
                                         const uint8_t* w3_c, const uint8_t* w3_s,
                                         const float* route_w, float swiglu_limit,
                                         float* out,
                                         StreamKind stream = StreamKind::Correction) {
        (void)cache_key;
        expert_fp4_swiglu(x, M, D, FF, w1_c, w1_s, w2_c, w2_s, w3_c, w3_s,
                          route_w, swiglu_limit, out, stream);
    }

    virtual void expert_b2_swiglu(const float* x, int M, int D, int FF,
                                  const uint8_t* b2_w1, const uint8_t* b2_w2,
                                  const uint8_t* b2_w3, const float* route_w,
                                  float swiglu_limit, float* out,
                                  StreamKind stream = StreamKind::Lane0) = 0;

    // Attention & Norms & Routing & Engram
    virtual void sparse_attn(const float* q, const float* kv,
                             const float* attn_sink, const int32_t* topk_idxs,
                             int B, int M, int H, int D, int S, int topk,
                             float softmax_scale, float* out,
                             StreamKind stream = StreamKind::Lane0) = 0;

    virtual void hc_split_sinkhorn(const float* mixes, const float* hc_scale,
                                   const float* hc_base, int N_tok, int hc_mult,
                                   int iters, float eps,
                                   float* pre_out, float* post_out, float* comb_out,
                                   StreamKind stream = StreamKind::Lane0) = 0;

    virtual void rmsnorm(const float* x, const float* w, int M, int D,
                         float eps, float* out,
                         StreamKind stream = StreamKind::Lane0) = 0;

    virtual void yarn_rope(float* x, const float* freqs_cos, const float* freqs_sin,
                           int B, int S, int H, int rd, int stride_d, bool inverse,
                           StreamKind stream = StreamKind::Lane0) = 0;

    virtual void moe_gate_topk(const float* logits, const float* bias,
                               int M, int E, int topk, float route_scale,
                               float* weights_out, int32_t* idx_out,
                               StreamKind stream = StreamKind::Lane0) = 0;

    virtual void engram_fuse(float* h, const float* key, const float* value,
                             const float* q_w, const float* k_w,
                             int N_tok, int hc_mult, int D, float eps,
                             StreamKind stream = StreamKind::Lane0) = 0;
};

}  // namespace promethevs::gpu
