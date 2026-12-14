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

    virtual void expert_fp4_swiglu(const float* x, int M, int D, int FF,
                                   const uint8_t* w1_c, const uint8_t* w1_s,
                                   const uint8_t* w2_c, const uint8_t* w2_s,
                                   const uint8_t* w3_c, const uint8_t* w3_s,
                                   const float* route_w, float swiglu_limit,
                                   float* out,
                                   StreamKind stream = StreamKind::Correction) = 0;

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
