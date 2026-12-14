#include "gpu/hip_backend.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "formats/b2_format.hpp"
#include "gpu/hip_arch.cuh"

namespace promethevs::gpu {

namespace hip_kernels {
void upload_b2_gv_lut(const int16_t* gv_host, std::size_t bytes);
void launch_act_quant_fp8(const float* x, int M, int K, uint8_t* q_out, float* s_out, hipStream_t stream);
void launch_fp4_act_quant_inplace(float* x, int M, int K, int block_size, bool e4m3_scale, hipStream_t stream);
void launch_linear_fp8(const uint8_t* a_q, const float* a_s, const uint8_t* w_q, const float* w_s,
                       int M, int N, int K, float* out, hipStream_t stream);
bool launch_linear_fp8_wmma(const uint8_t* a_q, const float* a_s, const uint8_t* w_q, const float* w_s,
                            int M, int N, int K, float* out, hipStream_t stream);
void launch_expert_fp4_swiglu(const float* x, int M, int D, int FF,
                              const uint8_t* w1_c, const uint8_t* w1_s,
                              const uint8_t* w2_c, const uint8_t* w2_s,
                              const uint8_t* w3_c, const uint8_t* w3_s,
                              const float* route_w, float swiglu_limit,
                              float* hidden_scratch, float* out, hipStream_t stream);
void launch_expert_b2_swiglu(const float* x, int M, int D, int FF,
                             const uint8_t* b2_w1, const uint8_t* b2_w2, const uint8_t* b2_w3,
                             const float* route_w, float swiglu_limit,
                             float* hidden_scratch, float* out, hipStream_t stream);
void launch_sparse_attn(const float* q, const float* kv, const float* attn_sink,
                        const int32_t* topk_idxs, int B, int M, int H, int D, int S, int topk,
                        float softmax_scale, float* out, hipStream_t stream);
void launch_hc_split_sinkhorn(const float* mixes, const float* hc_scale, const float* hc_base,
                              int N_tok, int hc_mult, int iters, float eps,
                              float* pre_out, float* post_out, float* comb_out, hipStream_t stream);
void launch_rmsnorm(const float* x, const float* w, int M, int D, float eps, float* out, hipStream_t stream);
void launch_yarn_rope(float* x, const float* freqs_cos, const float* freqs_sin,
                      int B, int S, int H, int rd, int stride_d, bool inverse, hipStream_t stream);
void launch_moe_gate_topk(const float* logits, const float* bias, int M, int E, int topk,
                          float route_scale, float* weights_out, int32_t* idx_out, hipStream_t stream);
void launch_engram_fuse(float* h, const float* key, const float* value,
                        const float* q_w, const float* k_w,
                        int N_tok, int hc_mult, int D, float eps, hipStream_t stream);
}  // namespace hip_kernels

namespace {

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    explicit DevBuf(std::size_t count) {
        if (count > 0) {
            HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
        }
    }
    ~DevBuf() {
        if (ptr) {
            (void)hipFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

inline hipStream_t as_hip_stream(void* p) {
    return reinterpret_cast<hipStream_t>(p);
}

}  // namespace

HipBackend::HipBackend(int device_id) : device_id_(device_id) {
    HIP_CHECK(hipSetDevice(device_id_));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device_id_));
    device_name_ = prop.name;
    gcn_arch_ = prop.gcnArchName;
    total_vram_ = prop.totalGlobalMem;

    int least_prio = 0, greatest_prio = 0;
    HIP_CHECK(hipDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));

    for (std::size_t i = 0; i < streams_.size(); ++i) {
        const auto kind = static_cast<StreamKind>(i);
        const int prio = (kind == StreamKind::Correction) ? least_prio : greatest_prio;
        hipStream_t s = nullptr;
        HIP_CHECK(hipStreamCreateWithPriority(&s, hipStreamNonBlocking, prio));
        streams_[i] = reinterpret_cast<void*>(s);
    }

    hip_kernels::upload_b2_gv_lut(&hv41b2::g_subsets.gv[0][0], sizeof(hv41b2::g_subsets.gv));
}

HipBackend::~HipBackend() {
    for (void* s : streams_) {
        if (s) {
            (void)hipStreamDestroy(as_hip_stream(s));
        }
    }
}

std::size_t HipBackend::free_vram_bytes() const {
    std::size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    return free_b;
}

void* HipBackend::alloc_device(std::size_t bytes) {
    void* ptr = nullptr;
    if (bytes > 0) {
        HIP_CHECK(hipMalloc(&ptr, bytes));
    }
    return ptr;
}

void HipBackend::free_device(void* ptr) {
    if (ptr) {
        HIP_CHECK(hipFree(ptr));
    }
}

void HipBackend::copy_h2d(void* dst, const void* src, std::size_t bytes, StreamKind stream) {
    if (bytes > 0) {
        HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice,
                                 as_hip_stream(streams_[static_cast<std::size_t>(stream)])));
    }
}

void HipBackend::copy_d2h(void* dst, const void* src, std::size_t bytes, StreamKind stream) {
    if (bytes > 0) {
        HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost,
                                 as_hip_stream(streams_[static_cast<std::size_t>(stream)])));
    }
}

void HipBackend::sync_stream(StreamKind stream) {
    HIP_CHECK(hipStreamSynchronize(as_hip_stream(streams_[static_cast<std::size_t>(stream)])));
}

void HipBackend::sync_all() {
    HIP_CHECK(hipDeviceSynchronize());
}

void HipBackend::act_quant_fp8(const float* x, int M, int K, uint8_t* q_out, float* s_out) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(StreamKind::Lane0)]);
    const std::size_t n_elem = static_cast<std::size_t>(M) * K;
    const std::size_t n_blk = static_cast<std::size_t>(M) * (K / 32);
    DevBuf<float> d_x(n_elem);
    DevBuf<uint8_t> d_q(n_elem);
    DevBuf<float> d_s(n_blk);
    HIP_CHECK(hipMemcpyAsync(d_x.ptr, x, n_elem * sizeof(float), hipMemcpyHostToDevice, st));
    hip_kernels::launch_act_quant_fp8(d_x.ptr, M, K, d_q.ptr, d_s.ptr, st);
    HIP_CHECK(hipMemcpyAsync(q_out, d_q.ptr, n_elem * sizeof(uint8_t), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(s_out, d_s.ptr, n_blk * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::fp4_act_quant_inplace(float* x, int M, int K, int block_size, bool e4m3_scale) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(StreamKind::Lane0)]);
    const std::size_t n_elem = static_cast<std::size_t>(M) * K;
    DevBuf<float> d_x(n_elem);
    HIP_CHECK(hipMemcpyAsync(d_x.ptr, x, n_elem * sizeof(float), hipMemcpyHostToDevice, st));
    hip_kernels::launch_fp4_act_quant_inplace(d_x.ptr, M, K, block_size, e4m3_scale, st);
    HIP_CHECK(hipMemcpyAsync(x, d_x.ptr, n_elem * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::linear_fp8(const uint8_t* a_q, const float* a_s,
                            const uint8_t* w_q, const float* w_s,
                            int M, int N, int K, float* out, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    const std::size_t nb = (static_cast<std::size_t>(N) + 31) / 32;
    DevBuf<uint8_t> d_aq(static_cast<std::size_t>(M) * K);
    DevBuf<float> d_as(static_cast<std::size_t>(M) * kb);
    DevBuf<uint8_t> d_wq(static_cast<std::size_t>(N) * K);
    DevBuf<float> d_ws(nb * kb);
    DevBuf<float> d_out(static_cast<std::size_t>(M) * N);

    HIP_CHECK(hipMemcpyAsync(d_aq.ptr, a_q, static_cast<std::size_t>(M) * K, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_as.ptr, a_s, static_cast<std::size_t>(M) * kb * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_wq.ptr, w_q, static_cast<std::size_t>(N) * K, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_ws.ptr, w_s, nb * kb * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_linear_fp8(d_aq.ptr, d_as.ptr, d_wq.ptr, d_ws.ptr, M, N, K, d_out.ptr, st);
    HIP_CHECK(hipMemcpyAsync(out, d_out.ptr, static_cast<std::size_t>(M) * N * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

bool HipBackend::linear_fp8_wmma(const uint8_t* a_q, const float* a_s,
                                 const uint8_t* w_q, const float* w_s,
                                 int M, int N, int K, float* out, StreamKind stream) {
    if (M < 16 || gcn_arch_.find("gfx12") == std::string::npos) {
        linear_fp8(a_q, a_s, w_q, w_s, M, N, K, out, stream);
        return false;
    }
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    const std::size_t nb = (static_cast<std::size_t>(N) + 31) / 32;
    DevBuf<uint8_t> d_aq(static_cast<std::size_t>(M) * K);
    DevBuf<float> d_as(static_cast<std::size_t>(M) * kb);
    DevBuf<uint8_t> d_wq(static_cast<std::size_t>(N) * K);
    DevBuf<float> d_ws(nb * kb);
    DevBuf<float> d_out(static_cast<std::size_t>(M) * N);

    HIP_CHECK(hipMemcpyAsync(d_aq.ptr, a_q, static_cast<std::size_t>(M) * K, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_as.ptr, a_s, static_cast<std::size_t>(M) * kb * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_wq.ptr, w_q, static_cast<std::size_t>(N) * K, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_ws.ptr, w_s, nb * kb * sizeof(float), hipMemcpyHostToDevice, st));

    const bool used_wmma = hip_kernels::launch_linear_fp8_wmma(
        d_aq.ptr, d_as.ptr, d_wq.ptr, d_ws.ptr, M, N, K, d_out.ptr, st);
    if (!used_wmma) {
        hip_kernels::launch_linear_fp8(d_aq.ptr, d_as.ptr, d_wq.ptr, d_ws.ptr, M, N, K, d_out.ptr, st);
    }
    HIP_CHECK(hipMemcpyAsync(out, d_out.ptr, static_cast<std::size_t>(M) * N * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
    return used_wmma;
}

void HipBackend::expert_fp4_swiglu(const float* x, int M, int D, int FF,
                                   const uint8_t* w1_c, const uint8_t* w1_s,
                                   const uint8_t* w2_c, const uint8_t* w2_s,
                                   const uint8_t* w3_c, const uint8_t* w3_s,
                                   const float* route_w, float swiglu_limit,
                                   float* out, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    DevBuf<float> d_x(static_cast<std::size_t>(M) * D);
    DevBuf<uint8_t> d_w1c(static_cast<std::size_t>(FF) * (D / 2));
    DevBuf<uint8_t> d_w1s(static_cast<std::size_t>(FF) * (D / 32));
    DevBuf<uint8_t> d_w2c(static_cast<std::size_t>(D) * (FF / 2));
    DevBuf<uint8_t> d_w2s(static_cast<std::size_t>(D) * (FF / 32));
    DevBuf<uint8_t> d_w3c(static_cast<std::size_t>(FF) * (D / 2));
    DevBuf<uint8_t> d_w3s(static_cast<std::size_t>(FF) * (D / 32));
    DevBuf<float> d_rw(route_w ? static_cast<std::size_t>(M) : 0);
    DevBuf<float> d_hidden(static_cast<std::size_t>(M) * FF);
    DevBuf<float> d_out(static_cast<std::size_t>(M) * D);

    HIP_CHECK(hipMemcpyAsync(d_x.ptr, x, static_cast<std::size_t>(M) * D * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w1c.ptr, w1_c, static_cast<std::size_t>(FF) * (D / 2), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w1s.ptr, w1_s, static_cast<std::size_t>(FF) * (D / 32), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w2c.ptr, w2_c, static_cast<std::size_t>(D) * (FF / 2), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w2s.ptr, w2_s, static_cast<std::size_t>(D) * (FF / 32), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w3c.ptr, w3_c, static_cast<std::size_t>(FF) * (D / 2), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w3s.ptr, w3_s, static_cast<std::size_t>(FF) * (D / 32), hipMemcpyHostToDevice, st));
    if (route_w) {
        HIP_CHECK(hipMemcpyAsync(d_rw.ptr, route_w, static_cast<std::size_t>(M) * sizeof(float), hipMemcpyHostToDevice, st));
    }

    hip_kernels::launch_expert_fp4_swiglu(d_x.ptr, M, D, FF, d_w1c.ptr, d_w1s.ptr,
                                          d_w2c.ptr, d_w2s.ptr, d_w3c.ptr, d_w3s.ptr,
                                          d_rw.ptr, swiglu_limit, d_hidden.ptr, d_out.ptr, st);
    HIP_CHECK(hipMemcpyAsync(out, d_out.ptr, static_cast<std::size_t>(M) * D * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::expert_b2_swiglu(const float* x, int M, int D, int FF,
                                  const uint8_t* b2_w1, const uint8_t* b2_w2,
                                  const uint8_t* b2_w3, const float* route_w,
                                  float swiglu_limit, float* out, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    const std::size_t s1 = hv41b2::section_bytes(static_cast<uint32_t>(FF), static_cast<uint32_t>(D));
    const std::size_t s2 = hv41b2::section_bytes(static_cast<uint32_t>(D), static_cast<uint32_t>(FF));

    DevBuf<float> d_x(static_cast<std::size_t>(M) * D);
    DevBuf<uint8_t> d_w1(s1);
    DevBuf<uint8_t> d_w2(s2);
    DevBuf<uint8_t> d_w3(s1);
    DevBuf<float> d_rw(route_w ? static_cast<std::size_t>(M) : 0);
    DevBuf<float> d_hidden(static_cast<std::size_t>(M) * FF);
    DevBuf<float> d_out(static_cast<std::size_t>(M) * D);

    HIP_CHECK(hipMemcpyAsync(d_x.ptr, x, static_cast<std::size_t>(M) * D * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w1.ptr, b2_w1, s1, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w2.ptr, b2_w2, s2, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_w3.ptr, b2_w3, s1, hipMemcpyHostToDevice, st));
    if (route_w) {
        HIP_CHECK(hipMemcpyAsync(d_rw.ptr, route_w, static_cast<std::size_t>(M) * sizeof(float), hipMemcpyHostToDevice, st));
    }

    hip_kernels::launch_expert_b2_swiglu(d_x.ptr, M, D, FF, d_w1.ptr, d_w2.ptr, d_w3.ptr,
                                         d_rw.ptr, swiglu_limit, d_hidden.ptr, d_out.ptr, st);
    HIP_CHECK(hipMemcpyAsync(out, d_out.ptr, static_cast<std::size_t>(M) * D * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::sparse_attn(const float* q, const float* kv, const float* attn_sink,
                             const int32_t* topk_idxs, int B, int M, int H, int D, int S, int topk,
                             float softmax_scale, float* out, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    const std::size_t q_sz = static_cast<std::size_t>(B) * M * H * D;
    const std::size_t kv_sz = static_cast<std::size_t>(B) * S * D;
    const std::size_t idx_sz = static_cast<std::size_t>(B) * M * topk;

    DevBuf<float> d_q(q_sz);
    DevBuf<float> d_kv(kv_sz);
    DevBuf<float> d_sink(attn_sink ? static_cast<std::size_t>(H) : 0);
    DevBuf<int32_t> d_idx(idx_sz);
    DevBuf<float> d_out(q_sz);

    HIP_CHECK(hipMemcpyAsync(d_q.ptr, q, q_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_kv.ptr, kv, kv_sz * sizeof(float), hipMemcpyHostToDevice, st));
    if (attn_sink) {
        HIP_CHECK(hipMemcpyAsync(d_sink.ptr, attn_sink, static_cast<std::size_t>(H) * sizeof(float), hipMemcpyHostToDevice, st));
    }
    HIP_CHECK(hipMemcpyAsync(d_idx.ptr, topk_idxs, idx_sz * sizeof(int32_t), hipMemcpyHostToDevice, st));

    hip_kernels::launch_sparse_attn(d_q.ptr, d_kv.ptr, d_sink.ptr, d_idx.ptr,
                                    B, M, H, D, S, topk, softmax_scale, d_out.ptr, st);
    HIP_CHECK(hipMemcpyAsync(out, d_out.ptr, q_sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::hc_split_sinkhorn(const float* mixes, const float* hc_scale, const float* hc_base,
                                   int N_tok, int hc_mult, int iters, float eps,
                                   float* pre_out, float* post_out, float* comb_out, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    const int comb_sz = hc_mult * hc_mult;
    const int stride = 2 * hc_mult + comb_sz;

    DevBuf<float> d_mix(static_cast<std::size_t>(N_tok) * stride);
    DevBuf<float> d_scale(hc_scale ? 3 : 0);
    DevBuf<float> d_base(hc_base ? static_cast<std::size_t>(stride) : 0);
    DevBuf<float> d_pre(static_cast<std::size_t>(N_tok) * hc_mult);
    DevBuf<float> d_post(static_cast<std::size_t>(N_tok) * hc_mult);
    DevBuf<float> d_comb(static_cast<std::size_t>(N_tok) * comb_sz);

    HIP_CHECK(hipMemcpyAsync(d_mix.ptr, mixes, static_cast<std::size_t>(N_tok) * stride * sizeof(float), hipMemcpyHostToDevice, st));
    if (hc_scale) HIP_CHECK(hipMemcpyAsync(d_scale.ptr, hc_scale, 3 * sizeof(float), hipMemcpyHostToDevice, st));
    if (hc_base) HIP_CHECK(hipMemcpyAsync(d_base.ptr, hc_base, static_cast<std::size_t>(stride) * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_hc_split_sinkhorn(d_mix.ptr, d_scale.ptr, d_base.ptr, N_tok, hc_mult, iters, eps,
                                          d_pre.ptr, d_post.ptr, d_comb.ptr, st);

    HIP_CHECK(hipMemcpyAsync(pre_out, d_pre.ptr, static_cast<std::size_t>(N_tok) * hc_mult * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(post_out, d_post.ptr, static_cast<std::size_t>(N_tok) * hc_mult * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(comb_out, d_comb.ptr, static_cast<std::size_t>(N_tok) * comb_sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::rmsnorm(const float* x, const float* w, int M, int D, float eps, float* out, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    const std::size_t sz = static_cast<std::size_t>(M) * D;
    DevBuf<float> d_x(sz);
    DevBuf<float> d_w(w ? static_cast<std::size_t>(D) : 0);
    DevBuf<float> d_out(sz);

    HIP_CHECK(hipMemcpyAsync(d_x.ptr, x, sz * sizeof(float), hipMemcpyHostToDevice, st));
    if (w) HIP_CHECK(hipMemcpyAsync(d_w.ptr, w, static_cast<std::size_t>(D) * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_rmsnorm(d_x.ptr, d_w.ptr, M, D, eps, d_out.ptr, st);
    HIP_CHECK(hipMemcpyAsync(out, d_out.ptr, sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::yarn_rope(float* x, const float* freqs_cos, const float* freqs_sin,
                           int B, int S, int H, int rd, int stride_d, bool inverse, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    const std::size_t x_sz = static_cast<std::size_t>(B) * S * H * stride_d;
    const std::size_t f_sz = static_cast<std::size_t>(S) * (rd / 2);
    DevBuf<float> d_x(x_sz);
    DevBuf<float> d_cos(f_sz);
    DevBuf<float> d_sin(f_sz);

    HIP_CHECK(hipMemcpyAsync(d_x.ptr, x, x_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_cos.ptr, freqs_cos, f_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_sin.ptr, freqs_sin, f_sz * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_yarn_rope(d_x.ptr, d_cos.ptr, d_sin.ptr, B, S, H, rd, stride_d, inverse, st);
    HIP_CHECK(hipMemcpyAsync(x, d_x.ptr, x_sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::moe_gate_topk(const float* logits, const float* bias, int M, int E, int topk,
                               float route_scale, float* weights_out, int32_t* idx_out, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    DevBuf<float> d_logits(static_cast<std::size_t>(M) * E);
    DevBuf<float> d_bias(bias ? static_cast<std::size_t>(E) : 0);
    DevBuf<float> d_w(static_cast<std::size_t>(M) * topk);
    DevBuf<int32_t> d_idx(static_cast<std::size_t>(M) * topk);

    HIP_CHECK(hipMemcpyAsync(d_logits.ptr, logits, static_cast<std::size_t>(M) * E * sizeof(float), hipMemcpyHostToDevice, st));
    if (bias) HIP_CHECK(hipMemcpyAsync(d_bias.ptr, bias, static_cast<std::size_t>(E) * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_moe_gate_topk(d_logits.ptr, d_bias.ptr, M, E, topk, route_scale, d_w.ptr, d_idx.ptr, st);
    HIP_CHECK(hipMemcpyAsync(weights_out, d_w.ptr, static_cast<std::size_t>(M) * topk * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(idx_out, d_idx.ptr, static_cast<std::size_t>(M) * topk * sizeof(int32_t), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::engram_fuse(float* h, const float* key, const float* value,
                             const float* q_w, const float* k_w,
                             int N_tok, int hc_mult, int D, float eps, StreamKind stream) {
    const hipStream_t st = as_hip_stream(streams_[static_cast<std::size_t>(stream)]);
    const std::size_t h_sz = static_cast<std::size_t>(N_tok) * hc_mult * D;
    const std::size_t kv_sz = static_cast<std::size_t>(N_tok) * D;

    DevBuf<float> d_h(h_sz);
    DevBuf<float> d_k(kv_sz);
    DevBuf<float> d_v(kv_sz);
    DevBuf<float> d_qw(q_w ? static_cast<std::size_t>(D) : 0);
    DevBuf<float> d_kw(k_w ? static_cast<std::size_t>(D) : 0);

    HIP_CHECK(hipMemcpyAsync(d_h.ptr, h, h_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_k.ptr, key, kv_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_v.ptr, value, kv_sz * sizeof(float), hipMemcpyHostToDevice, st));
    if (q_w) HIP_CHECK(hipMemcpyAsync(d_qw.ptr, q_w, static_cast<std::size_t>(D) * sizeof(float), hipMemcpyHostToDevice, st));
    if (k_w) HIP_CHECK(hipMemcpyAsync(d_kw.ptr, k_w, static_cast<std::size_t>(D) * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_engram_fuse(d_h.ptr, d_k.ptr, d_v.ptr, d_qw.ptr, d_kw.ptr, N_tok, hc_mult, D, eps, st);
    HIP_CHECK(hipMemcpyAsync(h, d_h.ptr, h_sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

}  // namespace promethevs::gpu
