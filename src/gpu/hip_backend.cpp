#include "gpu/hip_backend.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "formats/b2_format.hpp"
#include "formats/e2m1_e4m3.hpp"
#include "formats/plane_format.hpp"
#include "gpu/hip_arch.cuh"

namespace promethevs::gpu {

namespace hip_kernels {
void upload_b2_gv_lut(const int16_t* gv_host, std::size_t bytes);
void upload_fp_luts(const float* e4m3_host, const float* e8m0_host);
void launch_swiglu_vec(const float* gate, const float* up, int N, float limit, float* out, hipStream_t stream);
void launch_rope_interleaved_tail(float* x, const float* freqs_cos, const float* freqs_sin,
                                  int S, int H, int rd, int stride_d, bool inverse, hipStream_t stream);
void launch_act_quant_dequant_fp8_inplace(float* x, int M, int K, hipStream_t stream);
void launch_gate_up_swiglu_fp8_m1(const uint8_t* a_q, const float* a_s,
                                  const uint8_t* w1_q, const float* w1_s,
                                  const uint8_t* w3_q, const float* w3_s,
                                  int N, int K, float limit, float* out, hipStream_t stream);
void launch_expert_b2_swiglu_batched_m1(const float* x,
                                        const void* descs_dev, int n_tasks,
                                        int D, int FF, float swiglu_limit,
                                        float* hidden_all, float* out, hipStream_t stream);
void launch_act_quant_fp8(const float* x, int M, int K, uint8_t* q_out, float* s_out, hipStream_t stream);
void launch_fp4_act_quant_inplace(float* x, int M, int K, int block_size, bool e4m3_scale, hipStream_t stream);
void launch_linear_fp8(const uint8_t* a_q, const float* a_s, const uint8_t* w_q, const float* w_s,
                       int M, int N, int K, float* out, hipStream_t stream);
void launch_grouped_wo_a_fp8(const uint8_t* a_q, const float* a_s, const uint8_t* w_q, const float* w_s,
                             int M, int G, int out_g, int in_g, float* out, hipStream_t stream);
void launch_linear_f32(const float* x, const float* w, int M, int N, int K, float* out, hipStream_t stream);
void launch_linear_bf16(const float* x, const uint16_t* w_bf16, int M, int N, int K, float* out, hipStream_t stream);
bool launch_linear_fp8_wmma(const uint8_t* a_q, const float* a_s, const uint8_t* w_q, const float* w_s,
                            int M, int N, int K, float* out, hipStream_t stream);
void launch_expert_fp4_swiglu(const float* x, int M, int D, int FF,
                              const uint8_t* w1_c, const uint8_t* w1_s,
                              const uint8_t* w2_c, const uint8_t* w2_s,
                              const uint8_t* w3_c, const uint8_t* w3_s,
                              const float* route_w, float swiglu_limit,
                              float* hidden_scratch, float* out, hipStream_t stream);
void launch_expert_fp4_swiglu_accum(const float* x, int M, int D, int FF,
                                    const uint8_t* w1_c, const uint8_t* w1_s,
                                    const uint8_t* w2_c, const uint8_t* w2_s,
                                    const uint8_t* w3_c, const uint8_t* w3_s,
                                    const float* route_w, const int* tok_ids, float swiglu_limit,
                                    float* hidden_scratch, float* out_accum, hipStream_t stream);
void launch_restore_plv1_matrix(const uint8_t* b2sec, const uint8_t* plsec,
                                const uint8_t* plv1_lut,
                                uint32_t N, uint32_t K, uint32_t zero_sign,
                                uint64_t field_off, uint64_t table_off, uint64_t patch_off,
                                uint8_t* out_codes, uint8_t* out_scales, hipStream_t stream);
void launch_expert_b2_swiglu(const float* x, int M, int D, int FF,
                             const uint8_t* b2_w1, const uint8_t* b2_w2, const uint8_t* b2_w3,
                             const float* route_w, float swiglu_limit,
                             float* hidden_scratch, float* out, hipStream_t stream);
void launch_expert_b2_swiglu_accum(const float* x, int M, int D, int FF,
                                   const uint8_t* b2_w1, const uint8_t* b2_w2, const uint8_t* b2_w3,
                                   const float* route_w, const int* tok_ids, float swiglu_limit,
                                   float* hidden_scratch, float* out_accum, hipStream_t stream);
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

inline hipStream_t as_hip_stream(void* p) {
    return reinterpret_cast<hipStream_t>(p);
}

inline uint64_t quick_sig(const uint8_t* ptr, std::size_t nbytes) {
    if (!ptr || nbytes == 0) return 0;
    const std::size_t head = std::min<std::size_t>(nbytes, 64);
    uint64_t h = hv41b2::hash64(ptr, head);
    if (nbytes > 64) {
        h ^= hv41b2::hash64(ptr + nbytes - 64, 64) * 0x9e3779b97f4a7c15ULL;
    }
    return h ^ static_cast<uint64_t>(nbytes);
}

}  // namespace

void* HipBackend::ScratchBuf::ensure(std::size_t bytes) {
    if (bytes == 0) return nullptr;
    if (bytes > cap) {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        const std::size_t alloc_sz = (bytes + 4095u) & ~std::size_t(4095u);
        HIP_CHECK(hipMalloc(&ptr, alloc_sz));
        cap = alloc_sz;
    }
    return ptr;
}

void HipBackend::ScratchBuf::release() {
    if (ptr) {
        (void)hipFree(ptr);
        ptr = nullptr;
        cap = 0;
    }
}

void* HipBackend::PinnedBuf::ensure(std::size_t bytes) {
    if (bytes == 0) return nullptr;
    if (bytes > cap) {
        if (ptr) {
            (void)hipHostFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        const std::size_t alloc_sz = (bytes + 4095u) & ~std::size_t(4095u);
        if (hipHostMalloc(&ptr, alloc_sz, hipHostMallocDefault) != hipSuccess) {
            ptr = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = alloc_sz;
    }
    return ptr;
}

void HipBackend::PinnedBuf::release() {
    if (ptr) {
        (void)hipHostFree(ptr);
        ptr = nullptr;
        cap = 0;
    }
}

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
    hip_kernels::upload_fp_luts(hv41rq::E4M3_TABLE.data(), hv41rq::E8M0_TABLE.data());

    // Reserve VRAM budgets dynamically from currently free VRAM (leaving >= 1.5 GiB headroom
    // for ROCm runtime, desktop, and the 8-slot b2 streaming ring).
    // Give b2 the full remaining budget (reclaiming ~2.5 GiB of unused headroom/dense reserve).
    const std::size_t free_b = free_vram_bytes();
    const std::size_t headroom = std::size_t(1536) * 1024 * 1024;
    if (free_b > headroom + std::size_t(2) * 1024 * 1024 * 1024) {
        const std::size_t usable = free_b - headroom;
        dense_budget_bytes_ = std::min<std::size_t>(std::size_t(10752) * 1024 * 1024, usable / 2);
        fp4_budget_bytes_ = std::min<std::size_t>(std::size_t(2) * 1024 * 1024 * 1024, usable / 8);
        b2_budget_bytes_ = (usable > dense_budget_bytes_) ? (usable - dense_budget_bytes_) : 0;
    } else {
        dense_budget_bytes_ = free_b / 3;
        fp4_budget_bytes_ = 0;
        b2_budget_bytes_ = free_b / 3;
    }
}

HipBackend::~HipBackend() {
    for (auto& sc : scratch_) {
        for (auto& b : sc.bufs) b.release();
        sc.q_resident.release();
        sc.pinned_h2d.release();
        sc.pinned_d2h.release();
    }
    for (auto& kv : dense_cache_) {
        if (kv.second.d_wq) (void)hipFree(kv.second.d_wq);
        if (kv.second.d_ws) (void)hipFree(kv.second.d_ws);
    }
    dense_cache_.clear();
    for (auto& kv : dense_f32_cache_) {
        if (kv.second.d_w) (void)hipFree(kv.second.d_w);
    }
    dense_f32_cache_.clear();
    for (auto& e : b2_lru_) {
        if (e.d_mem) (void)hipFree(e.d_mem);
    }
    b2_lru_.clear();
    b2_map_.clear();
    b2_seen_counts_.clear();
    for (auto& slot : b2_stream_ring_) {
        if (slot.d_mem) {
            (void)hipFree(slot.d_mem);
            slot.d_mem = nullptr;
            slot.bytes = 0;
        }
    }
    for (auto& e : fp4_lru_) {
        if (e.d_mem) (void)hipFree(e.d_mem);
    }
    fp4_lru_.clear();
    fp4_map_.clear();
    if (d_plv1_lut_) {
        (void)hipFree(d_plv1_lut_);
        d_plv1_lut_ = nullptr;
        plv1_lut_bytes_ = 0;
    }

    for (void* s : streams_) {
        if (s) {
            (void)hipStreamDestroy(as_hip_stream(s));
        }
    }
}

bool HipBackend::get_or_upload_dense(const uint8_t* w_q, std::size_t wq_bytes,
                                     const float* w_s, std::size_t ws_bytes,
                                     void* hip_stream,
                                     const uint8_t*& out_dq, const float*& out_ds) {
    // Only persist weights >= 1 MiB (all real model layers; avoids caching small test buffers).
    if (wq_bytes < std::size_t(1024) * 1024 || dense_budget_bytes_ == 0) {
        return false;
    }
    const uint64_t sig = quick_sig(w_q, wq_bytes);
    const std::size_t need = wq_bytes + ws_bytes;

    std::lock_guard<std::mutex> lk(dense_mu_);
    auto it = dense_cache_.find(w_q);
    if (it != dense_cache_.end()) {
        if (it->second.wq_bytes == wq_bytes && it->second.ws_bytes == ws_bytes &&
            it->second.sig == sig) {
            out_dq = static_cast<const uint8_t*>(it->second.d_wq);
            out_ds = static_cast<const float*>(it->second.d_ws);
            return true;
        }
        // Buffer address reused with different data: replace.
        if (it->second.d_wq) (void)hipFree(it->second.d_wq);
        if (it->second.d_ws) (void)hipFree(it->second.d_ws);
        dense_used_bytes_ -= (it->second.wq_bytes + it->second.ws_bytes);
        dense_cache_.erase(it);
    }

    if (dense_used_bytes_ + need > dense_budget_bytes_) {
        return false;
    }

    void* d_wq = nullptr;
    void* d_ws = nullptr;
    if (hipMalloc(&d_wq, wq_bytes) != hipSuccess) return false;
    if (hipMalloc(&d_ws, ws_bytes) != hipSuccess) {
        (void)hipFree(d_wq);
        return false;
    }
    const hipStream_t st = as_hip_stream(hip_stream);
    HIP_CHECK(hipMemcpyAsync(d_wq, w_q, wq_bytes, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_ws, w_s, ws_bytes, hipMemcpyHostToDevice, st));

    dense_cache_.emplace(w_q, DenseVramEntry{d_wq, d_ws, wq_bytes, ws_bytes, sig});
    dense_used_bytes_ += need;
    out_dq = static_cast<const uint8_t*>(d_wq);
    out_ds = static_cast<const float*>(d_ws);
    return true;
}

bool HipBackend::get_or_upload_f32(const float* w, int N, int K, void* hip_stream,
                                   const void*& out_dw, bool& out_is_bf16) {
    const std::size_t n_elem = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
    const std::size_t src_bytes = n_elem * sizeof(float);
    if (src_bytes < std::size_t(256) * 1024 || dense_budget_bytes_ == 0) {
        return false;
    }
    // Store huge vocab projections (lm_head) in BF16 in VRAM (1.32 GiB instead of 2.65 GiB).
    const bool use_bf16 = (N >= 16384);
    const std::size_t dev_bytes = use_bf16 ? (n_elem * sizeof(uint16_t)) : src_bytes;
    const uint64_t sig = quick_sig(reinterpret_cast<const uint8_t*>(w), src_bytes);

    std::lock_guard<std::mutex> lk(dense_mu_);
    auto it = dense_f32_cache_.find(w);
    if (it != dense_f32_cache_.end()) {
        if (it->second.bytes == dev_bytes && it->second.sig == sig) {
            out_dw = it->second.d_w;
            out_is_bf16 = it->second.is_bf16;
            return true;
        }
        if (it->second.d_w) (void)hipFree(it->second.d_w);
        dense_used_bytes_ -= it->second.bytes;
        dense_f32_cache_.erase(it);
    }
    if (dense_used_bytes_ + dev_bytes > dense_budget_bytes_) {
        return false;
    }
    void* d_w = nullptr;
    if (hipMalloc(&d_w, dev_bytes) != hipSuccess) return false;
    const hipStream_t st = as_hip_stream(hip_stream);
    if (use_bf16) {
        std::vector<uint16_t> bf(n_elem);
        for (std::size_t i = 0; i < n_elem; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, w + i, sizeof(uint32_t));
            u += 0x7FFFu + ((u >> 16) & 1u);
            bf[i] = static_cast<uint16_t>(u >> 16);
        }
        HIP_CHECK(hipMemcpy(d_w, bf.data(), dev_bytes, hipMemcpyHostToDevice));
    } else {
        HIP_CHECK(hipMemcpyAsync(d_w, w, dev_bytes, hipMemcpyHostToDevice, st));
    }
    dense_f32_cache_.emplace(w, DenseF32Entry{d_w, dev_bytes, sig, use_bf16});
    dense_used_bytes_ += dev_bytes;
    out_dw = d_w;
    out_is_bf16 = use_bf16;
    return true;
}

bool HipBackend::has_fp4_cached(uint64_t cache_key) const {
    if (cache_key == 0) return false;
    std::lock_guard<std::mutex> lk(fp4_mu_);
    return fp4_map_.find(cache_key) != fp4_map_.end();
}

bool HipBackend::get_or_upload_fp4(uint64_t cache_key,
                                   const uint8_t* w1_c, const uint8_t* w1_s,
                                   const uint8_t* w2_c, const uint8_t* w2_s,
                                   const uint8_t* w3_c, const uint8_t* w3_s,
                                   std::size_t w1c_b, std::size_t w1s_b,
                                   std::size_t w2c_b, std::size_t w2s_b,
                                   void* hip_stream,
                                   const uint8_t*& out_w1c, const uint8_t*& out_w1s,
                                   const uint8_t*& out_w2c, const uint8_t*& out_w2s,
                                   const uint8_t*& out_w3c, const uint8_t*& out_w3s) {
    const std::size_t total = 2 * (w1c_b + w1s_b) + w2c_b + w2s_b;
    if (total < std::size_t(1024) * 1024 || total > fp4_budget_bytes_) {
        return false;
    }
    const bool explicit_key = (cache_key != 0);
    const uint64_t key = explicit_key ? cache_key : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w1_c));
    const uint64_t sig = explicit_key ? cache_key : quick_sig(w1_c, w1c_b);

    std::lock_guard<std::mutex> lk(fp4_mu_);
    auto it = fp4_map_.find(key);
    if (it != fp4_map_.end() && it->second->total_bytes == total && it->second->sig == sig) {
        fp4_lru_.splice(fp4_lru_.begin(), fp4_lru_, it->second);
        const auto* base = static_cast<const uint8_t*>(it->second->d_mem);
        out_w1c = base;
        out_w1s = base + w1c_b;
        out_w2c = out_w1s + w1s_b;
        out_w2s = out_w2c + w2c_b;
        out_w3c = out_w2s + w2s_b;
        out_w3s = out_w3c + w1c_b;
        return true;
    }
    if (!w1_c || !w1_s || !w2_c || !w2_s || !w3_c || !w3_s) {
        return false;
    }

    // If b2 cache is using VRAM above (b2_budget - fp4_budget), trim b2 budget once on first FP4 use.
    {
        std::lock_guard<std::mutex> blk(b2_mu_);
        const std::size_t target_b2 = (b2_budget_bytes_ > fp4_budget_bytes_) ? (b2_budget_bytes_ - fp4_budget_bytes_) : b2_budget_bytes_;
        while (b2_used_bytes_ > target_b2 && !b2_lru_.empty()) {
            auto& v = b2_lru_.back();
            if (v.d_mem) (void)hipFree(v.d_mem);
            b2_used_bytes_ -= v.total_bytes;
            b2_map_.erase(v.key);
            b2_lru_.pop_back();
        }
    }

    void* d_mem = nullptr;
    if (it != fp4_map_.end()) {
        if (it->second->total_bytes == total && it->second->d_mem) {
            d_mem = it->second->d_mem;
        } else if (it->second->d_mem) {
            (void)hipFree(it->second->d_mem);
        }
        fp4_used_bytes_ -= it->second->total_bytes;
        fp4_lru_.erase(it->second);
        fp4_map_.erase(it);
    }
    while (fp4_used_bytes_ + total > fp4_budget_bytes_ && !fp4_lru_.empty()) {
        auto& victim = fp4_lru_.back();
        if (!d_mem && victim.total_bytes == total && victim.d_mem) {
            d_mem = victim.d_mem;
        } else if (victim.d_mem) {
            (void)hipFree(victim.d_mem);
        }
        fp4_used_bytes_ -= victim.total_bytes;
        fp4_map_.erase(victim.key);
        fp4_lru_.pop_back();
    }
    if (!d_mem) {
        if (hipMalloc(&d_mem, total) != hipSuccess) return false;
    }

    auto* base = static_cast<uint8_t*>(d_mem);
    const hipStream_t st = as_hip_stream(hip_stream);
    const std::size_t copy_si = static_cast<std::size_t>(StreamKind::Copy);
    {
        std::lock_guard<std::mutex> plk(scratch_[copy_si].mu);
        void* pbuf = scratch_[copy_si].pinned_h2d.ensure(total);
        if (pbuf) {
            auto* pb = static_cast<uint8_t*>(pbuf);
            std::size_t off = 0;
            std::memcpy(pb + off, w1_c, w1c_b); off += w1c_b;
            std::memcpy(pb + off, w1_s, w1s_b); off += w1s_b;
            std::memcpy(pb + off, w2_c, w2c_b); off += w2c_b;
            std::memcpy(pb + off, w2_s, w2s_b); off += w2s_b;
            std::memcpy(pb + off, w3_c, w1c_b); off += w1c_b;
            std::memcpy(pb + off, w3_s, w1s_b);
            HIP_CHECK(hipMemcpyAsync(base, pb, total, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipStreamSynchronize(st));
        } else {
            std::size_t off = 0;
            HIP_CHECK(hipMemcpyAsync(base + off, w1_c, w1c_b, hipMemcpyHostToDevice, st)); off += w1c_b;
            HIP_CHECK(hipMemcpyAsync(base + off, w1_s, w1s_b, hipMemcpyHostToDevice, st)); off += w1s_b;
            HIP_CHECK(hipMemcpyAsync(base + off, w2_c, w2c_b, hipMemcpyHostToDevice, st)); off += w2c_b;
            HIP_CHECK(hipMemcpyAsync(base + off, w2_s, w2s_b, hipMemcpyHostToDevice, st)); off += w2s_b;
            HIP_CHECK(hipMemcpyAsync(base + off, w3_c, w1c_b, hipMemcpyHostToDevice, st)); off += w1c_b;
            HIP_CHECK(hipMemcpyAsync(base + off, w3_s, w1s_b, hipMemcpyHostToDevice, st));
        }
    }

    fp4_lru_.push_front(Fp4VramEntry{key, d_mem, total, sig});
    fp4_map_[key] = fp4_lru_.begin();
    fp4_used_bytes_ += total;

    out_w1c = base;
    out_w1s = base + w1c_b;
    out_w2c = out_w1s + w1s_b;
    out_w2s = out_w2c + w2c_b;
    out_w3c = out_w2s + w2s_b;
    out_w3s = out_w3c + w1c_b;
    return true;
}

bool HipBackend::get_or_upload_b2(const uint8_t* b2_w1, const uint8_t* b2_w2, const uint8_t* b2_w3,
                                  std::size_t s1, std::size_t s2, void* hip_stream,
                                  const uint8_t*& out_dw1, const uint8_t*& out_dw2, const uint8_t*& out_dw3,
                                  uint8_t* pinned_slot) {
    const std::size_t total = s1 + s2 + s1;
    if (total < std::size_t(1024) * 1024 || total > b2_budget_bytes_) {
        return false;
    }
    if (s1 < hv41b2::TRAILER_BYTES) return false;

    // Content-addressed key from b2_w1 trailer payload_hash (1 ns read).
    hv41b2::Trailer tr{};
    std::memcpy(&tr, b2_w1 + s1 - hv41b2::TRAILER_BYTES, sizeof(tr));
    if (std::memcmp(tr.magic, hv41b2::MAGIC, 8) != 0) return false;
    const uint64_t key = tr.payload_hash ^ (static_cast<uint64_t>(tr.layer) << 48) ^
                         (static_cast<uint64_t>(tr.expert) << 32);

    auto upload_to_device = [&](uint8_t* base) {
        const hipStream_t st = as_hip_stream(hip_stream);
        if (pinned_slot != nullptr) {
            // Caller owns a dedicated pinned slice for this transfer — zero mid-batch sync!
            if (b2_w2 == b2_w1 + s1 && b2_w3 == b2_w2 + s2) {
                std::memcpy(pinned_slot, b2_w1, total);
            } else {
                std::memcpy(pinned_slot, b2_w1, s1);
                std::memcpy(pinned_slot + s1, b2_w2, s2);
                std::memcpy(pinned_slot + s1 + s2, b2_w3, s1);
            }
            HIP_CHECK(hipMemcpyAsync(base, pinned_slot, total, hipMemcpyHostToDevice, st));
        } else {
            const std::size_t copy_si = static_cast<std::size_t>(StreamKind::Copy);
            std::lock_guard<std::mutex> plk(scratch_[copy_si].mu);
            void* pbuf = scratch_[copy_si].pinned_h2d.ensure(total);
            if (pbuf) {
                auto* pb = static_cast<uint8_t*>(pbuf);
                if (b2_w2 == b2_w1 + s1 && b2_w3 == b2_w2 + s2) {
                    std::memcpy(pb, b2_w1, total);
                } else {
                    std::memcpy(pb, b2_w1, s1);
                    std::memcpy(pb + s1, b2_w2, s2);
                    std::memcpy(pb + s1 + s2, b2_w3, s1);
                }
                HIP_CHECK(hipMemcpyAsync(base, pb, total, hipMemcpyHostToDevice, st));
                HIP_CHECK(hipStreamSynchronize(st));
            } else if (b2_w2 == b2_w1 + s1 && b2_w3 == b2_w2 + s2) {
                HIP_CHECK(hipMemcpyAsync(base, b2_w1, total, hipMemcpyHostToDevice, st));
            } else {
                HIP_CHECK(hipMemcpyAsync(base, b2_w1, s1, hipMemcpyHostToDevice, st));
                HIP_CHECK(hipMemcpyAsync(base + s1, b2_w2, s2, hipMemcpyHostToDevice, st));
                HIP_CHECK(hipMemcpyAsync(base + s1 + s2, b2_w3, s1, hipMemcpyHostToDevice, st));
            }
        }
    };

    std::lock_guard<std::mutex> lk(b2_mu_);
    auto it = b2_map_.find(key);
    if (it != b2_map_.end() && it->second->s1 == s1 && it->second->s2 == s2) {
        b2_lru_.splice(b2_lru_.begin(), b2_lru_, it->second);
        auto& cnt = b2_seen_counts_[key];
        if (cnt < UINT16_MAX) ++cnt;
        const auto* base = static_cast<const uint8_t*>(it->second->d_mem);
        out_dw1 = base;
        out_dw2 = base + s1;
        out_dw3 = base + s1 + s2;
        return true;
    }

    if (b2_seen_counts_.size() > 32768) {
        for (auto sit = b2_seen_counts_.begin(); sit != b2_seen_counts_.end();) {
            sit->second >>= 1;
            if (sit->second == 0) {
                sit = b2_seen_counts_.erase(sit);
            } else {
                ++sit;
            }
        }
    }
    auto& cnt = b2_seen_counts_[key];
    if (cnt < UINT16_MAX) ++cnt;
    const uint16_t hits = cnt;

    // 1-hit cold expert when VRAM cache is full: stream through 8-slot ring without evicting hot experts.
    if (b2_used_bytes_ + total > b2_budget_bytes_ && hits < 2) {
        B2StreamSlot& slot = b2_stream_ring_[b2_stream_cursor_++ & 7];
        if (slot.d_mem == nullptr || slot.bytes < total) {
            if (slot.d_mem != nullptr) {
                (void)hipFree(slot.d_mem);
                slot.d_mem = nullptr;
                slot.bytes = 0;
            }
            if (hipMalloc(&slot.d_mem, total) != hipSuccess) return false;
            slot.bytes = total;
        }
        auto* base = static_cast<uint8_t*>(slot.d_mem);
        upload_to_device(base);
        out_dw1 = base;
        out_dw2 = base + s1;
        out_dw3 = base + s1 + s2;
        return true;
    }

    void* d_mem = nullptr;
    while (b2_used_bytes_ + total > b2_budget_bytes_ && !b2_lru_.empty()) {
        auto& victim = b2_lru_.back();
        if (!d_mem && victim.total_bytes == total && victim.d_mem) {
            // Reuse the evicted VRAM slot in-place (zero hipFree/hipMalloc overhead!).
            d_mem = victim.d_mem;
        } else if (victim.d_mem) {
            (void)hipFree(victim.d_mem);
        }
        b2_used_bytes_ -= victim.total_bytes;
        b2_map_.erase(victim.key);
        b2_lru_.pop_back();
    }

    if (!d_mem) {
        if (hipMalloc(&d_mem, total) != hipSuccess) return false;
    }
    auto* base = static_cast<uint8_t*>(d_mem);
    upload_to_device(base);

    b2_lru_.push_front(B2VramEntry{key, d_mem, s1, s2, total});
    b2_map_[key] = b2_lru_.begin();
    b2_used_bytes_ += total;

    out_dw1 = base;
    out_dw2 = base + s1;
    out_dw3 = base + s1 + s2;
    return true;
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
    if (static_cast<std::size_t>(M) * K <= 16384) {
        const int kb = K / 32;
        for (int m = 0; m < M; ++m) {
            const float* xm = x + static_cast<std::size_t>(m) * K;
            uint8_t* qm = q_out + static_cast<std::size_t>(m) * K;
            float* sm = s_out + static_cast<std::size_t>(m) * kb;
            for (int b = 0; b < kb; ++b) {
                float amax = 1e-4f;
                for (int i = 0; i < 32; ++i) {
                    const float av = std::fabs(xm[b * 32 + i]);
                    if (av > amax) amax = av;
                }
                const uint8_t sb = hv41rq::pow2_ceil_ue8m0(amax, 1.0f / 448.0f);
                const float s = hv41rq::E8M0_TABLE[sb];
                sm[b] = s;
                const float inv_s = 1.0f / s;
                for (int i = 0; i < 32; ++i) {
                    const float v = xm[b * 32 + i] * inv_s;
                    if (std::isnan(v)) { qm[b * 32 + i] = 0x7Fu; continue; }
                    const uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
                    const float av = std::fabs(v);
                    if (av >= 448.0f) { qm[b * 32 + i] = static_cast<uint8_t>(sign | 0x7Eu); continue; }
                    if (av < 0.015625f) {
                        const float sc = av * 512.0f;
                        const float fl = std::floor(sc);
                        const float fr = sc - fl;
                        int m3 = static_cast<int>(fl);
                        if (fr > 0.5f || (fr == 0.5f && (m3 & 1) != 0)) ++m3;
                        qm[b * 32 + i] = (m3 >= 8) ? static_cast<uint8_t>(sign | 0x08u) : static_cast<uint8_t>(sign | static_cast<uint8_t>(m3));
                        continue;
                    }
                    const uint32_t u = std::bit_cast<uint32_t>(av);
                    int ef = static_cast<int>((u >> 23) & 0xFFu) - 127;
                    const uint32_t mf = u & 0x7FFFFFu;
                    uint32_t m3 = mf >> 20;
                    const uint32_t rem = mf & 0xFFFFFu;
                    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
                        ++m3;
                        if (m3 == 8u) { m3 = 0u; ++ef; }
                    }
                    const int e4 = ef + 7;
                    qm[b * 32 + i] = (e4 > 15 || (e4 == 15 && m3 == 7u))
                                         ? static_cast<uint8_t>(sign | 0x7Eu)
                                         : static_cast<uint8_t>(sign | static_cast<uint8_t>((e4 << 3) | static_cast<int>(m3)));
                }
            }
        }
        return;
    }
    const std::size_t si = static_cast<std::size_t>(StreamKind::Lane0);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t n_elem = static_cast<std::size_t>(M) * K;
    const std::size_t n_blk = static_cast<std::size_t>(M) * (K / 32);
    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(n_elem * sizeof(float)));
    auto* d_q = static_cast<uint8_t*>(scratch_[si].bufs[1].ensure(n_elem));
    auto* d_s = static_cast<float*>(scratch_[si].bufs[2].ensure(n_blk * sizeof(float)));
    HIP_CHECK(hipMemcpyAsync(d_x, x, n_elem * sizeof(float), hipMemcpyHostToDevice, st));
    hip_kernels::launch_act_quant_fp8(d_x, M, K, d_q, d_s, st);
    HIP_CHECK(hipMemcpyAsync(q_out, d_q, n_elem, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(s_out, d_s, n_blk * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::fp4_act_quant_inplace(float* x, int M, int K, int block_size, bool e4m3_scale) {
    if (static_cast<std::size_t>(M) * K <= 16384) {
        const int nb = K / block_size;
        constexpr float kE8M0Floor = 6.0f * 1.1754943508222875e-38f;
        constexpr float kE4M3Floor = 6.0f * 0.001953125f;
        for (int m = 0; m < M; ++m) {
            float* xm = x + static_cast<std::size_t>(m) * K;
            for (int b = 0; b < nb; ++b) {
                float* blk = xm + b * block_size;
                float amax = 0.0f;
                for (int i = 0; i < block_size; ++i) {
                    const float av = std::fabs(blk[i]);
                    if (av > amax) amax = av;
                }
                float s_half = 1.0f;
                if (!e4m3_scale) {
                    amax = std::max(amax, kE8M0Floor);
                    const uint8_t sb = hv41rq::pow2_ceil_ue8m0(amax, 1.0f / 12.0f);
                    s_half = hv41rq::E8M0_TABLE[sb];
                } else {
                    amax = std::max(amax, kE4M3Floor);
                    const float v = amax / 6.0f;
                    uint8_t sb = 0;
                    if (v >= 448.0f) { sb = 0x7Eu; }
                    else if (v < 0.015625f) {
                        const float sc = v * 512.0f;
                        const float fl = std::floor(sc);
                        const float fr = sc - fl;
                        int m3 = static_cast<int>(fl);
                        if (fr > 0.5f || (fr == 0.5f && (m3 & 1) != 0)) ++m3;
                        sb = (m3 >= 8) ? 0x08u : static_cast<uint8_t>(m3);
                    } else {
                        const uint32_t u = std::bit_cast<uint32_t>(v);
                        int ef = static_cast<int>((u >> 23) & 0xFFu) - 127;
                        const uint32_t mf = u & 0x7FFFFFu;
                        uint32_t m3 = mf >> 20;
                        const uint32_t rem = mf & 0xFFFFFu;
                        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
                            ++m3;
                            if (m3 == 8u) { m3 = 0u; ++ef; }
                        }
                        const int e4 = ef + 7;
                        sb = (e4 > 15 || (e4 == 15 && m3 == 7u)) ? 0x7Eu : static_cast<uint8_t>((e4 << 3) | static_cast<int>(m3));
                    }
                    const float s_full = std::max(hv41rq::E4M3_TABLE[sb], 0.001953125f);
                    s_half = 0.5f * s_full;
                }
                const float inv_s = 1.0f / s_half;
                for (int i = 0; i < block_size; ++i) {
                    blk[i] = hv41rq::ties_to_even_e2m1_round(blk[i] * inv_s) * s_half;
                }
            }
        }
        return;
    }
    const std::size_t si = static_cast<std::size_t>(StreamKind::Lane0);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t n_elem = static_cast<std::size_t>(M) * K;
    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(n_elem * sizeof(float)));
    HIP_CHECK(hipMemcpyAsync(d_x, x, n_elem * sizeof(float), hipMemcpyHostToDevice, st));
    hip_kernels::launch_fp4_act_quant_inplace(d_x, M, K, block_size, e4m3_scale, st);
    HIP_CHECK(hipMemcpyAsync(x, d_x, n_elem * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::linear_fp8(const uint8_t* a_q, const float* a_s,
                            const uint8_t* w_q, const float* w_s,
                            int M, int N, int K, float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    const std::size_t nb = (static_cast<std::size_t>(N) + 31) / 32;
    const std::size_t wq_bytes = static_cast<std::size_t>(N) * K;
    const std::size_t ws_bytes = nb * kb * sizeof(float);

    auto* d_aq = static_cast<uint8_t*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(M) * K));
    auto* d_as = static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(M) * kb * sizeof(float)));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(M) * N * sizeof(float)));

    HIP_CHECK(hipMemcpyAsync(d_aq, a_q, static_cast<std::size_t>(M) * K, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_as, a_s, static_cast<std::size_t>(M) * kb * sizeof(float), hipMemcpyHostToDevice, st));

    const uint8_t* d_wq = nullptr;
    const float* d_ws = nullptr;
    if (!get_or_upload_dense(w_q, wq_bytes, w_s, ws_bytes, streams_[si], d_wq, d_ws)) {
        auto* tmp_wq = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(wq_bytes));
        auto* tmp_ws = static_cast<float*>(scratch_[si].bufs[4].ensure(ws_bytes));
        HIP_CHECK(hipMemcpyAsync(tmp_wq, w_q, wq_bytes, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(tmp_ws, w_s, ws_bytes, hipMemcpyHostToDevice, st));
        d_wq = tmp_wq;
        d_ws = tmp_ws;
    }

    hip_kernels::launch_linear_fp8(d_aq, d_as, d_wq, d_ws, M, N, K, d_out, st);
    HIP_CHECK(hipMemcpyAsync(out, d_out, static_cast<std::size_t>(M) * N * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::linear_fp8_f32(const float* x,
                                const uint8_t* w_q, const float* w_s,
                                int M, int N, int K, float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    const std::size_t nb = (static_cast<std::size_t>(N) + 31) / 32;
    const std::size_t wq_bytes = static_cast<std::size_t>(N) * K;
    const std::size_t ws_bytes = nb * kb * sizeof(float);

    const std::size_t x_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
    auto* d_x = static_cast<float*>(scratch_[si].bufs[5].ensure(x_bytes));
    auto* d_aq = static_cast<uint8_t*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(M) * K));
    auto* d_as = static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(M) * kb * sizeof(float)));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[2].ensure(out_bytes));

    if (x_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_h2d.ensure(x_bytes)) {
            std::memcpy(p, x, x_bytes);
            HIP_CHECK(hipMemcpyAsync(d_x, p, x_bytes, hipMemcpyHostToDevice, st));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
    }
    hip_kernels::launch_act_quant_fp8(d_x, M, K, d_aq, d_as, st);

    const uint8_t* d_wq = nullptr;
    const float* d_ws = nullptr;
    if (!get_or_upload_dense(w_q, wq_bytes, w_s, ws_bytes, streams_[si], d_wq, d_ws)) {
        auto* tmp_wq = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(wq_bytes));
        auto* tmp_ws = static_cast<float*>(scratch_[si].bufs[4].ensure(ws_bytes));
        HIP_CHECK(hipMemcpyAsync(tmp_wq, w_q, wq_bytes, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(tmp_ws, w_s, ws_bytes, hipMemcpyHostToDevice, st));
        d_wq = tmp_wq;
        d_ws = tmp_ws;
    }

    hip_kernels::launch_linear_fp8(d_aq, d_as, d_wq, d_ws, M, N, K, d_out, st);
    if (out_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_d2h.ensure(out_bytes)) {
            HIP_CHECK(hipMemcpyAsync(p, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
            std::memcpy(out, p, out_bytes);
        } else {
            HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
    }
}

void HipBackend::grouped_wo_a_fp8_f32(const float* x,
                                      const uint8_t* w_q, const float* w_s,
                                      int M, int G, int out_g, int in_g, float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const int total_in = G * in_g;
    const int total_out = G * out_g;
    const std::size_t kb_g = static_cast<std::size_t>(in_g) / 32;
    const std::size_t nb_g = (static_cast<std::size_t>(out_g) + 31) / 32;
    const std::size_t wq_bytes = static_cast<std::size_t>(total_out) * in_g;
    const std::size_t ws_bytes = static_cast<std::size_t>(G) * nb_g * kb_g * sizeof(float);

    const std::size_t x_bytes = static_cast<std::size_t>(M) * total_in * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(M) * total_out * sizeof(float);
    auto* d_x = static_cast<float*>(scratch_[si].bufs[5].ensure(x_bytes));
    auto* d_aq = static_cast<uint8_t*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(M) * total_in));
    auto* d_as = static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(M) * G * kb_g * sizeof(float)));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[2].ensure(out_bytes));

    if (x_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_h2d.ensure(x_bytes)) {
            std::memcpy(p, x, x_bytes);
            HIP_CHECK(hipMemcpyAsync(d_x, p, x_bytes, hipMemcpyHostToDevice, st));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
    }
    hip_kernels::launch_act_quant_fp8(d_x, M, total_in, d_aq, d_as, st);

    const uint8_t* d_wq = nullptr;
    const float* d_ws = nullptr;
    if (!get_or_upload_dense(w_q, wq_bytes, w_s, ws_bytes, streams_[si], d_wq, d_ws)) {
        auto* tmp_wq = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(wq_bytes));
        auto* tmp_ws = static_cast<float*>(scratch_[si].bufs[4].ensure(ws_bytes));
        HIP_CHECK(hipMemcpyAsync(tmp_wq, w_q, wq_bytes, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(tmp_ws, w_s, ws_bytes, hipMemcpyHostToDevice, st));
        d_wq = tmp_wq;
        d_ws = tmp_ws;
    }

    hip_kernels::launch_grouped_wo_a_fp8(d_aq, d_as, d_wq, d_ws, M, G, out_g, in_g, d_out, st);
    if (out_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_d2h.ensure(out_bytes)) {
            HIP_CHECK(hipMemcpyAsync(p, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
            std::memcpy(out, p, out_bytes);
        } else {
            HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
    }
}

void HipBackend::linear_f32(const float* x, const float* w,
                            int M, int N, int K, float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const std::size_t x_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(x_bytes));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[2].ensure(out_bytes));
    if (x_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_h2d.ensure(x_bytes)) {
            std::memcpy(p, x, x_bytes);
            HIP_CHECK(hipMemcpyAsync(d_x, p, x_bytes, hipMemcpyHostToDevice, st));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
    }

    const void* d_w = nullptr;
    bool is_bf16 = false;
    if (!get_or_upload_f32(w, N, K, streams_[si], d_w, is_bf16)) {
        const std::size_t w_bytes = static_cast<std::size_t>(N) * K * sizeof(float);
        auto* tmp_w = static_cast<float*>(scratch_[si].bufs[3].ensure(w_bytes));
        HIP_CHECK(hipMemcpyAsync(tmp_w, w, w_bytes, hipMemcpyHostToDevice, st));
        d_w = tmp_w;
        is_bf16 = false;
    }
    if (is_bf16) {
        hip_kernels::launch_linear_bf16(d_x, static_cast<const uint16_t*>(d_w), M, N, K, d_out, st);
    } else {
        hip_kernels::launch_linear_f32(d_x, static_cast<const float*>(d_w), M, N, K, d_out, st);
    }
    if (out_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_d2h.ensure(out_bytes)) {
            HIP_CHECK(hipMemcpyAsync(p, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
            std::memcpy(out, p, out_bytes);
        } else {
            HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
    }
}

bool HipBackend::linear_fp8_wmma(const uint8_t* a_q, const float* a_s,
                                 const uint8_t* w_q, const float* w_s,
                                 int M, int N, int K, float* out, StreamKind stream) {
    if (M < 16 || gcn_arch_.find("gfx12") == std::string::npos) {
        linear_fp8(a_q, a_s, w_q, w_s, M, N, K, out, stream);
        return false;
    }
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    const std::size_t nb = (static_cast<std::size_t>(N) + 31) / 32;
    const std::size_t wq_bytes = static_cast<std::size_t>(N) * K;
    const std::size_t ws_bytes = nb * kb * sizeof(float);

    auto* d_aq = static_cast<uint8_t*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(M) * K));
    auto* d_as = static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(M) * kb * sizeof(float)));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(M) * N * sizeof(float)));

    HIP_CHECK(hipMemcpyAsync(d_aq, a_q, static_cast<std::size_t>(M) * K, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_as, a_s, static_cast<std::size_t>(M) * kb * sizeof(float), hipMemcpyHostToDevice, st));

    const uint8_t* d_wq = nullptr;
    const float* d_ws = nullptr;
    if (!get_or_upload_dense(w_q, wq_bytes, w_s, ws_bytes, streams_[si], d_wq, d_ws)) {
        auto* tmp_wq = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(wq_bytes));
        auto* tmp_ws = static_cast<float*>(scratch_[si].bufs[4].ensure(ws_bytes));
        HIP_CHECK(hipMemcpyAsync(tmp_wq, w_q, wq_bytes, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(tmp_ws, w_s, ws_bytes, hipMemcpyHostToDevice, st));
        d_wq = tmp_wq;
        d_ws = tmp_ws;
    }

    const bool used_wmma = hip_kernels::launch_linear_fp8_wmma(
        d_aq, d_as, d_wq, d_ws, M, N, K, d_out, st);
    if (!used_wmma) {
        hip_kernels::launch_linear_fp8(d_aq, d_as, d_wq, d_ws, M, N, K, d_out, st);
    }
    HIP_CHECK(hipMemcpyAsync(out, d_out, static_cast<std::size_t>(M) * N * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
    return used_wmma;
}

void HipBackend::expert_fp4_swiglu(const float* x, int M, int D, int FF,
                                   const uint8_t* w1_c, const uint8_t* w1_s,
                                   const uint8_t* w2_c, const uint8_t* w2_s,
                                   const uint8_t* w3_c, const uint8_t* w3_s,
                                   const float* route_w, float swiglu_limit,
                                   float* out, StreamKind stream) {
    expert_fp4_swiglu_keyed(0, x, M, D, FF, w1_c, w1_s, w2_c, w2_s, w3_c, w3_s,
                            route_w, swiglu_limit, out, stream);
}

void HipBackend::expert_fp4_swiglu_keyed(uint64_t cache_key,
                                         const float* x, int M, int D, int FF,
                                         const uint8_t* w1_c, const uint8_t* w1_s,
                                         const uint8_t* w2_c, const uint8_t* w2_s,
                                         const uint8_t* w3_c, const uint8_t* w3_s,
                                         const float* route_w, float swiglu_limit,
                                         float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const std::size_t w1c_b = static_cast<std::size_t>(FF) * (D / 2);
    const std::size_t w1s_b = static_cast<std::size_t>(FF) * (D / 32);
    const std::size_t w2c_b = static_cast<std::size_t>(D) * (FF / 2);
    const std::size_t w2s_b = static_cast<std::size_t>(D) * (FF / 32);

    const std::size_t x_bytes = static_cast<std::size_t>(M) * D * sizeof(float);
    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(x_bytes));
    auto* d_rw = route_w ? static_cast<float*>(scratch_[si].bufs[7].ensure(static_cast<std::size_t>(M) * sizeof(float))) : nullptr;
    auto* d_hidden = static_cast<float*>(scratch_[si].bufs[8].ensure(static_cast<std::size_t>(M) * FF * sizeof(float)));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[9].ensure(x_bytes));

    if (x_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_h2d.ensure(x_bytes)) {
            std::memcpy(p, x, x_bytes);
            HIP_CHECK(hipMemcpyAsync(d_x, p, x_bytes, hipMemcpyHostToDevice, st));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
    }
    if (route_w) {
        HIP_CHECK(hipMemcpyAsync(d_rw, route_w, static_cast<std::size_t>(M) * sizeof(float), hipMemcpyHostToDevice, st));
    }

    const uint8_t *d_w1c = nullptr, *d_w1s = nullptr, *d_w2c = nullptr, *d_w2s = nullptr, *d_w3c = nullptr, *d_w3s = nullptr;
    if (!get_or_upload_fp4(cache_key, w1_c, w1_s, w2_c, w2_s, w3_c, w3_s,
                           w1c_b, w1s_b, w2c_b, w2s_b, streams_[si],
                           d_w1c, d_w1s, d_w2c, d_w2s, d_w3c, d_w3s)) {
        auto* t1c = static_cast<uint8_t*>(scratch_[si].bufs[1].ensure(w1c_b));
        auto* t1s = static_cast<uint8_t*>(scratch_[si].bufs[2].ensure(w1s_b));
        auto* t2c = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(w2c_b));
        auto* t2s = static_cast<uint8_t*>(scratch_[si].bufs[4].ensure(w2s_b));
        auto* t3c = static_cast<uint8_t*>(scratch_[si].bufs[5].ensure(w1c_b));
        auto* t3s = static_cast<uint8_t*>(scratch_[si].bufs[6].ensure(w1s_b));
        HIP_CHECK(hipMemcpyAsync(t1c, w1_c, w1c_b, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(t1s, w1_s, w1s_b, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(t2c, w2_c, w2c_b, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(t2s, w2_s, w2s_b, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(t3c, w3_c, w1c_b, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(t3s, w3_s, w1s_b, hipMemcpyHostToDevice, st));
        d_w1c = t1c; d_w1s = t1s; d_w2c = t2c; d_w2s = t2s; d_w3c = t3c; d_w3s = t3s;
    }

    hip_kernels::launch_expert_fp4_swiglu(d_x, M, D, FF, d_w1c, d_w1s,
                                          d_w2c, d_w2s, d_w3c, d_w3s,
                                          d_rw, swiglu_limit, d_hidden, d_out, st);
    if (x_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_d2h.ensure(x_bytes)) {
            HIP_CHECK(hipMemcpyAsync(p, d_out, x_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
            std::memcpy(out, p, x_bytes);
        } else {
            HIP_CHECK(hipMemcpyAsync(out, d_out, x_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(out, d_out, x_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
    }
}

void HipBackend::expert_b2_swiglu(const float* x, int M, int D, int FF,
                                  const uint8_t* b2_w1, const uint8_t* b2_w2,
                                  const uint8_t* b2_w3, const float* route_w,
                                  float swiglu_limit, float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t s1 = hv41b2::section_bytes(static_cast<uint32_t>(FF), static_cast<uint32_t>(D));
    const std::size_t s2 = hv41b2::section_bytes(static_cast<uint32_t>(D), static_cast<uint32_t>(FF));

    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(M) * D * sizeof(float)));
    auto* d_rw = route_w ? static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(M) * sizeof(float))) : nullptr;
    auto* d_hidden = static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(M) * FF * sizeof(float)));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[3].ensure(static_cast<std::size_t>(M) * D * sizeof(float)));

    HIP_CHECK(hipMemcpyAsync(d_x, x, static_cast<std::size_t>(M) * D * sizeof(float), hipMemcpyHostToDevice, st));
    if (route_w) {
        HIP_CHECK(hipMemcpyAsync(d_rw, route_w, static_cast<std::size_t>(M) * sizeof(float), hipMemcpyHostToDevice, st));
    }

    const uint8_t* d_w1 = nullptr;
    const uint8_t* d_w2 = nullptr;
    const uint8_t* d_w3 = nullptr;
    if (!get_or_upload_b2(b2_w1, b2_w2, b2_w3, s1, s2, streams_[si], d_w1, d_w2, d_w3)) {
        auto* t1 = static_cast<uint8_t*>(scratch_[si].bufs[4].ensure(s1));
        auto* t2 = static_cast<uint8_t*>(scratch_[si].bufs[5].ensure(s2));
        auto* t3 = static_cast<uint8_t*>(scratch_[si].bufs[6].ensure(s1));
        HIP_CHECK(hipMemcpyAsync(t1, b2_w1, s1, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(t2, b2_w2, s2, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(t3, b2_w3, s1, hipMemcpyHostToDevice, st));
        d_w1 = t1;
        d_w2 = t2;
        d_w3 = t3;
    }

    hip_kernels::launch_expert_b2_swiglu(d_x, M, D, FF, d_w1, d_w2, d_w3,
                                         d_rw, swiglu_limit, d_hidden, d_out, st);
    HIP_CHECK(hipMemcpyAsync(out, d_out, static_cast<std::size_t>(M) * D * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::expert_b2_swiglu_batch(const B2ExpertTask* tasks, int n_tasks,
                                        int M_tot, int D, int FF, float swiglu_limit,
                                        float* out_accum, StreamKind stream) {
    if (n_tasks <= 0 || M_tot <= 0) return;
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t s1 = hv41b2::section_bytes(static_cast<uint32_t>(FF), static_cast<uint32_t>(D));
    const std::size_t s2 = hv41b2::section_bytes(static_cast<uint32_t>(D), static_cast<uint32_t>(FF));

    const std::size_t out_bytes = static_cast<std::size_t>(M_tot) * D * sizeof(float);
    auto* d_out_accum = static_cast<float*>(scratch_[si].bufs[3].ensure(out_bytes));

    const std::size_t b2_total = s1 + s2 + s1;
    const int max_ring_slots = std::min(n_tasks, 8);
    const std::size_t copy_si = static_cast<std::size_t>(StreamKind::Copy);
    std::unique_lock<std::mutex> plk(scratch_[copy_si].mu);
    auto* ring_base = static_cast<uint8_t*>(
        (b2_total >= std::size_t(1024) * 1024 && max_ring_slots > 0)
            ? scratch_[copy_si].pinned_h2d.ensure(static_cast<std::size_t>(max_ring_slots) * b2_total)
            : nullptr);
    if (!ring_base) {
        plk.unlock();
    }

    // Fast path for M_tot == 1: 1 x upload, 1 descriptor upload, 2 kernel launches total!
    bool all_m1 = (M_tot == 1 && n_tasks <= 32);
    if (all_m1) {
        for (int t = 0; t < n_tasks; ++t) {
            if (tasks[t].M_e != 1 || tasks[t].tok_ids[0] != 0) {
                all_m1 = false;
                break;
            }
        }
    }
    if (all_m1) {
        struct B2BatchedM1DescHost {
            const uint8_t* b2_w1;
            const uint8_t* b2_w2;
            const uint8_t* b2_w3;
            float route_w;
        };
        std::vector<B2BatchedM1DescHost> h_descs;
        h_descs.reserve(static_cast<std::size_t>(n_tasks));
        int ring_used = 0;
        bool all_cached_in_vram = true;
        for (int t = 0; t < n_tasks; ++t) {
            const auto& tk = tasks[t];
            const uint8_t* d_w1 = nullptr;
            const uint8_t* d_w2 = nullptr;
            const uint8_t* d_w3 = nullptr;
            uint8_t* pslot = nullptr;
            if (ring_base) {
                if (ring_used == max_ring_slots) {
                    HIP_CHECK(hipStreamSynchronize(st));
                    ring_used = 0;
                }
                pslot = ring_base + static_cast<std::size_t>(ring_used++) * b2_total;
            }
            if (!get_or_upload_b2(tk.b2_w1, tk.b2_w2, tk.b2_w3, s1, s2, streams_[si], d_w1, d_w2, d_w3, pslot)) {
                all_cached_in_vram = false;
                break;
            }
            h_descs.push_back(B2BatchedM1DescHost{d_w1, d_w2, d_w3, tk.route_w[0]});
        }
        if (all_cached_in_vram && !h_descs.empty()) {
            auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(D) * sizeof(float)));
            auto* d_hidden_all = static_cast<float*>(scratch_[si].bufs[2].ensure(
                static_cast<std::size_t>(n_tasks) * FF * sizeof(float)));
            const std::size_t desc_bytes = h_descs.size() * sizeof(B2BatchedM1DescHost);
            auto* d_descs = scratch_[si].bufs[7].ensure(desc_bytes);
            HIP_CHECK(hipMemcpyAsync(d_x, tasks[0].x, static_cast<std::size_t>(D) * sizeof(float), hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(d_descs, h_descs.data(), desc_bytes, hipMemcpyHostToDevice, st));
            hip_kernels::launch_expert_b2_swiglu_batched_m1(
                d_x, d_descs, static_cast<int>(h_descs.size()), D, FF, swiglu_limit, d_hidden_all, d_out_accum, st);
            HIP_CHECK(hipMemcpyAsync(out_accum, d_out_accum, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
            return;
        }
    }

    HIP_CHECK(hipMemsetAsync(d_out_accum, 0, out_bytes, st));

    int max_me = 1;
    for (int t = 0; t < n_tasks; ++t) {
        if (tasks[t].M_e > max_me) max_me = tasks[t].M_e;
    }
    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(max_me) * D * sizeof(float)));
    auto* d_rw = static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(max_me) * sizeof(float)));
    auto* d_hidden = static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(max_me) * FF * sizeof(float)));
    auto* d_toks = static_cast<int*>(scratch_[si].bufs[7].ensure(static_cast<std::size_t>(max_me) * sizeof(int)));

    int ring_used = 0;
    for (int t = 0; t < n_tasks; ++t) {
        const auto& tk = tasks[t];
        if (tk.M_e <= 0) continue;
        HIP_CHECK(hipMemcpyAsync(d_x, tk.x, static_cast<std::size_t>(tk.M_e) * D * sizeof(float), hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_rw, tk.route_w, static_cast<std::size_t>(tk.M_e) * sizeof(float), hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_toks, tk.tok_ids, static_cast<std::size_t>(tk.M_e) * sizeof(int), hipMemcpyHostToDevice, st));

        const uint8_t* d_w1 = nullptr;
        const uint8_t* d_w2 = nullptr;
        const uint8_t* d_w3 = nullptr;
        uint8_t* pslot = nullptr;
        if (ring_base) {
            if (ring_used == max_ring_slots) {
                HIP_CHECK(hipStreamSynchronize(st));
                ring_used = 0;
            }
            pslot = ring_base + static_cast<std::size_t>(ring_used++) * b2_total;
        }
        if (!get_or_upload_b2(tk.b2_w1, tk.b2_w2, tk.b2_w3, s1, s2, streams_[si], d_w1, d_w2, d_w3, pslot)) {
            auto* t1 = static_cast<uint8_t*>(scratch_[si].bufs[4].ensure(s1));
            auto* t2 = static_cast<uint8_t*>(scratch_[si].bufs[5].ensure(s2));
            auto* t3 = static_cast<uint8_t*>(scratch_[si].bufs[6].ensure(s1));
            HIP_CHECK(hipMemcpyAsync(t1, tk.b2_w1, s1, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(t2, tk.b2_w2, s2, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(t3, tk.b2_w3, s1, hipMemcpyHostToDevice, st));
            d_w1 = t1;
            d_w2 = t2;
            d_w3 = t3;
        }
        hip_kernels::launch_expert_b2_swiglu_accum(d_x, tk.M_e, D, FF, d_w1, d_w2, d_w3,
                                                   d_rw, d_toks, swiglu_limit, d_hidden, d_out_accum, st);
    }

    HIP_CHECK(hipMemcpyAsync(out_accum, d_out_accum, out_bytes, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::set_plv1_lut(const uint8_t* lut_1365x16, std::size_t bytes) {
    if (!lut_1365x16 || bytes == 0) return;
    if (d_plv1_lut_) {
        (void)hipFree(d_plv1_lut_);
        d_plv1_lut_ = nullptr;
        plv1_lut_bytes_ = 0;
    }
    HIP_CHECK(hipMalloc(&d_plv1_lut_, bytes));
    HIP_CHECK(hipMemcpy(d_plv1_lut_, lut_1365x16, bytes, hipMemcpyHostToDevice));
    plv1_lut_bytes_ = bytes;
}

bool HipBackend::restore_plv1_matrix_gpu(const uint8_t* b2sec, std::size_t b2_bytes,
                                         const uint8_t* plsec, std::size_t pl_bytes,
                                         uint32_t N, uint32_t K,
                                         uint8_t* out_codes, uint8_t* out_scales,
                                         StreamKind stream) {
    if (!d_plv1_lut_ || !b2sec || !plsec || !out_codes) return false;
    hv41pl::SecHdr hdr{};
    std::memcpy(&hdr, plsec, sizeof(hdr));
    if (std::memcmp(hdr.magic, hv41pl::SEC_MAGIC, 8) != 0) return false;

    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const std::size_t code_bytes = static_cast<std::size_t>(N) * (K / 2);
    const std::size_t scale_bytes = static_cast<std::size_t>(N) * (K / 32);
    auto* d_b2 = static_cast<uint8_t*>(scratch_[si].bufs[0].ensure(b2_bytes));
    auto* d_pl = static_cast<uint8_t*>(scratch_[si].bufs[1].ensure(pl_bytes));
    auto* d_c = static_cast<uint8_t*>(scratch_[si].bufs[2].ensure(code_bytes));
    auto* d_s = out_scales ? static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(scale_bytes)) : nullptr;

    HIP_CHECK(hipMemcpyAsync(d_b2, b2sec, b2_bytes, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_pl, plsec, pl_bytes, hipMemcpyHostToDevice, st));
    hip_kernels::launch_restore_plv1_matrix(
        d_b2, d_pl, static_cast<const uint8_t*>(d_plv1_lut_),
        N, K, hdr.zero_sign, hdr.field_off, hdr.table_off, hdr.patch_off, d_c, d_s, st);
    HIP_CHECK(hipMemcpyAsync(out_codes, d_c, code_bytes, hipMemcpyDeviceToHost, st));
    if (out_scales) {
        HIP_CHECK(hipMemcpyAsync(out_scales, d_s, scale_bytes, hipMemcpyDeviceToHost, st));
    }
    HIP_CHECK(hipStreamSynchronize(st));
    return true;
}

bool HipBackend::expert_b2_plv1_swiglu_batch(const B2Plv1ExpertTask* tasks, int n_tasks,
                                             int M_tot, int D, int FF, float swiglu_limit,
                                             float* out_accum, StreamKind stream) {
    if (!d_plv1_lut_ || n_tasks <= 0 || M_tot <= 0) return false;
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const std::size_t s1 = hv41b2::section_bytes(static_cast<uint32_t>(FF), static_cast<uint32_t>(D));
    const std::size_t s2 = hv41b2::section_bytes(static_cast<uint32_t>(D), static_cast<uint32_t>(FF));
    const std::size_t b2_total = s1 + s2 + s1;
    const std::size_t out_bytes = static_cast<std::size_t>(M_tot) * D * sizeof(float);

    int max_me = 1;
    std::size_t max_pl_total = 0;
    for (int t = 0; t < n_tasks; ++t) {
        if (tasks[t].M_e > max_me) max_me = tasks[t].M_e;
        const std::size_t pt = tasks[t].pl_w1_bytes + tasks[t].pl_w2_bytes + tasks[t].pl_w3_bytes;
        if (pt > max_pl_total) max_pl_total = pt;
    }

    const std::size_t w1c_b = static_cast<std::size_t>(FF) * (D / 2);
    const std::size_t w1s_b = static_cast<std::size_t>(FF) * (D / 32);
    const std::size_t w2c_b = static_cast<std::size_t>(D) * (FF / 2);
    const std::size_t w2s_b = static_cast<std::size_t>(D) * (FF / 32);

    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(max_me) * D * sizeof(float)));
    auto* d_rw = static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(max_me) * sizeof(float)));
    auto* d_hidden = static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(max_me) * FF * sizeof(float)));
    auto* d_out_accum = static_cast<float*>(scratch_[si].bufs[3].ensure(out_bytes));
    auto* d_pl = static_cast<uint8_t*>(scratch_[si].bufs[4].ensure(max_pl_total));
    auto* d_toks = static_cast<int*>(scratch_[si].bufs[7].ensure(static_cast<std::size_t>(max_me) * sizeof(int)));
    auto* d_w1c = static_cast<uint8_t*>(scratch_[si].bufs[8].ensure(w1c_b));
    auto* d_w1s = static_cast<uint8_t*>(scratch_[si].bufs[9].ensure(w1s_b));
    auto* d_w2c = static_cast<uint8_t*>(scratch_[si].bufs[10].ensure(w2c_b));
    auto* d_w2s = static_cast<uint8_t*>(scratch_[si].bufs[11].ensure(w2s_b));
    auto* d_w3c = static_cast<uint8_t*>(scratch_[si].bufs[12].ensure(w1c_b));
    auto* d_w3s = static_cast<uint8_t*>(scratch_[si].bufs[13].ensure(w1s_b));

    HIP_CHECK(hipMemsetAsync(d_out_accum, 0, out_bytes, st));

    // Pinned staging ring for plv1 H2D (4 slots avoids mid-batch sync on most batches).
    const int pl_ring_slots = std::min(n_tasks, 4);
    auto* pl_ring = static_cast<uint8_t*>(
        (max_pl_total >= 32768 && pl_ring_slots > 0)
            ? scratch_[si].pinned_h2d.ensure(static_cast<std::size_t>(pl_ring_slots) * max_pl_total)
            : nullptr);
    int pl_ring_used = 0;

    // Pinned staging ring for any cold b2 misses (8 slots avoids mid-batch sync).
    const int b2_ring_slots = std::min(n_tasks, 8);
    const std::size_t copy_si = static_cast<std::size_t>(StreamKind::Copy);
    std::unique_lock<std::mutex> plk(scratch_[copy_si].mu);
    auto* b2_ring = static_cast<uint8_t*>(
        (b2_total >= std::size_t(1024) * 1024 && b2_ring_slots > 0)
            ? scratch_[copy_si].pinned_h2d.ensure(static_cast<std::size_t>(b2_ring_slots) * b2_total)
            : nullptr);
    if (!b2_ring) plk.unlock();
    int b2_ring_used = 0;

    const auto* d_lut = static_cast<const uint8_t*>(d_plv1_lut_);

    for (int t = 0; t < n_tasks; ++t) {
        const auto& tk = tasks[t];
        if (tk.M_e <= 0 || !tk.b2_w1 || !tk.pl_w1 || !tk.pl_w2 || !tk.pl_w3) continue;

        hv41pl::SecHdr h1{}, h2{}, h3{};
        std::memcpy(&h1, tk.pl_w1, sizeof(h1));
        std::memcpy(&h2, tk.pl_w2, sizeof(h2));
        std::memcpy(&h3, tk.pl_w3, sizeof(h3));

        // 1. Get b2 weights from 16 GiB VRAM cache (100% hit on warm experts!).
        const uint8_t *d_b2_1 = nullptr, *d_b2_2 = nullptr, *d_b2_3 = nullptr;
        uint8_t* b2_pslot = nullptr;
        if (b2_ring) {
            if (b2_ring_used == b2_ring_slots) {
                HIP_CHECK(hipStreamSynchronize(st));
                b2_ring_used = 0;
                pl_ring_used = 0;
            }
            b2_pslot = b2_ring + static_cast<std::size_t>(b2_ring_used++) * b2_total;
        }
        if (!get_or_upload_b2(tk.b2_w1, tk.b2_w2, tk.b2_w3, s1, s2, streams_[si],
                              d_b2_1, d_b2_2, d_b2_3, b2_pslot)) {
            auto* tb2 = static_cast<uint8_t*>(scratch_[si].bufs[5].ensure(b2_total));
            HIP_CHECK(hipMemcpyAsync(tb2, tk.b2_w1, s1, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(tb2 + s1, tk.b2_w2, s2, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(tb2 + s1 + s2, tk.b2_w3, s1, hipMemcpyHostToDevice, st));
            d_b2_1 = tb2; d_b2_2 = tb2 + s1; d_b2_3 = tb2 + s1 + s2;
        }

        // 2. Upload plv1 record via pinned ring (no per-expert sync!).
        const std::size_t pt = tk.pl_w1_bytes + tk.pl_w2_bytes + tk.pl_w3_bytes;
        if (pl_ring) {
            if (pl_ring_used == pl_ring_slots) {
                HIP_CHECK(hipStreamSynchronize(st));
                pl_ring_used = 0;
                b2_ring_used = 0;
            }
            uint8_t* pslot = pl_ring + static_cast<std::size_t>(pl_ring_used++) * max_pl_total;
            if (tk.pl_w2 == tk.pl_w1 + tk.pl_w1_bytes && tk.pl_w3 == tk.pl_w2 + tk.pl_w2_bytes) {
                std::memcpy(pslot, tk.pl_w1, pt);
            } else {
                std::memcpy(pslot, tk.pl_w1, tk.pl_w1_bytes);
                std::memcpy(pslot + tk.pl_w1_bytes, tk.pl_w2, tk.pl_w2_bytes);
                std::memcpy(pslot + tk.pl_w1_bytes + tk.pl_w2_bytes, tk.pl_w3, tk.pl_w3_bytes);
            }
            HIP_CHECK(hipMemcpyAsync(d_pl, pslot, pt, hipMemcpyHostToDevice, st));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_pl, tk.pl_w1, tk.pl_w1_bytes, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(d_pl + tk.pl_w1_bytes, tk.pl_w2, tk.pl_w2_bytes, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(d_pl + tk.pl_w1_bytes + tk.pl_w2_bytes, tk.pl_w3, tk.pl_w3_bytes, hipMemcpyHostToDevice, st));
        }

        // 3. Restore exact FP4 codes & scales directly in VRAM scratch!
        const uint8_t* d_pl1 = d_pl;
        const uint8_t* d_pl2 = d_pl + tk.pl_w1_bytes;
        const uint8_t* d_pl3 = d_pl2 + tk.pl_w2_bytes;
        hip_kernels::launch_restore_plv1_matrix(
            d_b2_1, d_pl1, d_lut, static_cast<uint32_t>(FF), static_cast<uint32_t>(D),
            h1.zero_sign, h1.field_off, h1.table_off, h1.patch_off, d_w1c, d_w1s, st);
        hip_kernels::launch_restore_plv1_matrix(
            d_b2_2, d_pl2, d_lut, static_cast<uint32_t>(D), static_cast<uint32_t>(FF),
            h2.zero_sign, h2.field_off, h2.table_off, h2.patch_off, d_w2c, d_w2s, st);
        hip_kernels::launch_restore_plv1_matrix(
            d_b2_3, d_pl3, d_lut, static_cast<uint32_t>(FF), static_cast<uint32_t>(D),
            h3.zero_sign, h3.field_off, h3.table_off, h3.patch_off, d_w3c, d_w3s, st);

        // 4. Upload small x, rw, toks and run exact FP4 SwiGLU accumulating into d_out_accum!
        HIP_CHECK(hipMemcpyAsync(d_x, tk.x, static_cast<std::size_t>(tk.M_e) * D * sizeof(float), hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_rw, tk.route_w, static_cast<std::size_t>(tk.M_e) * sizeof(float), hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_toks, tk.tok_ids, static_cast<std::size_t>(tk.M_e) * sizeof(int), hipMemcpyHostToDevice, st));
        hip_kernels::launch_expert_fp4_swiglu_accum(
            d_x, tk.M_e, D, FF, d_w1c, d_w1s, d_w2c, d_w2s, d_w3c, d_w3s,
            d_rw, d_toks, swiglu_limit, d_hidden, d_out_accum, st);
    }

    HIP_CHECK(hipMemcpyAsync(out_accum, d_out_accum, out_bytes, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
    return true;
}

bool HipBackend::expert_fp4_swiglu_batch(const Fp4ExpertTask* tasks, int n_tasks,
                                         int M_tot, int D, int FF, float swiglu_limit,
                                         float* out_accum, StreamKind stream) {
    if (n_tasks <= 0 || M_tot <= 0) return true;
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const std::size_t out_bytes = static_cast<std::size_t>(M_tot) * D * sizeof(float);
    const std::size_t w1c_b = static_cast<std::size_t>(FF) * (D / 2);
    const std::size_t w1s_b = static_cast<std::size_t>(FF) * (D / 32);
    const std::size_t w2c_b = static_cast<std::size_t>(D) * (FF / 2);
    const std::size_t w2s_b = static_cast<std::size_t>(D) * (FF / 32);
    const std::size_t fp4_total = 2 * (w1c_b + w1s_b) + w2c_b + w2s_b;

    int max_me = 1;
    for (int t = 0; t < n_tasks; ++t) {
        if (tasks[t].M_e > max_me) max_me = tasks[t].M_e;
    }

    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(max_me) * D * sizeof(float)));
    auto* d_rw = static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(max_me) * sizeof(float)));
    auto* d_hidden = static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(max_me) * FF * sizeof(float)));
    auto* d_out_accum = static_cast<float*>(scratch_[si].bufs[3].ensure(out_bytes));
    auto* d_fp4 = static_cast<uint8_t*>(scratch_[si].bufs[4].ensure(fp4_total));
    auto* d_toks = static_cast<int*>(scratch_[si].bufs[7].ensure(static_cast<std::size_t>(max_me) * sizeof(int)));

    HIP_CHECK(hipMemsetAsync(d_out_accum, 0, out_bytes, st));

    const int ring_slots = std::min(n_tasks, 4);
    auto* ring_base = static_cast<uint8_t*>(
        (fp4_total >= 32768 && ring_slots > 0)
            ? scratch_[si].pinned_h2d.ensure(static_cast<std::size_t>(ring_slots) * fp4_total)
            : nullptr);
    int ring_used = 0;

    const uint8_t* d_w1c = d_fp4;
    const uint8_t* d_w1s = d_w1c + w1c_b;
    const uint8_t* d_w2c = d_w1s + w1s_b;
    const uint8_t* d_w2s = d_w2c + w2c_b;
    const uint8_t* d_w3c = d_w2s + w2s_b;
    const uint8_t* d_w3s = d_w3c + w1c_b;

    for (int t = 0; t < n_tasks; ++t) {
        const auto& tk = tasks[t];
        if (tk.M_e <= 0 || !tk.w1_c) continue;
        if (ring_base) {
            if (ring_used == ring_slots) {
                HIP_CHECK(hipStreamSynchronize(st));
                ring_used = 0;
            }
            uint8_t* pb = ring_base + static_cast<std::size_t>(ring_used++) * fp4_total;
            std::size_t off = 0;
            std::memcpy(pb + off, tk.w1_c, w1c_b); off += w1c_b;
            std::memcpy(pb + off, tk.w1_s, w1s_b); off += w1s_b;
            std::memcpy(pb + off, tk.w2_c, w2c_b); off += w2c_b;
            std::memcpy(pb + off, tk.w2_s, w2s_b); off += w2s_b;
            std::memcpy(pb + off, tk.w3_c, w1c_b); off += w1c_b;
            std::memcpy(pb + off, tk.w3_s, w1s_b);
            HIP_CHECK(hipMemcpyAsync(d_fp4, pb, fp4_total, hipMemcpyHostToDevice, st));
        } else {
            std::size_t off = 0;
            HIP_CHECK(hipMemcpyAsync(d_fp4 + off, tk.w1_c, w1c_b, hipMemcpyHostToDevice, st)); off += w1c_b;
            HIP_CHECK(hipMemcpyAsync(d_fp4 + off, tk.w1_s, w1s_b, hipMemcpyHostToDevice, st)); off += w1s_b;
            HIP_CHECK(hipMemcpyAsync(d_fp4 + off, tk.w2_c, w2c_b, hipMemcpyHostToDevice, st)); off += w2c_b;
            HIP_CHECK(hipMemcpyAsync(d_fp4 + off, tk.w2_s, w2s_b, hipMemcpyHostToDevice, st)); off += w2s_b;
            HIP_CHECK(hipMemcpyAsync(d_fp4 + off, tk.w3_c, w1c_b, hipMemcpyHostToDevice, st)); off += w1c_b;
            HIP_CHECK(hipMemcpyAsync(d_fp4 + off, tk.w3_s, w1s_b, hipMemcpyHostToDevice, st));
        }
        HIP_CHECK(hipMemcpyAsync(d_x, tk.x, static_cast<std::size_t>(tk.M_e) * D * sizeof(float), hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_rw, tk.route_w, static_cast<std::size_t>(tk.M_e) * sizeof(float), hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_toks, tk.tok_ids, static_cast<std::size_t>(tk.M_e) * sizeof(int), hipMemcpyHostToDevice, st));
        hip_kernels::launch_expert_fp4_swiglu_accum(
            d_x, tk.M_e, D, FF, d_w1c, d_w1s, d_w2c, d_w2s, d_w3c, d_w3s,
            d_rw, d_toks, swiglu_limit, d_hidden, d_out_accum, st);
    }

    HIP_CHECK(hipMemcpyAsync(out_accum, d_out_accum, out_bytes, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
    return true;
}

void HipBackend::shared_expert_fp8_swiglu(const float* x, int M, int D, int FF,
                                          const uint8_t* w1_q, const float* w1_s,
                                          const uint8_t* w2_q, const float* w2_s,
                                          const uint8_t* w3_q, const float* w3_s,
                                          float swiglu_limit, float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const std::size_t kb_d = static_cast<std::size_t>(D) / 32;
    const std::size_t nb_ff = (static_cast<std::size_t>(FF) + 31) / 32;
    const std::size_t kb_ff = static_cast<std::size_t>(FF) / 32;
    const std::size_t nb_d = (static_cast<std::size_t>(D) + 31) / 32;

    const std::size_t x_bytes = static_cast<std::size_t>(M) * D * sizeof(float);
    const std::size_t ff_bytes = static_cast<std::size_t>(M) * FF * sizeof(float);

    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(x_bytes));
    auto* d_aq = static_cast<uint8_t*>(scratch_[si].bufs[1].ensure(std::max<std::size_t>(static_cast<std::size_t>(M) * D, static_cast<std::size_t>(M) * FF)));
    auto* d_as = static_cast<float*>(scratch_[si].bufs[2].ensure(std::max<std::size_t>(static_cast<std::size_t>(M) * kb_d, static_cast<std::size_t>(M) * kb_ff) * sizeof(float)));
    auto* d_gate = static_cast<float*>(scratch_[si].bufs[5].ensure(ff_bytes));
    auto* d_up = static_cast<float*>(scratch_[si].bufs[6].ensure(ff_bytes));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[7].ensure(x_bytes));

    if (x_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_h2d.ensure(x_bytes)) {
            std::memcpy(p, x, x_bytes);
            HIP_CHECK(hipMemcpyAsync(d_x, p, x_bytes, hipMemcpyHostToDevice, st));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(d_x, x, x_bytes, hipMemcpyHostToDevice, st));
    }

    // 1. Quantize x ONCE on GPU for both w1 and w3!
    hip_kernels::launch_act_quant_fp8(d_x, M, D, d_aq, d_as, st);

    auto run_w = [&](const uint8_t* wq, const float* ws, int N_w, int K_w, std::size_t nb_w, std::size_t kb_w, float* d_dst) {
        const std::size_t wq_b = static_cast<std::size_t>(N_w) * K_w;
        const std::size_t ws_b = nb_w * kb_w * sizeof(float);
        const uint8_t* d_wq = nullptr;
        const float* d_ws = nullptr;
        if (!get_or_upload_dense(wq, wq_b, ws, ws_b, streams_[si], d_wq, d_ws)) {
            auto* twq = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(wq_b));
            auto* tws = static_cast<float*>(scratch_[si].bufs[4].ensure(ws_b));
            HIP_CHECK(hipMemcpyAsync(twq, wq, wq_b, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(tws, ws, ws_b, hipMemcpyHostToDevice, st));
            d_wq = twq; d_ws = tws;
        }
        hip_kernels::launch_linear_fp8(d_aq, d_as, d_wq, d_ws, M, N_w, K_w, d_dst, st);
    };

    if (M == 1) {
        const std::size_t wq_b = static_cast<std::size_t>(FF) * D;
        const std::size_t ws_b = nb_ff * kb_d * sizeof(float);
        const uint8_t* d_w1q = nullptr;
        const float* d_w1s = nullptr;
        const uint8_t* d_w3q = nullptr;
        const float* d_w3s = nullptr;
        const bool ok1 = get_or_upload_dense(w1_q, wq_b, w1_s, ws_b, streams_[si], d_w1q, d_w1s);
        const bool ok3 = get_or_upload_dense(w3_q, wq_b, w3_s, ws_b, streams_[si], d_w3q, d_w3s);
        if (ok1 && ok3) {
            hip_kernels::launch_gate_up_swiglu_fp8_m1(
                d_aq, d_as, d_w1q, d_w1s, d_w3q, d_w3s, FF, D, swiglu_limit, d_gate, st);
        } else {
            run_w(w1_q, w1_s, FF, D, nb_ff, kb_d, d_gate);
            run_w(w3_q, w3_s, FF, D, nb_ff, kb_d, d_up);
            hip_kernels::launch_swiglu_vec(d_gate, d_up, M * FF, swiglu_limit, d_gate, st);
        }
    } else {
        run_w(w1_q, w1_s, FF, D, nb_ff, kb_d, d_gate);
        run_w(w3_q, w3_s, FF, D, nb_ff, kb_d, d_up);
        hip_kernels::launch_swiglu_vec(d_gate, d_up, M * FF, swiglu_limit, d_gate, st);
    }

    // 3. Quantize hidden & run w2 on GPU
    hip_kernels::launch_act_quant_fp8(d_gate, M, FF, d_aq, d_as, st);
    run_w(w2_q, w2_s, D, FF, nb_d, kb_ff, d_out);

    // 4. Single D2H + sync!
    if (x_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_d2h.ensure(x_bytes)) {
            HIP_CHECK(hipMemcpyAsync(p, d_out, x_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
            std::memcpy(out, p, x_bytes);
        } else {
            HIP_CHECK(hipMemcpyAsync(out, d_out, x_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(out, d_out, x_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
    }
}

void HipBackend::attn_out_proj_fp8(const float* attn_out, int M, int G, int out_g, int in_g, int D,
                                   const uint8_t* woa_q, const float* woa_s,
                                   const uint8_t* wob_q, const float* wob_s,
                                   float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const int total_in = G * in_g;
    const int wo_out = G * out_g;
    const std::size_t kb_g = static_cast<std::size_t>(in_g) / 32;
    const std::size_t nb_g = (static_cast<std::size_t>(out_g) + 31) / 32;
    const std::size_t woa_qb = static_cast<std::size_t>(wo_out) * in_g;
    const std::size_t woa_sb = static_cast<std::size_t>(G) * nb_g * kb_g * sizeof(float);

    const std::size_t kb_b = static_cast<std::size_t>(wo_out) / 32;
    const std::size_t nb_b = (static_cast<std::size_t>(D) + 31) / 32;
    const std::size_t wob_qb = static_cast<std::size_t>(D) * wo_out;
    const std::size_t wob_sb = nb_b * kb_b * sizeof(float);

    const std::size_t in_bytes = static_cast<std::size_t>(M) * total_in * sizeof(float);
    const std::size_t mid_bytes = static_cast<std::size_t>(M) * wo_out * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(M) * D * sizeof(float);

    auto* d_in = static_cast<float*>(scratch_[si].bufs[5].ensure(in_bytes));
    auto* d_aq = static_cast<uint8_t*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(M) * std::max(total_in, wo_out)));
    auto* d_as = static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(M) * std::max<std::size_t>(G * kb_g, kb_b) * sizeof(float)));
    auto* d_mid = static_cast<float*>(scratch_[si].bufs[2].ensure(mid_bytes));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[6].ensure(out_bytes));

    if (in_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_h2d.ensure(in_bytes)) {
            std::memcpy(p, attn_out, in_bytes);
            HIP_CHECK(hipMemcpyAsync(d_in, p, in_bytes, hipMemcpyHostToDevice, st));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_in, attn_out, in_bytes, hipMemcpyHostToDevice, st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(d_in, attn_out, in_bytes, hipMemcpyHostToDevice, st));
    }

    // 1. grouped_wo_a on GPU
    hip_kernels::launch_act_quant_fp8(d_in, M, total_in, d_aq, d_as, st);
    const uint8_t* d_woaq = nullptr;
    const float* d_woas = nullptr;
    if (!get_or_upload_dense(woa_q, woa_qb, woa_s, woa_sb, streams_[si], d_woaq, d_woas)) {
        auto* twq = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(woa_qb));
        auto* tws = static_cast<float*>(scratch_[si].bufs[4].ensure(woa_sb));
        HIP_CHECK(hipMemcpyAsync(twq, woa_q, woa_qb, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(tws, woa_s, woa_sb, hipMemcpyHostToDevice, st));
        d_woaq = twq; d_woas = tws;
    }
    hip_kernels::launch_grouped_wo_a_fp8(d_aq, d_as, d_woaq, d_woas, M, G, out_g, in_g, d_mid, st);

    // 2. wo_b directly from d_mid on GPU (zero D2H/H2D of o_lora!)
    hip_kernels::launch_act_quant_fp8(d_mid, M, wo_out, d_aq, d_as, st);
    const uint8_t* d_wobq = nullptr;
    const float* d_wobs = nullptr;
    if (!get_or_upload_dense(wob_q, wob_qb, wob_s, wob_sb, streams_[si], d_wobq, d_wobs)) {
        auto* twq = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(wob_qb));
        auto* tws = static_cast<float*>(scratch_[si].bufs[4].ensure(wob_sb));
        HIP_CHECK(hipMemcpyAsync(twq, wob_q, wob_qb, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(tws, wob_s, wob_sb, hipMemcpyHostToDevice, st));
        d_wobq = twq; d_wobs = tws;
    }
    hip_kernels::launch_linear_fp8(d_aq, d_as, d_wobq, d_wobs, M, D, wo_out, d_out, st);

    // 3. Single D2H + sync!
    if (out_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_d2h.ensure(out_bytes)) {
            HIP_CHECK(hipMemcpyAsync(p, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
            std::memcpy(out, p, out_bytes);
        } else {
            HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
    }
}

bool HipBackend::attn_qkv_rope_1214_fp8(const float* h_in, const float* attn_norm,
                                        const uint8_t* wqa_q, const float* wqa_s, int q_lora_rank,
                                        const float* q_norm,
                                        const uint8_t* wqb_q, const float* wqb_s, int H, int HD,
                                        const uint8_t* wkv_q, const float* wkv_s,
                                        const float* kv_norm,
                                        const float* cos_tbl, const float* sin_tbl, int RD,
                                        int M, int D, float eps,
                                        float* out_kv_new, float* out_norm_opt,
                                        StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const std::size_t h_bytes = static_cast<std::size_t>(M) * D * sizeof(float);
    const std::size_t qa_bytes = static_cast<std::size_t>(M) * q_lora_rank * sizeof(float);
    const std::size_t q_bytes = static_cast<std::size_t>(M) * H * HD * sizeof(float);
    const std::size_t kv_bytes = static_cast<std::size_t>(M) * HD * sizeof(float);
    const std::size_t rope_bytes = static_cast<std::size_t>(M) * (RD / 2) * sizeof(float);

    auto* d_h = static_cast<float*>(scratch_[si].bufs[0].ensure(h_bytes));
    auto* d_norm = static_cast<float*>(scratch_[si].bufs[1].ensure(h_bytes));
    auto* d_nw = static_cast<float*>(scratch_[si].bufs[2].ensure(
        static_cast<std::size_t>(std::max({D, q_lora_rank, HD})) * sizeof(float)));
    auto* d_aq = static_cast<uint8_t*>(scratch_[si].bufs[3].ensure(
        static_cast<std::size_t>(M) * std::max(D, q_lora_rank)));
    auto* d_as = static_cast<float*>(scratch_[si].bufs[4].ensure(
        static_cast<std::size_t>(M) * (std::max(D, q_lora_rank) / 32) * sizeof(float)));
    auto* d_qa = static_cast<float*>(scratch_[si].bufs[5].ensure(qa_bytes));
    auto* d_kv = static_cast<float*>(scratch_[si].bufs[6].ensure(kv_bytes));
    auto* d_cos = static_cast<float*>(scratch_[si].bufs[7].ensure(rope_bytes));
    auto* d_sin = static_cast<float*>(scratch_[si].bufs[8].ensure(rope_bytes));
    auto* d_q = static_cast<float*>(scratch_[si].q_resident.ensure(q_bytes));

    auto copy_h2d = [&](void* dst, const void* src, std::size_t nb) {
        if (nb >= 32768) {
            if (void* p = scratch_[si].pinned_h2d.ensure(nb)) {
                std::memcpy(p, src, nb);
                HIP_CHECK(hipMemcpyAsync(dst, p, nb, hipMemcpyHostToDevice, st));
                return;
            }
        }
        HIP_CHECK(hipMemcpyAsync(dst, src, nb, hipMemcpyHostToDevice, st));
    };

    auto run_fp8 = [&](const uint8_t* aq, const float* as, const uint8_t* wq, const float* ws,
                       int N_w, int K_w, float* d_dst) {
        const std::size_t kb = static_cast<std::size_t>(K_w) / 32;
        const std::size_t nb = (static_cast<std::size_t>(N_w) + 31) / 32;
        const std::size_t wq_b = static_cast<std::size_t>(N_w) * K_w;
        const std::size_t ws_b = nb * kb * sizeof(float);
        const uint8_t* d_wq = nullptr;
        const float* d_ws = nullptr;
        if (!get_or_upload_dense(wq, wq_b, ws, ws_b, streams_[si], d_wq, d_ws)) {
            auto* twq = static_cast<uint8_t*>(scratch_[si].bufs[9].ensure(wq_b));
            auto* tws = static_cast<float*>(scratch_[si].bufs[10].ensure(ws_b));
            HIP_CHECK(hipMemcpyAsync(twq, wq, wq_b, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(tws, ws, ws_b, hipMemcpyHostToDevice, st));
            d_wq = twq; d_ws = tws;
        }
        hip_kernels::launch_linear_fp8(aq, as, d_wq, d_ws, M, N_w, K_w, d_dst, st);
    };

    // 1. Upload h_in, attn_norm, cos, sin
    copy_h2d(d_h, h_in, h_bytes);
    HIP_CHECK(hipMemcpyAsync(d_nw, attn_norm, static_cast<std::size_t>(D) * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_cos, cos_tbl, rope_bytes, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_sin, sin_tbl, rope_bytes, hipMemcpyHostToDevice, st));

    // 2. rmsnorm(h_in -> d_norm) + quantize d_norm ONCE for wq_a AND wkv!
    hip_kernels::launch_rmsnorm(d_h, d_nw, M, D, eps, d_norm, st);
    if (out_norm_opt) {
        if (h_bytes >= 32768) {
            if (void* p = scratch_[si].pinned_d2h.ensure(h_bytes)) {
                HIP_CHECK(hipMemcpyAsync(p, d_norm, h_bytes, hipMemcpyDeviceToHost, st));
            }
        } else {
            HIP_CHECK(hipMemcpyAsync(out_norm_opt, d_norm, h_bytes, hipMemcpyDeviceToHost, st));
        }
    }
    hip_kernels::launch_act_quant_fp8(d_norm, M, D, d_aq, d_as, st);

    // 3. wkv(d_norm -> d_kv) + kv_norm + RoPE + FP8 quant/dequant in-place on GPU!
    run_fp8(d_aq, d_as, wkv_q, wkv_s, HD, D, d_kv);
    if (kv_norm) {
        auto* d_kvnw = static_cast<float*>(scratch_[si].bufs[11].ensure(static_cast<std::size_t>(HD) * sizeof(float)));
        HIP_CHECK(hipMemcpyAsync(d_kvnw, kv_norm, static_cast<std::size_t>(HD) * sizeof(float), hipMemcpyHostToDevice, st));
        hip_kernels::launch_rmsnorm(d_kv, d_kvnw, M, HD, eps, d_kv, st);
    }
    hip_kernels::launch_rope_interleaved_tail(d_kv, d_cos, d_sin, M, 1, RD, HD, false, st);
    hip_kernels::launch_act_quant_dequant_fp8_inplace(d_kv, M, HD, st);

    // 4. wq_a(d_norm -> d_qa) + q_norm + wq_b -> d_q (stays resident on GPU!) + RoPE!
    run_fp8(d_aq, d_as, wqa_q, wqa_s, q_lora_rank, D, d_qa);
    auto* d_qnw = static_cast<float*>(scratch_[si].bufs[12].ensure(static_cast<std::size_t>(q_lora_rank) * sizeof(float)));
    HIP_CHECK(hipMemcpyAsync(d_qnw, q_norm, static_cast<std::size_t>(q_lora_rank) * sizeof(float), hipMemcpyHostToDevice, st));
    hip_kernels::launch_rmsnorm(d_qa, d_qnw, M, q_lora_rank, eps, d_qa, st);
    hip_kernels::launch_act_quant_fp8(d_qa, M, q_lora_rank, d_aq, d_as, st);
    run_fp8(d_aq, d_as, wqb_q, wqb_s, H * HD, q_lora_rank, d_q);
    hip_kernels::launch_rope_interleaved_tail(d_q, d_cos, d_sin, M, H, RD, HD, false, st);

    // 5. Copy back ONLY kv_new (2 KB for M=1!) and optional norm_buf (for compressor layers).
    HIP_CHECK(hipMemcpyAsync(out_kv_new, d_kv, kv_bytes, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
    if (out_norm_opt && h_bytes >= 32768 && scratch_[si].pinned_d2h.ptr) {
        std::memcpy(out_norm_opt, scratch_[si].pinned_d2h.ptr, h_bytes);
    }
    return true;
}

bool HipBackend::sparse_attn_rope_out_proj_1214_fp8(const float* kv, const float* attn_sink,
                                                    const int32_t* topk_idxs,
                                                    int M, int H, int HD, int S, int topk,
                                                    float softmax_scale,
                                                    const float* cos_tbl, const float* sin_tbl, int RD,
                                                    int G, int out_g, int in_g, int D,
                                                    const uint8_t* woa_q, const float* woa_s,
                                                    const uint8_t* wob_q, const float* wob_s,
                                                    float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);

    const int total_in = G * in_g;
    const int total_lora = G * out_g;
    const std::size_t kv_bytes = static_cast<std::size_t>(S) * HD * sizeof(float);
    const std::size_t idx_bytes = static_cast<std::size_t>(M) * topk * sizeof(int32_t);
    const std::size_t attn_bytes = static_cast<std::size_t>(M) * H * HD * sizeof(float);
    const std::size_t rope_bytes = static_cast<std::size_t>(M) * (RD / 2) * sizeof(float);
    const std::size_t lora_bytes = static_cast<std::size_t>(M) * total_lora * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(M) * D * sizeof(float);

    auto* d_q = static_cast<float*>(scratch_[si].q_resident.ptr);
    if (!d_q) return false;

    auto* d_kv = static_cast<float*>(scratch_[si].bufs[0].ensure(kv_bytes));
    auto* d_idx = static_cast<int32_t*>(scratch_[si].bufs[1].ensure(idx_bytes));
    auto* d_sink = attn_sink ? static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(H) * sizeof(float))) : nullptr;
    auto* d_attn = static_cast<float*>(scratch_[si].bufs[3].ensure(attn_bytes));
    auto* d_cos = static_cast<float*>(scratch_[si].bufs[4].ensure(rope_bytes));
    auto* d_sin = static_cast<float*>(scratch_[si].bufs[5].ensure(rope_bytes));
    auto* d_aq = static_cast<uint8_t*>(scratch_[si].bufs[6].ensure(
        static_cast<std::size_t>(M) * std::max(total_in, total_lora)));
    auto* d_as = static_cast<float*>(scratch_[si].bufs[7].ensure(
        static_cast<std::size_t>(M) * (std::max(total_in, total_lora) / 32) * sizeof(float)));
    auto* d_lora = static_cast<float*>(scratch_[si].bufs[8].ensure(lora_bytes));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[9].ensure(out_bytes));

    if (kv_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_h2d.ensure(kv_bytes)) {
            std::memcpy(p, kv, kv_bytes);
            HIP_CHECK(hipMemcpyAsync(d_kv, p, kv_bytes, hipMemcpyHostToDevice, st));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_kv, kv, kv_bytes, hipMemcpyHostToDevice, st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(d_kv, kv, kv_bytes, hipMemcpyHostToDevice, st));
    }
    HIP_CHECK(hipMemcpyAsync(d_idx, topk_idxs, idx_bytes, hipMemcpyHostToDevice, st));
    if (attn_sink) {
        HIP_CHECK(hipMemcpyAsync(d_sink, attn_sink, static_cast<std::size_t>(H) * sizeof(float), hipMemcpyHostToDevice, st));
    }
    HIP_CHECK(hipMemcpyAsync(d_cos, cos_tbl, rope_bytes, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_sin, sin_tbl, rope_bytes, hipMemcpyHostToDevice, st));

    // 1. sparse_attn (using GPU-resident d_q!) -> d_attn
    hip_kernels::launch_sparse_attn(d_q, d_kv, d_sink, d_idx, 1, M, H, HD, S, topk, softmax_scale, d_attn, st);

    // 2. Inverse interleaved-tail RoPE on d_attn in-place on GPU!
    hip_kernels::launch_rope_interleaved_tail(d_attn, d_cos, d_sin, M, H, RD, HD, true, st);

    // 3. grouped_wo_a_fp8(d_attn -> d_lora)
    hip_kernels::launch_act_quant_fp8(d_attn, M, total_in, d_aq, d_as, st);
    {
        const std::size_t kb_g = static_cast<std::size_t>(in_g) / 32;
        const std::size_t nb_g = (static_cast<std::size_t>(out_g) + 31) / 32;
        const std::size_t woa_qb = static_cast<std::size_t>(total_lora) * in_g;
        const std::size_t woa_sb = static_cast<std::size_t>(G) * nb_g * kb_g * sizeof(float);
        const uint8_t* d_woaq = nullptr;
        const float* d_woas = nullptr;
        if (!get_or_upload_dense(woa_q, woa_qb, woa_s, woa_sb, streams_[si], d_woaq, d_woas)) {
            auto* twq = static_cast<uint8_t*>(scratch_[si].bufs[10].ensure(woa_qb));
            auto* tws = static_cast<float*>(scratch_[si].bufs[11].ensure(woa_sb));
            HIP_CHECK(hipMemcpyAsync(twq, woa_q, woa_qb, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(tws, woa_s, woa_sb, hipMemcpyHostToDevice, st));
            d_woaq = twq; d_woas = tws;
        }
        hip_kernels::launch_grouped_wo_a_fp8(d_aq, d_as, d_woaq, d_woas, M, G, out_g, in_g, d_lora, st);
    }

    // 4. wo_b(d_lora -> d_out)
    hip_kernels::launch_act_quant_fp8(d_lora, M, total_lora, d_aq, d_as, st);
    {
        const std::size_t kb_b = static_cast<std::size_t>(total_lora) / 32;
        const std::size_t nb_b = (static_cast<std::size_t>(D) + 31) / 32;
        const std::size_t wob_qb = static_cast<std::size_t>(D) * total_lora;
        const std::size_t wob_sb = nb_b * kb_b * sizeof(float);
        const uint8_t* d_wobq = nullptr;
        const float* d_wobs = nullptr;
        if (!get_or_upload_dense(wob_q, wob_qb, wob_s, wob_sb, streams_[si], d_wobq, d_wobs)) {
            auto* twq = static_cast<uint8_t*>(scratch_[si].bufs[12].ensure(wob_qb));
            auto* tws = static_cast<float*>(scratch_[si].bufs[13].ensure(wob_sb));
            HIP_CHECK(hipMemcpyAsync(twq, wob_q, wob_qb, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(tws, wob_s, wob_sb, hipMemcpyHostToDevice, st));
            d_wobq = twq; d_wobs = tws;
        }
        hip_kernels::launch_linear_fp8(d_aq, d_as, d_wobq, d_wobs, M, D, total_lora, d_out, st);
    }

    // 5. Copy back ONLY sub_out (20 KB for M=1)!
    if (out_bytes >= 32768) {
        if (void* p = scratch_[si].pinned_d2h.ensure(out_bytes)) {
            HIP_CHECK(hipMemcpyAsync(p, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
            std::memcpy(out, p, out_bytes);
        } else {
            HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(out, d_out, out_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
    }
    return true;
}

void HipBackend::sparse_attn(const float* q, const float* kv, const float* attn_sink,
                             const int32_t* topk_idxs, int B, int M, int H, int D, int S, int topk,
                             float softmax_scale, float* out, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t q_sz = static_cast<std::size_t>(B) * M * H * D;
    const std::size_t kv_sz = static_cast<std::size_t>(B) * S * D;
    const std::size_t idx_sz = static_cast<std::size_t>(B) * M * topk;

    const std::size_t q_bytes = q_sz * sizeof(float);
    const std::size_t kv_bytes = kv_sz * sizeof(float);
    const std::size_t idx_bytes = idx_sz * sizeof(int32_t);
    auto* d_q = static_cast<float*>(scratch_[si].bufs[0].ensure(q_bytes));
    auto* d_kv = static_cast<float*>(scratch_[si].bufs[1].ensure(kv_bytes));
    auto* d_sink = attn_sink ? static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(H) * sizeof(float))) : nullptr;
    auto* d_idx = static_cast<int32_t*>(scratch_[si].bufs[3].ensure(idx_bytes));
    auto* d_out = static_cast<float*>(scratch_[si].bufs[4].ensure(q_bytes));

    const std::size_t total_h2d = q_bytes + kv_bytes + idx_bytes;
    if (void* p = scratch_[si].pinned_h2d.ensure(total_h2d)) {
        auto* pb = static_cast<uint8_t*>(p);
        std::memcpy(pb, q, q_bytes);
        std::memcpy(pb + q_bytes, kv, kv_bytes);
        std::memcpy(pb + q_bytes + kv_bytes, topk_idxs, idx_bytes);
        HIP_CHECK(hipMemcpyAsync(d_q, pb, q_bytes, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_kv, pb + q_bytes, kv_bytes, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_idx, pb + q_bytes + kv_bytes, idx_bytes, hipMemcpyHostToDevice, st));
    } else {
        HIP_CHECK(hipMemcpyAsync(d_q, q, q_bytes, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_kv, kv, kv_bytes, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_idx, topk_idxs, idx_bytes, hipMemcpyHostToDevice, st));
    }
    if (attn_sink) {
        HIP_CHECK(hipMemcpyAsync(d_sink, attn_sink, static_cast<std::size_t>(H) * sizeof(float), hipMemcpyHostToDevice, st));
    }

    hip_kernels::launch_sparse_attn(d_q, d_kv, d_sink, d_idx,
                                    B, M, H, D, S, topk, softmax_scale, d_out, st);
    if (void* p = scratch_[si].pinned_d2h.ensure(q_bytes)) {
        HIP_CHECK(hipMemcpyAsync(p, d_out, q_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
        std::memcpy(out, p, q_bytes);
    } else {
        HIP_CHECK(hipMemcpyAsync(out, d_out, q_bytes, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
    }
}

void HipBackend::hc_split_sinkhorn(const float* mixes, const float* hc_scale, const float* hc_base,
                                   int N_tok, int hc_mult, int iters, float eps,
                                   float* pre_out, float* post_out, float* comb_out, StreamKind stream) {
    if (N_tok <= 32) {
        const int comb_sz = hc_mult * hc_mult;
        const int stride = 2 * hc_mult + comb_sz;
        const float s_pre = hc_scale ? hc_scale[0] : 1.0f;
        const float s_post = hc_scale ? hc_scale[1] : 1.0f;
        const float s_comb = hc_scale ? hc_scale[2] : 1.0f;
        for (int t = 0; t < N_tok; ++t) {
            const float* mt = mixes + static_cast<std::size_t>(t) * stride;
            float* pre_t = pre_out + static_cast<std::size_t>(t) * hc_mult;
            float* post_t = post_out + static_cast<std::size_t>(t) * hc_mult;
            float* comb_t = comb_out + static_cast<std::size_t>(t) * comb_sz;
            for (int i = 0; i < hc_mult; ++i) {
                const float b_pre = hc_base ? hc_base[i] : 0.0f;
                const float b_post = hc_base ? hc_base[hc_mult + i] : 0.0f;
                pre_t[i] = 1.0f / (1.0f + std::exp(-(mt[i] * s_pre + b_pre))) + eps;
                post_t[i] = 2.0f / (1.0f + std::exp(-(mt[hc_mult + i] * s_post + b_post)));
            }
            for (int r = 0; r < hc_mult; ++r) {
                float rmax = -std::numeric_limits<float>::infinity();
                for (int c = 0; c < hc_mult; ++c) {
                    const int idx = r * hc_mult + c;
                    const float b_c = hc_base ? hc_base[2 * hc_mult + idx] : 0.0f;
                    const float v = mt[2 * hc_mult + idx] * s_comb + b_c;
                    comb_t[idx] = v;
                    if (v > rmax) rmax = v;
                }
                float rsum = 0.0f;
                for (int c = 0; c < hc_mult; ++c) {
                    const int idx = r * hc_mult + c;
                    const float ev = std::exp(comb_t[idx] - rmax);
                    comb_t[idx] = ev;
                    rsum += ev;
                }
                const float inv = 1.0f / rsum;
                for (int c = 0; c < hc_mult; ++c) comb_t[r * hc_mult + c] = comb_t[r * hc_mult + c] * inv + eps;
            }
            for (int c = 0; c < hc_mult; ++c) {
                float csum = 0.0f;
                for (int r = 0; r < hc_mult; ++r) csum += comb_t[r * hc_mult + c];
                const float inv = 1.0f / (csum + eps);
                for (int r = 0; r < hc_mult; ++r) comb_t[r * hc_mult + c] *= inv;
            }
            for (int it = 1; it < iters; ++it) {
                for (int r = 0; r < hc_mult; ++r) {
                    float rsum = 0.0f;
                    for (int c = 0; c < hc_mult; ++c) rsum += comb_t[r * hc_mult + c];
                    const float inv = 1.0f / (rsum + eps);
                    for (int c = 0; c < hc_mult; ++c) comb_t[r * hc_mult + c] *= inv;
                }
                for (int c = 0; c < hc_mult; ++c) {
                    float csum = 0.0f;
                    for (int r = 0; r < hc_mult; ++r) csum += comb_t[r * hc_mult + c];
                    const float inv = 1.0f / (csum + eps);
                    for (int r = 0; r < hc_mult; ++r) comb_t[r * hc_mult + c] *= inv;
                }
            }
        }
        return;
    }
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const int comb_sz = hc_mult * hc_mult;
    const int stride = 2 * hc_mult + comb_sz;

    auto* d_mix = static_cast<float*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(N_tok) * stride * sizeof(float)));
    auto* d_scale = hc_scale ? static_cast<float*>(scratch_[si].bufs[1].ensure(3 * sizeof(float))) : nullptr;
    auto* d_base = hc_base ? static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(stride) * sizeof(float))) : nullptr;
    auto* d_pre = static_cast<float*>(scratch_[si].bufs[3].ensure(static_cast<std::size_t>(N_tok) * hc_mult * sizeof(float)));
    auto* d_post = static_cast<float*>(scratch_[si].bufs[4].ensure(static_cast<std::size_t>(N_tok) * hc_mult * sizeof(float)));
    auto* d_comb = static_cast<float*>(scratch_[si].bufs[5].ensure(static_cast<std::size_t>(N_tok) * comb_sz * sizeof(float)));

    HIP_CHECK(hipMemcpyAsync(d_mix, mixes, static_cast<std::size_t>(N_tok) * stride * sizeof(float), hipMemcpyHostToDevice, st));
    if (hc_scale) HIP_CHECK(hipMemcpyAsync(d_scale, hc_scale, 3 * sizeof(float), hipMemcpyHostToDevice, st));
    if (hc_base) HIP_CHECK(hipMemcpyAsync(d_base, hc_base, static_cast<std::size_t>(stride) * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_hc_split_sinkhorn(d_mix, d_scale, d_base, N_tok, hc_mult, iters, eps,
                                          d_pre, d_post, d_comb, st);

    HIP_CHECK(hipMemcpyAsync(pre_out, d_pre, static_cast<std::size_t>(N_tok) * hc_mult * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(post_out, d_post, static_cast<std::size_t>(N_tok) * hc_mult * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(comb_out, d_comb, static_cast<std::size_t>(N_tok) * comb_sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::rmsnorm(const float* x, const float* w, int M, int D, float eps, float* out, StreamKind stream) {
    if (M <= 8) {
        for (int m = 0; m < M; ++m) {
            const float* xm = x + static_cast<std::size_t>(m) * D;
            float* om = out + static_cast<std::size_t>(m) * D;
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                const double v = static_cast<double>(xm[d]);
                ss += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps)));
            if (w) {
                for (int d = 0; d < D; ++d) om[d] = xm[d] * inv * w[d];
            } else {
                for (int d = 0; d < D; ++d) om[d] = xm[d] * inv;
            }
        }
        return;
    }
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t sz = static_cast<std::size_t>(M) * D;
    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(sz * sizeof(float)));
    auto* d_w = w ? static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(D) * sizeof(float))) : nullptr;
    auto* d_out = static_cast<float*>(scratch_[si].bufs[2].ensure(sz * sizeof(float)));

    HIP_CHECK(hipMemcpyAsync(d_x, x, sz * sizeof(float), hipMemcpyHostToDevice, st));
    if (w) HIP_CHECK(hipMemcpyAsync(d_w, w, static_cast<std::size_t>(D) * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_rmsnorm(d_x, d_w, M, D, eps, d_out, st);
    HIP_CHECK(hipMemcpyAsync(out, d_out, sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::yarn_rope(float* x, const float* freqs_cos, const float* freqs_sin,
                           int B, int S, int H, int rd, int stride_d, bool inverse, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t x_sz = static_cast<std::size_t>(B) * S * H * stride_d;
    const std::size_t f_sz = static_cast<std::size_t>(S) * (rd / 2);
    auto* d_x = static_cast<float*>(scratch_[si].bufs[0].ensure(x_sz * sizeof(float)));
    auto* d_cos = static_cast<float*>(scratch_[si].bufs[1].ensure(f_sz * sizeof(float)));
    auto* d_sin = static_cast<float*>(scratch_[si].bufs[2].ensure(f_sz * sizeof(float)));

    HIP_CHECK(hipMemcpyAsync(d_x, x, x_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_cos, freqs_cos, f_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_sin, freqs_sin, f_sz * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_yarn_rope(d_x, d_cos, d_sin, B, S, H, rd, stride_d, inverse, st);
    HIP_CHECK(hipMemcpyAsync(x, d_x, x_sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::moe_gate_topk(const float* logits, const float* bias, int M, int E, int topk,
                               float route_scale, float* weights_out, int32_t* idx_out, StreamKind stream) {
    if (M <= 32) {
        std::vector<float> scores(static_cast<std::size_t>(E));
        std::vector<float> sel(static_cast<std::size_t>(E));
        for (int m = 0; m < M; ++m) {
            const float* lm = logits + static_cast<std::size_t>(m) * E;
            for (int e = 0; e < E; ++e) {
                const float lv = lm[e];
                const float sp = (lv > 20.0f) ? lv : std::log1p(std::exp(lv));
                const float sc = std::sqrt(std::max(sp, 0.0f));
                scores[static_cast<std::size_t>(e)] = sc;
                sel[static_cast<std::size_t>(e)] = sc + (bias ? bias[e] : 0.0f);
            }
            float wsum = 0.0f;
            for (int k = 0; k < topk; ++k) {
                int best_e = 0;
                float best_v = -std::numeric_limits<float>::infinity();
                for (int e = 0; e < E; ++e) {
                    if (sel[static_cast<std::size_t>(e)] > best_v) {
                        best_v = sel[static_cast<std::size_t>(e)];
                        best_e = e;
                    }
                }
                sel[static_cast<std::size_t>(best_e)] = -std::numeric_limits<float>::infinity();
                idx_out[static_cast<std::size_t>(m) * topk + k] = best_e;
                weights_out[static_cast<std::size_t>(m) * topk + k] = scores[static_cast<std::size_t>(best_e)];
                wsum += scores[static_cast<std::size_t>(best_e)];
            }
            const float inv = (wsum > 0.0f) ? (route_scale / wsum) : 0.0f;
            for (int k = 0; k < topk; ++k) {
                weights_out[static_cast<std::size_t>(m) * topk + k] *= inv;
            }
        }
        return;
    }
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    auto* d_logits = static_cast<float*>(scratch_[si].bufs[0].ensure(static_cast<std::size_t>(M) * E * sizeof(float)));
    auto* d_bias = bias ? static_cast<float*>(scratch_[si].bufs[1].ensure(static_cast<std::size_t>(E) * sizeof(float))) : nullptr;
    auto* d_w = static_cast<float*>(scratch_[si].bufs[2].ensure(static_cast<std::size_t>(M) * topk * sizeof(float)));
    auto* d_idx = static_cast<int32_t*>(scratch_[si].bufs[3].ensure(static_cast<std::size_t>(M) * topk * sizeof(int32_t)));

    HIP_CHECK(hipMemcpyAsync(d_logits, logits, static_cast<std::size_t>(M) * E * sizeof(float), hipMemcpyHostToDevice, st));
    if (bias) HIP_CHECK(hipMemcpyAsync(d_bias, bias, static_cast<std::size_t>(E) * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_moe_gate_topk(d_logits, d_bias, M, E, topk, route_scale, d_w, d_idx, st);
    HIP_CHECK(hipMemcpyAsync(weights_out, d_w, static_cast<std::size_t>(M) * topk * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(idx_out, d_idx, static_cast<std::size_t>(M) * topk * sizeof(int32_t), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

void HipBackend::engram_fuse(float* h, const float* key, const float* value,
                             const float* q_w, const float* k_w,
                             int N_tok, int hc_mult, int D, float eps, StreamKind stream) {
    const std::size_t si = static_cast<std::size_t>(stream);
    std::lock_guard<std::mutex> lk(scratch_[si].mu);
    const hipStream_t st = as_hip_stream(streams_[si]);
    const std::size_t h_sz = static_cast<std::size_t>(N_tok) * hc_mult * D;
    const std::size_t kv_sz = static_cast<std::size_t>(N_tok) * D;

    auto* d_h = static_cast<float*>(scratch_[si].bufs[0].ensure(h_sz * sizeof(float)));
    auto* d_k = static_cast<float*>(scratch_[si].bufs[1].ensure(kv_sz * sizeof(float)));
    auto* d_v = static_cast<float*>(scratch_[si].bufs[2].ensure(kv_sz * sizeof(float)));
    auto* d_qw = q_w ? static_cast<float*>(scratch_[si].bufs[3].ensure(static_cast<std::size_t>(D) * sizeof(float))) : nullptr;
    auto* d_kw = k_w ? static_cast<float*>(scratch_[si].bufs[4].ensure(static_cast<std::size_t>(D) * sizeof(float))) : nullptr;

    HIP_CHECK(hipMemcpyAsync(d_h, h, h_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_k, key, kv_sz * sizeof(float), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(d_v, value, kv_sz * sizeof(float), hipMemcpyHostToDevice, st));
    if (q_w) HIP_CHECK(hipMemcpyAsync(d_qw, q_w, static_cast<std::size_t>(D) * sizeof(float), hipMemcpyHostToDevice, st));
    if (k_w) HIP_CHECK(hipMemcpyAsync(d_kw, k_w, static_cast<std::size_t>(D) * sizeof(float), hipMemcpyHostToDevice, st));

    hip_kernels::launch_engram_fuse(d_h, d_k, d_v, d_qw, d_kw, N_tok, hc_mult, D, eps, st);
    HIP_CHECK(hipMemcpyAsync(h, d_h, h_sz * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
}

}  // namespace promethevs::gpu
