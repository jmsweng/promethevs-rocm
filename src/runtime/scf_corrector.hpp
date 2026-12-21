#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string_view>
#include <thread>

#include "model/moe_traits.hpp"
#include "runtime/lane_context.hpp"
#include "tokenizer/hf_tokenizer.hpp"

namespace promethevs::runtime {

struct ScfConfig {
    float margin_threshold = 0.45f;
    float tie_accept_gap = 0.50f;
    int hist_k = 2;
    bool parallel_corr = true;
};

struct MarginResult {
    int32_t top1_id = 0;
    int32_t top2_id = 0;
    float top1_logit = 0.0f;
    float top2_logit = 0.0f;
    float margin = 0.0f;
    bool unsure = false;
};

MarginResult compute_margin(const float* logits, int vocab_size, float threshold);

bool is_bad_tie_piece(std::string_view piece);

enum class CorrOutcome {
    Skipped,
    Agreed,
    NearTieKept,
    Overturned,
};

struct CorrResult {
    CorrOutcome outcome = CorrOutcome::Skipped;
    int pos = 0;
    int32_t cheap_tok = 0;
    int32_t exact_tok = 0;
    float cheap_margin = 0.0f;
    float exact_gap = 0.0f;
    double elapsed_s = 0.0;
};

class ScfCorrector {
public:
    ScfCorrector() = default;
    ~ScfCorrector();

    ScfCorrector(const ScfCorrector&) = delete;
    ScfCorrector& operator=(const ScfCorrector&) = delete;

    void init(model::MoEModel* model,
              const tokenizer::HfTokenizer* tok,
              const ScfConfig& cfg,
              int max_seq_len);

    void set_config(const ScfConfig& cfg) { cfg_ = cfg; }
    const ScfConfig& config() const { return cfg_; }

    void reset();
    void rewind(int p0);
    void sync_from_leader(const LaneContext& leader, int p1);

    CorrResult verify_position(const LaneContext& leader_snapshot,
                               int pos,
                               int32_t cheap_tok,
                               float cheap_margin);

    void dispatch_async(const LaneContext& leader_snapshot,
                        int pos,
                        int32_t cheap_tok,
                        float cheap_margin);

    CorrResult wait_pending();
    bool poll_done(CorrResult& out);
    bool has_pending() const;

    const LaneContext& scfx() const { return scfx_; }
    LaneContext& scfx() { return scfx_; }

private:
    CorrResult verify_position_impl(const LaneContext& leader_snapshot,
                                    int pos,
                                    int32_t cheap_tok,
                                    float cheap_margin);

    void worker_loop();
    void stop_worker();

    model::MoEModel* model_ = nullptr;
    const tokenizer::HfTokenizer* tok_ = nullptr;
    ScfConfig cfg_;
    LaneContext scfx_;

    mutable std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    std::thread worker_;
    bool worker_started_ = false;
    bool stop_requested_ = false;
    bool job_active_ = false;
    bool job_done_ = false;

    LaneContext pending_snapshot_;
    int pending_pos_ = 0;
    int32_t pending_cheap_tok_ = 0;
    float pending_cheap_margin_ = 0.0f;
    CorrResult pending_result_;
};

}  // namespace promethevs::runtime
