#include "runtime/scf_corrector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace promethevs::runtime {

MarginResult compute_margin(const float* logits, int vocab_size, float threshold) {
    MarginResult res;
    if (!logits || vocab_size <= 0) {
        res.margin = std::numeric_limits<float>::quiet_NaN();
        res.unsure = true;
        return res;
    }

    if (vocab_size == 1) {
        res.top1_id = 0;
        res.top2_id = 0;
        res.top1_logit = logits[0];
        res.top2_logit = logits[0];
        res.margin = std::isnan(logits[0]) ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
        res.unsure = std::isnan(res.margin) || !std::isfinite(res.margin) || (res.margin < threshold);
        return res;
    }

    int32_t top1_id = -1;
    int32_t top2_id = -1;
    float top1_val = -std::numeric_limits<float>::infinity();
    float top2_val = -std::numeric_limits<float>::infinity();
    bool any_nan = false;

    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) {
            any_nan = true;
            continue;
        }
        // Strictly '>' ensures lowest index wins ties.
        if (top1_id < 0 || v > top1_val) {
            top2_id = top1_id;
            top2_val = top1_val;
            top1_id = i;
            top1_val = v;
        } else if (top2_id < 0 || v > top2_val) {
            top2_id = i;
            top2_val = v;
        }
    }

    if (top1_id < 0) {
        res.top1_id = 0;
        res.top2_id = 0;
        res.top1_logit = std::numeric_limits<float>::quiet_NaN();
        res.top2_logit = std::numeric_limits<float>::quiet_NaN();
        res.margin = std::numeric_limits<float>::quiet_NaN();
        res.unsure = true;
        return res;
    }

    if (top2_id < 0) {
        top2_id = top1_id;
        top2_val = top1_val;
    }

    res.top1_id = top1_id;
    res.top2_id = top2_id;
    res.top1_logit = top1_val;
    res.top2_logit = top2_val;
    if (any_nan) {
        res.margin = std::numeric_limits<float>::quiet_NaN();
        res.unsure = true;
        return res;
    }

    res.margin = top1_val - top2_val;
    res.unsure = std::isnan(res.margin) || !std::isfinite(res.margin) || (res.margin < threshold);
    return res;
}

bool is_bad_tie_piece(std::string_view piece) {
    if (piece.empty()) {
        return true;
    }
    for (char c : piece) {
        if (c >= '0' && c <= '9') {
            return true;
        }
        switch (c) {
            case '+':
            case '-':
            case '*':
            case '/':
            case '=':
            case '^':
            case '<':
            case '>':
            case '%':
                return true;
            default:
                break;
        }
    }
    return false;
}

ScfCorrector::~ScfCorrector() {
    stop_worker();
}

void ScfCorrector::stop_worker() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!worker_started_) {
            return;
        }
        stop_requested_ = true;
    }
    cv_req_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    std::lock_guard<std::mutex> lk(mu_);
    worker_started_ = false;
    stop_requested_ = false;
}

void ScfCorrector::init(model::MoEModel* model,
                        const tokenizer::HfTokenizer* tok,
                        const ScfConfig& cfg,
                        int max_seq_len) {
    stop_worker();
    model_ = model;
    tok_ = tok;
    cfg_ = cfg;
    if (model_) {
        scfx_.init(model_->config(), max_seq_len, gpu::StreamKind::Correction, -1);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_active_ = false;
        job_done_ = false;
        stop_requested_ = false;
        worker_ = std::thread(&ScfCorrector::worker_loop, this);
        worker_started_ = true;
    }
}

void ScfCorrector::reset() {
    if (has_pending()) {
        (void)wait_pending();
    }
    scfx_.reset();
}

void ScfCorrector::rewind(int p0) {
    if (has_pending()) {
        (void)wait_pending();
    }
    scfx_.rewind(p0);
}

void ScfCorrector::sync_from_leader(const LaneContext& leader, int p1) {
    if (has_pending()) {
        (void)wait_pending();
    }
    scfx_.commit_range(leader, 0, p1);
}

CorrResult ScfCorrector::verify_position(const LaneContext& leader_snapshot,
                                         int pos,
                                         int32_t cheap_tok,
                                         float cheap_margin) {
    if (has_pending()) {
        (void)wait_pending();
    }
    return verify_position_impl(leader_snapshot, pos, cheap_tok, cheap_margin);
}

void ScfCorrector::dispatch_async(const LaneContext& leader_snapshot,
                                  int pos,
                                  int32_t cheap_tok,
                                  float cheap_margin) {
    if (!cfg_.parallel_corr || !worker_started_) {
        CorrResult r = verify_position(leader_snapshot, pos, cheap_tok, cheap_margin);
        std::lock_guard<std::mutex> lk(mu_);
        pending_result_ = r;
        job_active_ = false;
        job_done_ = true;
        return;
    }

    if (has_pending()) {
        (void)wait_pending();
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        pending_snapshot_.commit_range(leader_snapshot, 0, pos + 1);
        pending_pos_ = pos;
        pending_cheap_tok_ = cheap_tok;
        pending_cheap_margin_ = cheap_margin;
        job_done_ = false;
        job_active_ = true;
    }
    cv_req_.notify_one();
}

CorrResult ScfCorrector::wait_pending() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [this]() { return !job_active_ || job_done_; });
    CorrResult r = pending_result_;
    job_active_ = false;
    job_done_ = false;
    return r;
}

bool ScfCorrector::poll_done(CorrResult& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!job_active_ || !job_done_) {
        return false;
    }
    out = pending_result_;
    job_active_ = false;
    job_done_ = false;
    return true;
}

bool ScfCorrector::has_pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    return job_active_ || job_done_;
}

void ScfCorrector::worker_loop() {
    while (true) {
        LaneContext snap;
        int pos = 0;
        int32_t cheap_tok = 0;
        float cheap_margin = 0.0f;

        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_req_.wait(lk, [this]() { return stop_requested_ || (job_active_ && !job_done_); });
            if (stop_requested_) {
                return;
            }
            std::swap(snap, pending_snapshot_);
            pos = pending_pos_;
            cheap_tok = pending_cheap_tok_;
            cheap_margin = pending_cheap_margin_;
        }

        CorrResult res = verify_position_impl(snap, pos, cheap_tok, cheap_margin);

        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_result_ = res;
            job_done_ = true;
        }
        cv_done_.notify_all();
    }
}

CorrResult ScfCorrector::verify_position_impl(const LaneContext& leader_snapshot,
                                              int pos,
                                              int32_t cheap_tok,
                                              float cheap_margin) {
    const auto t0 = std::chrono::steady_clock::now();
    CorrResult res;
    res.pos = pos;
    res.cheap_tok = cheap_tok;
    res.exact_tok = cheap_tok;
    res.cheap_margin = cheap_margin;

    if (!model_ || pos < 0 || pos >= static_cast<int>(leader_snapshot.tokens.size())) {
        res.outcome = CorrOutcome::Skipped;
        return res;
    }

    const auto& cfg = model_->config();
    const int k = std::max(1, cfg_.hist_k);
    const int start_k = std::max(0, pos - k + 1);
    const int end_k = pos + 1;
    const int n_rows = end_k - start_k;

    // Preserve scfx_'s own Exact KV up to start_k if it is already >= start_k;
    // otherwise catch up from leader_snapshot up to start_k.
    if (scfx_.state.seq_pos < start_k) {
        scfx_.commit_range(leader_snapshot, 0, start_k);
    } else {
        scfx_.rewind(start_k);
    }

    scfx_.tokens.assign(leader_snapshot.tokens.begin(),
                        leader_snapshot.tokens.begin() + end_k);

    std::vector<float> exact_logits_all;
    std::vector<float> exact_mh_all;
    model_->forward_tokens(scfx_.state,
                           scfx_.tokens.data() + start_k,
                           n_rows,
                           start_k,
                           model::ExecMode::Exact,
                           gpu::StreamKind::Correction,
                           exact_logits_all,
                           &exact_mh_all);

    const int V = cfg.vocab_size;
    const float* exact_logits = exact_logits_all.data() +
                                static_cast<std::size_t>(n_rows - 1) * static_cast<std::size_t>(V);
    scfx_.last_logits.assign(exact_logits, exact_logits + V);
    if (!exact_mh_all.empty()) {
        const std::size_t mh_stride = exact_mh_all.size() / static_cast<std::size_t>(n_rows);
        const float* mh_ptr = exact_mh_all.data() +
                              static_cast<std::size_t>(n_rows - 1) * mh_stride;
        scfx_.last_main_hidden.assign(mh_ptr, mh_ptr + mh_stride);
    }

    const MarginResult exact_mr = compute_margin(exact_logits, V, 0.0f);
    res.exact_tok = exact_mr.top1_id;

    if (res.exact_tok == cheap_tok) {
        res.outcome = CorrOutcome::Agreed;
        res.exact_gap = 0.0f;
    } else {
        const float cheap_logit = (cheap_tok >= 0 && cheap_tok < V)
                                      ? exact_logits[cheap_tok]
                                      : -std::numeric_limits<float>::infinity();
        res.exact_gap = exact_mr.top1_logit - cheap_logit;
        const std::string piece = tok_ ? tok_->id_to_piece(cheap_tok) : std::string{};
        if (std::isfinite(res.exact_gap) &&
            res.exact_gap < cfg_.tie_accept_gap &&
            !is_bad_tie_piece(piece)) {
            res.outcome = CorrOutcome::NearTieKept;
        } else {
            res.outcome = CorrOutcome::Overturned;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    return res;
}

}  // namespace promethevs::runtime
