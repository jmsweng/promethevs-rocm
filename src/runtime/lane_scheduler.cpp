#include "runtime/lane_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <limits>
#include <stdexcept>

#include "model/deepseek_v41.hpp"

namespace promethevs::runtime {

namespace {

gpu::StreamKind stream_for_lane(int lane_id) {
    switch (lane_id % 5) {
        case 0: return gpu::StreamKind::Lane0;
        case 1: return gpu::StreamKind::Lane1;
        case 2: return gpu::StreamKind::Lane2;
        case 3: return gpu::StreamKind::Lane3;
        default: return gpu::StreamKind::Lane4;
    }
}

void extract_last_main_hidden(const std::vector<float>& mh_all,
                              int seqlen,
                              std::vector<float>& out) {
    if (mh_all.empty() || seqlen <= 0) {
        out.clear();
        return;
    }
    const std::size_t stride = mh_all.size() / static_cast<std::size_t>(seqlen);
    const std::size_t off = static_cast<std::size_t>(seqlen - 1) * stride;
    out.assign(mh_all.begin() + static_cast<std::ptrdiff_t>(off),
               mh_all.begin() + static_cast<std::ptrdiff_t>(off + stride));
}

}  // namespace

LaneScheduler::LaneScheduler(model::MoEModel* model,
                             const tokenizer::HfTokenizer* tok,
                             SchedulerConfig cfg)
    : model_(model), tok_(tok), cfg_(cfg) {
    if (!model_) {
        throw std::invalid_argument("LaneScheduler requires a non-null MoEModel");
    }
    if (cfg_.num_lanes < 1) {
        cfg_.num_lanes = 1;
    }
    if (auto* ds = dynamic_cast<model::DeepSeekV41Model*>(model_)) {
        ds->set_expert_skip(cfg_.expert_skip);
    }

    const auto& mcfg = model_->config();
    const int max_seq = std::max(cfg_.max_seq_len, mcfg.max_seq_len);
    lanes_.resize(static_cast<std::size_t>(cfg_.num_lanes));
    for (int i = 0; i < cfg_.num_lanes; ++i) {
        lanes_[static_cast<std::size_t>(i)].init(mcfg, max_seq, stream_for_lane(i), i);
    }
    draft_state_.init(mcfg, max_seq);
    corrector_.init(model_, tok_, cfg_.scf, max_seq);
}

void LaneScheduler::reset_state() {
    for (auto& lane : lanes_) {
        lane.reset();
    }
    draft_state_.reset();
    corrector_.reset();
    token_history_.clear();
}

void LaneScheduler::sync_lanes_from_leader() {
    const int seq_pos = leader().state.seq_pos;
    for (std::size_t i = 1; i < lanes_.size(); ++i) {
        lanes_[i].commit_range(leader(), 0, seq_pos);
    }
}

std::vector<int32_t> LaneScheduler::propose_guesses(int32_t anchor_token,
                                                    int max_guesses,
                                                    double& draft_s) {
    std::vector<int32_t> guesses;
    if (max_guesses <= 0) {
        return guesses;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Try 4+ token n-gram copy-match from committed history.
    constexpr int kNgram = 4;
    const auto& hist = leader().tokens;
    const int n = static_cast<int>(hist.size());
    if (n >= kNgram + 1) {
        for (int start = n - kNgram - 1; start >= 0; --start) {
            bool match = true;
            for (int j = 0; j < kNgram; ++j) {
                if (hist[static_cast<std::size_t>(start + j)] !=
                    hist[static_cast<std::size_t>(n - kNgram + j)]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const int avail = n - (start + kNgram);
                const int take = std::min(max_guesses, avail);
                for (int j = 0; j < take; ++j) {
                    guesses.push_back(hist[static_cast<std::size_t>(start + kNgram + j)]);
                }
                break;
            }
        }
    }

    if (guesses.empty()) {
        std::vector<int32_t> draft_toks;
        std::vector<float> draft_conf;
        model_->forward_draft(draft_state_,
                              anchor_token,
                              leader().last_main_hidden.empty() ? nullptr : leader().last_main_hidden.data(),
                              std::max(0, leader().state.seq_pos - 1),
                              model::ExecMode::Cheap,
                              gpu::StreamKind::Draft,
                              draft_toks,
                              draft_conf);
        const int take = std::min(max_guesses, static_cast<int>(draft_toks.size()));
        guesses.assign(draft_toks.begin(), draft_toks.begin() + take);
    }

    const auto t1 = std::chrono::steady_clock::now();
    draft_s += std::chrono::duration<double>(t1 - t0).count();
    return guesses;
}

void LaneScheduler::eval_single_cheap(int32_t tok, int pos) {
    const int V = model_->config().vocab_size;
    std::vector<float> logits;
    std::vector<float> mh;
    model_->forward_tokens(leader().state,
                           &tok,
                           1,
                           pos,
                           model::ExecMode::Cheap,
                           leader().stream,
                           logits,
                           &mh);
    leader().tokens.push_back(tok);
    token_history_.push_back(tok);
    leader().last_logits.assign(logits.begin(), logits.begin() + V);
    extract_last_main_hidden(mh, 1, leader().last_main_hidden);
}

GenerateStats LaneScheduler::generate(const std::vector<int32_t>& prompt_tokens,
                                      int max_tokens,
                                      int32_t eos_id,
                                      const std::function<void(int32_t)>& on_token) {
    return generate_impl(prompt_tokens, max_tokens, eos_id, on_token, false);
}

GenerateStats LaneScheduler::audit_generate(const std::vector<int32_t>& prompt_tokens,
                                            int max_tokens,
                                            int32_t eos_id,
                                            float audit_threshold) {
    const ScfConfig orig_cfg = cfg_.scf;
    ScfConfig audit_cfg = orig_cfg;
    audit_cfg.margin_threshold = audit_threshold;
    corrector_.set_config(audit_cfg);
    GenerateStats stats = generate_impl(prompt_tokens, max_tokens, eos_id, nullptr, true);
    corrector_.set_config(orig_cfg);
    return stats;
}

GenerateStats LaneScheduler::generate_impl(const std::vector<int32_t>& prompt_tokens_in,
                                           int max_tokens,
                                           int32_t eos_id,
                                           const std::function<void(int32_t)>& on_token,
                                           bool record_audit) {
    const std::vector<int32_t> prompt_tokens = prompt_tokens_in;
    GenerateStats stats;
    const int P = static_cast<int>(prompt_tokens.size());
    stats.prompt_tokens = P;
    if (P == 0 || max_tokens <= 0) {
        return stats;
    }

    const int V = model_->config().vocab_size;
    const auto t_prefill0 = std::chrono::steady_clock::now();

    // Longest common prefix reuse with cached token_history_ & valid KV state.
    const int max_lcp = std::min({P,
                                  static_cast<int>(token_history_.size()),
                                  leader().state.seq_pos});
    int lcp = 0;
    while (lcp < max_lcp && token_history_[static_cast<std::size_t>(lcp)] ==
                                prompt_tokens[static_cast<std::size_t>(lcp)]) {
        ++lcp;
    }
    // Ensure we have fresh last_logits/last_main_hidden for prompt_tokens.back()
    // if lcp == P but leader() had more tokens beyond P.
    if (lcp == P && lcp > 0 && leader().state.seq_pos != P) {
        lcp -= 1;
    }
    // Align prefix-cache rewind down to a multiple of max compress_ratio so we never
    // resume in the middle of an incomplete compressed-KV pooling group (cr=2).
    if (lcp > 0 && lcp < P) {
        int max_cr = 1;
        for (int cr : model_->config().compress_ratios) {
            if (cr > max_cr) max_cr = cr;
        }
        if (max_cr > 1) {
            lcp = (lcp / max_cr) * max_cr;
        }
    }
    stats.cached_prefix_tokens = lcp;

    for (auto& lane : lanes_) {
        lane.rewind(lcp);
    }
    draft_state_.rewind(lcp);
    corrector_.rewind(lcp);
    token_history_.resize(static_cast<std::size_t>(lcp));

    if (lcp < P) {
        const int suffix_len = P - lcp;
        const model::ExecMode prefill_mode =
            cfg_.prompt_exact ? model::ExecMode::Exact : model::ExecMode::Cheap;
        std::vector<float> prefill_logits;
        std::vector<float> prefill_mh;
        model_->forward_tokens(leader().state,
                               prompt_tokens.data() + lcp,
                               suffix_len,
                               lcp,
                               prefill_mode,
                               leader().stream,
                               prefill_logits,
                               &prefill_mh);
        leader().tokens = prompt_tokens;
        token_history_ = prompt_tokens;
        const std::size_t last_off = static_cast<std::size_t>(suffix_len - 1) * static_cast<std::size_t>(V);
        leader().last_logits.assign(prefill_logits.begin() + static_cast<std::ptrdiff_t>(last_off),
                                    prefill_logits.begin() + static_cast<std::ptrdiff_t>(last_off + V));
        extract_last_main_hidden(prefill_mh, suffix_len, leader().last_main_hidden);
        if (!prefill_mh.empty() && cfg_.num_lanes > 1) {
            model_->seed_draft_kv(draft_state_, prefill_mh.data(), suffix_len, lcp, gpu::StreamKind::Draft);
        }

        sync_lanes_from_leader();
        if (cfg_.prompt_exact) {
            corrector_.sync_from_leader(leader(), P);
        }
    }

    const auto t_prefill1 = std::chrono::steady_clock::now();
    stats.prefill_s = std::chrono::duration<double>(t_prefill1 - t_prefill0).count();

    const auto t_dec0 = std::chrono::steady_clock::now();
    const ScfConfig& scf_cfg = corrector_.config();

    auto emit_token = [&](int32_t tok) -> bool {
        stats.generated_ids.push_back(tok);
        stats.generated_tokens++;
        stats.timers.tokens_committed++;
        if (on_token) {
            on_token(tok);
        }
        return (eos_id >= 0 && tok == eos_id) || (stats.generated_tokens >= max_tokens);
    };

    const bool use_async_scf = (scf_cfg.parallel_corr && scf_cfg.margin_threshold > 0.0f && !record_audit);
    struct PendingEmit {
        int pos = 0;
        int32_t tok = 0;
    };
    struct PendingUnsure {
        int pos = 0;
        int32_t tok = 0;
        float margin = 0.0f;
    };
    std::deque<PendingEmit> pending_emit;
    std::deque<PendingUnsure> unsure_queue;
    bool hit_stop = false;

    auto flush_pending_up_to = [&](int exclusive_pos) -> bool {
        while (!pending_emit.empty() && pending_emit.front().pos < exclusive_pos) {
            const int32_t tok = pending_emit.front().tok;
            pending_emit.pop_front();
            if (emit_token(tok)) {
                hit_stop = true;
                return true;
            }
        }
        return false;
    };

    // Poll or wait for in-flight async SCF check. Returns true if an Overturn occurred.
    auto drain_corr = [&](bool blocking) -> bool {
        if (!corrector_.has_pending()) return false;
        CorrResult cr;
        if (blocking) {
            cr = corrector_.wait_pending();
        } else if (!corrector_.poll_done(cr)) {
            return false;
        }
        stats.timers.corr_s += cr.elapsed_s;
        if (cr.outcome == CorrOutcome::Agreed) {
            stats.timers.agreed++;
        } else if (cr.outcome == CorrOutcome::NearTieKept) {
            stats.timers.near_ties_kept++;
        } else if (cr.outcome == CorrOutcome::Overturned) {
            stats.timers.overturns++;
            pending_emit.clear();
            unsure_queue.clear();
            leader().commit_range(corrector_.scfx(), 0, cr.pos + 1);
            token_history_ = leader().tokens;
            sync_lanes_from_leader();
            if (emit_token(cr.exact_tok)) {
                hit_stop = true;
            } else {
                eval_single_cheap(cr.exact_tok, cr.pos + 1);
            }
            return true;
        }
        // Agreed or NearTieKept: commit verified prefix and dispatch next queued unsure check.
        if (unsure_queue.empty()) {
            (void)flush_pending_up_to(std::numeric_limits<int>::max());
        } else {
            const PendingUnsure next = unsure_queue.front();
            unsure_queue.pop_front();
            if (!flush_pending_up_to(next.pos)) {
                corrector_.dispatch_async(leader(), next.pos, next.tok, next.margin);
            } else {
                pending_emit.clear();
                unsure_queue.clear();
            }
        }
        return false;
    };

    while (!hit_stop && (stats.generated_tokens + static_cast<int>(pending_emit.size()) < max_tokens)) {
        if (use_async_scf) {
            if (drain_corr(/*blocking=*/false)) {
                continue;
            }
            if (hit_stop) break;
        }

        stats.timers.rounds++;
        const int pos = leader().state.seq_pos - 1;

        const MarginResult mr = compute_margin(leader().last_logits.data(), V, scf_cfg.margin_threshold);
        int32_t anchor_tok = mr.top1_id;
        if (mr.unsure) {
            if (use_async_scf) {
                if (!corrector_.has_pending()) {
                    corrector_.dispatch_async(leader(), pos, anchor_tok, mr.margin);
                } else {
                    unsure_queue.push_back(PendingUnsure{pos, anchor_tok, mr.margin});
                }
                pending_emit.push_back(PendingEmit{pos, anchor_tok});
            } else {
                const CorrResult cr = corrector_.verify_position(leader(), pos, anchor_tok, mr.margin);
                stats.timers.corr_s += cr.elapsed_s;
                if (record_audit) {
                    stats.audit_log.push_back(cr);
                }
                if (cr.outcome == CorrOutcome::Agreed) {
                    stats.timers.agreed++;
                } else if (cr.outcome == CorrOutcome::NearTieKept) {
                    stats.timers.near_ties_kept++;
                } else if (cr.outcome == CorrOutcome::Overturned) {
                    stats.timers.overturns++;
                    anchor_tok = cr.exact_tok;
                    leader().commit_range(corrector_.scfx(), 0, pos + 1);
                    sync_lanes_from_leader();
                }
                if (emit_token(anchor_tok)) {
                    hit_stop = true;
                    break;
                }
            }
        } else {
            if (use_async_scf && (!pending_emit.empty() || corrector_.has_pending())) {
                pending_emit.push_back(PendingEmit{pos, anchor_tok});
            } else {
                if (emit_token(anchor_tok)) {
                    hit_stop = true;
                    break;
                }
            }
        }

        const int remaining = max_tokens - (stats.generated_tokens + static_cast<int>(pending_emit.size()));
        const bool want_eos = (eos_id >= 0 && anchor_tok == eos_id);
        if (use_async_scf && (want_eos || remaining <= 0 || pending_emit.size() >= 16)) {
            bool overturned = false;
            while (!hit_stop && corrector_.has_pending()) {
                if (drain_corr(/*blocking=*/true)) {
                    overturned = true;
                    break;
                }
            }
            if (hit_stop) break;
            if (overturned) continue;
            if (stats.generated_tokens + static_cast<int>(pending_emit.size()) >= max_tokens) break;
            if (want_eos && pending_emit.empty()) break;
        }

        const int k_max = std::min({cfg_.draft_block_size, std::max(0, cfg_.num_lanes - 1), remaining});
        if (k_max == 0) {
            stats.timers.plain_steps++;
            const auto tc0 = std::chrono::steady_clock::now();
            eval_single_cheap(anchor_tok, pos + 1);
            const auto tc1 = std::chrono::steady_clock::now();
            stats.timers.cheap_round_s += std::chrono::duration<double>(tc1 - tc0).count();
            continue;
        }

        std::vector<int32_t> guesses = propose_guesses(anchor_tok, k_max, stats.timers.draft_s);
        const int K = static_cast<int>(guesses.size());
        if (K == 0) {
            stats.timers.plain_steps++;
            const auto tc0 = std::chrono::steady_clock::now();
            eval_single_cheap(anchor_tok, pos + 1);
            const auto tc1 = std::chrono::steady_clock::now();
            stats.timers.cheap_round_s += std::chrono::duration<double>(tc1 - tc0).count();
            continue;
        }

        stats.timers.guesses_proposed += K;

        // Evaluate anchor_tok + K guesses in one cheap batch on leader().
        std::vector<int32_t> batch;
        batch.reserve(static_cast<std::size_t>(1 + K));
        batch.push_back(anchor_tok);
        batch.insert(batch.end(), guesses.begin(), guesses.end());

        std::vector<float> batch_logits;
        std::vector<float> batch_mh;
        const auto tc0 = std::chrono::steady_clock::now();
        model_->forward_tokens(leader().state,
                               batch.data(),
                               1 + K,
                               pos + 1,
                               model::ExecMode::Cheap,
                               leader().stream,
                               batch_logits,
                               &batch_mh);
        const auto tc1 = std::chrono::steady_clock::now();
        stats.timers.cheap_round_s += std::chrono::duration<double>(tc1 - tc0).count();

        // Leader now has tokens through pos + 1 (anchor_tok) committed; guesses verified sequentially.
        leader().tokens.push_back(anchor_tok);
        token_history_.push_back(anchor_tok);

        bool finished = false;
        bool aborted = false;
        bool need_drain = false;
        const std::size_t mh_stride = batch_mh.empty()
                                          ? 0
                                          : batch_mh.size() / static_cast<std::size_t>(1 + K);

        auto queue_or_emit = [&](int emit_pos, int32_t tok) -> bool {
            if (use_async_scf && (!pending_emit.empty() || corrector_.has_pending())) {
                pending_emit.push_back(PendingEmit{emit_pos, tok});
                const int rem = max_tokens - (stats.generated_tokens + static_cast<int>(pending_emit.size()));
                if ((eos_id >= 0 && tok == eos_id) || rem <= 0 || pending_emit.size() >= 16) {
                    need_drain = true;
                }
                return (eos_id >= 0 && tok == eos_id) || rem <= 0;
            }
            if (emit_token(tok)) {
                hit_stop = true;
                return true;
            }
            return false;
        };

        for (int i = 0; i < K; ++i) {
            const int cur_p = pos + 1 + i;
            const float* row_logits = batch_logits.data() +
                                      static_cast<std::size_t>(i) * static_cast<std::size_t>(V);
            const MarginResult g_mr = compute_margin(row_logits, V, scf_cfg.margin_threshold);
            int32_t cheap_tok = g_mr.top1_id;

            if (g_mr.unsure) {
                if (use_async_scf) {
                    if (!corrector_.has_pending()) {
                        LaneContext snap;
                        snap.commit_range(leader(), 0, cur_p + 1);
                        corrector_.dispatch_async(snap, cur_p, cheap_tok, g_mr.margin);
                    } else {
                        unsure_queue.push_back(PendingUnsure{cur_p, cheap_tok, g_mr.margin});
                    }
                } else {
                    // Build a snapshot of leader up to cur_p + 1 for corrector.
                    LaneContext snap;
                    snap.commit_range(leader(), 0, cur_p + 1);
                    corrector_.dispatch_async(snap, cur_p, cheap_tok, g_mr.margin);
                    const CorrResult cr = corrector_.wait_pending();
                    stats.timers.corr_s += cr.elapsed_s;
                    if (record_audit) {
                        stats.audit_log.push_back(cr);
                    }
                    if (cr.outcome == CorrOutcome::Agreed) {
                        stats.timers.agreed++;
                    } else if (cr.outcome == CorrOutcome::NearTieKept) {
                        stats.timers.near_ties_kept++;
                    } else if (cr.outcome == CorrOutcome::Overturned) {
                        stats.timers.overturns++;
                        cheap_tok = cr.exact_tok;
                        // Restore K=2 exact rows into leader and abort remaining guesses.
                        leader().commit_range(corrector_.scfx(), 0, cur_p + 1);
                        token_history_ = leader().tokens;
                        sync_lanes_from_leader();

                        finished = emit_token(cheap_tok);
                        if (!finished) {
                            eval_single_cheap(cheap_tok, cur_p + 1);
                        }
                        aborted = true;
                        break;
                    }
                }
            }

            if (cheap_tok == guesses[static_cast<std::size_t>(i)]) {
                stats.timers.guesses_accepted++;
                leader().tokens.push_back(cheap_tok);
                token_history_.push_back(cheap_tok);
                const bool stop_spec = queue_or_emit(cur_p, cheap_tok);
                if (stop_spec) {
                    leader().rewind(cur_p + 2);
                    token_history_ = leader().tokens;
                    if (!use_async_scf || !corrector_.has_pending()) {
                        finished = true;
                    } else {
                        need_drain = true;
                    }
                    aborted = true;
                    break;
                }
            } else {
                // Guess rejected: rewind leader to cur_p + 1, emit/queue cheap_tok, advance 1 cheap step.
                leader().rewind(cur_p + 1);
                token_history_ = leader().tokens;
                const bool stop_spec = queue_or_emit(cur_p, cheap_tok);
                if (stop_spec) {
                    if (!use_async_scf || !corrector_.has_pending()) {
                        finished = true;
                    } else {
                        need_drain = true;
                    }
                } else {
                    eval_single_cheap(cheap_tok, cur_p + 1);
                }
                aborted = true;
                break;
            }
        }

        if (finished) {
            break;
        }

        if (use_async_scf && need_drain) {
            bool overturned = false;
            while (!hit_stop && corrector_.has_pending()) {
                if (drain_corr(/*blocking=*/true)) {
                    overturned = true;
                    break;
                }
            }
            if (hit_stop) break;
            if (overturned) continue;
            if (stats.generated_tokens + static_cast<int>(pending_emit.size()) >= max_tokens) break;
        }

        if (!aborted) {
            // All K guesses accepted! Update leader's last_logits/last_main_hidden from row K.
            const std::size_t last_off = static_cast<std::size_t>(K) * static_cast<std::size_t>(V);
            leader().last_logits.assign(batch_logits.begin() + static_cast<std::ptrdiff_t>(last_off),
                                        batch_logits.begin() + static_cast<std::ptrdiff_t>(last_off + V));
            if (mh_stride > 0) {
                if (K > 0) {
                    model_->seed_draft_kv(draft_state_, batch_mh.data(), K, pos + 1, gpu::StreamKind::Draft);
                }
                const std::size_t mh_off = static_cast<std::size_t>(K) * mh_stride;
                leader().last_main_hidden.assign(
                    batch_mh.begin() + static_cast<std::ptrdiff_t>(mh_off),
                    batch_mh.begin() + static_cast<std::ptrdiff_t>(mh_off + mh_stride));
            }
        }
    }

    // Ensure any background SCF job and queued tokens are cleanly drained before returning.
    while (!hit_stop && corrector_.has_pending()) {
        (void)drain_corr(/*blocking=*/true);
    }
    if (!hit_stop && !pending_emit.empty()) {
        (void)flush_pending_up_to(std::numeric_limits<int>::max());
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    stats.decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    stats.tok_per_s = (stats.decode_s > 0.0)
                          ? (static_cast<double>(stats.generated_tokens) / stats.decode_s)
                          : 0.0;
    return stats;
}

}  // namespace promethevs::runtime
