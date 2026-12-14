#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "model/moe_traits.hpp"
#include "runtime/lane_context.hpp"
#include "runtime/scf_corrector.hpp"
#include "tokenizer/hf_tokenizer.hpp"

namespace promethevs::runtime {

struct SchedulerConfig {
    int num_lanes = 5;
    int draft_block_size = 5;
    float expert_skip = 0.12f;
    bool prompt_exact = true;
    int max_seq_len = 4096;
    ScfConfig scf;
};

struct GenerateStats {
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    int generated_tokens = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double tok_per_s = 0.0;
    RoundTimers timers;
    std::vector<int32_t> generated_ids;
    std::vector<CorrResult> audit_log;
};

class LaneScheduler {
public:
    LaneScheduler(model::MoEModel* model,
                  const tokenizer::HfTokenizer* tok = nullptr,
                  SchedulerConfig cfg = {});

    GenerateStats generate(const std::vector<int32_t>& prompt_tokens,
                           int max_tokens,
                           int32_t eos_id = -1,
                           const std::function<void(int32_t)>& on_token = nullptr);

    GenerateStats audit_generate(const std::vector<int32_t>& prompt_tokens,
                                 int max_tokens,
                                 int32_t eos_id = -1,
                                 float audit_threshold = 0.90f);

    const LaneContext& leader() const { return lanes_[0]; }
    LaneContext& leader() { return lanes_[0]; }

    void reset_state();
    void sync_lanes_from_leader();

    const std::vector<int32_t>& token_history() const { return token_history_; }
    void set_token_history(std::vector<int32_t> hist) { token_history_ = std::move(hist); }

    const model::ForwardState& draft_state() const { return draft_state_; }
    model::ForwardState& draft_state() { return draft_state_; }
    const ScfCorrector& corrector() const { return corrector_; }
    ScfCorrector& corrector() { return corrector_; }

    const SchedulerConfig& config() const { return cfg_; }
    model::MoEModel* model() const { return model_; }

private:
    GenerateStats generate_impl(const std::vector<int32_t>& prompt_tokens,
                                int max_tokens,
                                int32_t eos_id,
                                const std::function<void(int32_t)>& on_token,
                                bool record_audit);

    std::vector<int32_t> propose_guesses(int32_t anchor_token, int max_guesses, double& draft_s);

    void eval_single_cheap(int32_t tok, int pos);

    model::MoEModel* model_ = nullptr;
    const tokenizer::HfTokenizer* tok_ = nullptr;
    SchedulerConfig cfg_;

    std::vector<LaneContext> lanes_;
    model::ForwardState draft_state_;
    ScfCorrector corrector_;
    std::vector<int32_t> token_history_;
};

}  // namespace promethevs::runtime
