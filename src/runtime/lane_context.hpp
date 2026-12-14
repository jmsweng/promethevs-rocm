#pragma once

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "gpu/backend.hpp"
#include "model/moe_traits.hpp"

namespace promethevs::runtime {

struct LaneContext {
    model::ForwardState state;
    gpu::StreamKind stream = gpu::StreamKind::Lane0;
    int lane_id = 0;
    std::vector<int32_t> tokens;
    std::vector<float> last_logits;
    std::vector<float> last_main_hidden;

    void init(const model::MoEModelConfig& cfg,
              int max_seq,
              gpu::StreamKind stream_kind,
              int id) {
        stream = stream_kind;
        lane_id = id;
        state.init(cfg, max_seq);
        tokens.clear();
        last_logits.clear();
        last_main_hidden.clear();
    }

    void reset() {
        state.reset();
        tokens.clear();
        last_logits.clear();
        last_main_hidden.clear();
    }

    void rewind(int p0) {
        if (p0 < 0) p0 = 0;
        state.rewind(p0);
        if (static_cast<int>(tokens.size()) > p0) {
            tokens.resize(static_cast<std::size_t>(p0));
        }
        if (p0 == 0) {
            last_logits.clear();
            last_main_hidden.clear();
        }
    }

    void commit_range(const LaneContext& src, int p0, int p1) {
        if (p0 < 0) p0 = 0;
        if (p1 < p0) p1 = p0;

        state.copy_from(src.state);
        if (state.seq_pos > p1) {
            state.rewind(p1);
        }

        const int src_len = static_cast<int>(src.tokens.size());
        const int copy_end = std::min(p1, src_len);
        if (p0 == 0 || static_cast<int>(tokens.size()) < p0) {
            tokens.assign(src.tokens.begin(), src.tokens.begin() + copy_end);
        } else {
            tokens.resize(static_cast<std::size_t>(copy_end));
            for (int i = p0; i < copy_end; ++i) {
                tokens[static_cast<std::size_t>(i)] = src.tokens[static_cast<std::size_t>(i)];
            }
        }

        if (p1 >= src.state.seq_pos) {
            last_logits = src.last_logits;
            last_main_hidden = src.last_main_hidden;
        }
    }
};

struct RoundTimers {
    int rounds = 0;
    int plain_steps = 0;
    double draft_s = 0.0;
    double cheap_round_s = 0.0;
    double corr_s = 0.0;
    int overturns = 0;
    int near_ties_kept = 0;
    int agreed = 0;
    int tokens_committed = 0;
    int guesses_proposed = 0;
    int guesses_accepted = 0;

    std::string summary_string() const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(2)
           << "rounds=" << rounds
           << " plain_steps=" << plain_steps
           << " tokens_committed=" << tokens_committed
           << " guesses=" << guesses_accepted << "/" << guesses_proposed
           << " agreed=" << agreed
           << " near_ties_kept=" << near_ties_kept
           << " overturns=" << overturns
           << " draft_ms=" << (draft_s * 1000.0)
           << " cheap_ms=" << (cheap_round_s * 1000.0)
           << " corr_ms=" << (corr_s * 1000.0);
        return os.str();
    }
};

}  // namespace promethevs::runtime
