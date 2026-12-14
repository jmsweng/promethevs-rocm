#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

#include "model/moe_traits.hpp"
#include "runtime/lane_scheduler.hpp"

namespace promethevs::runtime {

uint64_t hash_model_config(const model::MoEModelConfig& cfg);

bool save_state(const std::string& path,
                const LaneScheduler& sched,
                const std::unordered_map<std::string, std::string>& identity,
                std::string& err);

bool load_state(const std::string& path,
                LaneScheduler& sched,
                const std::unordered_map<std::string, std::string>& expected_identity,
                bool strict_identity,
                std::string& err);

struct HintRecord {
    int version = 1;
    std::string action = "retain";
    std::string tool_name;
    std::string state_path;
    int prefix_tokens = 0;
    std::unordered_map<std::string, std::string> meta;
};

bool save_hint(const std::string& path, const HintRecord& hint, std::string& err);
bool load_hint(const std::string& path, HintRecord& hint, std::string& err);

class BetweenTurnController {
public:
    enum class TurnAction {
        Retain,
        Preload,
        Park,
    };

    static std::optional<std::string> detect_tool_call(std::string_view text);

    TurnAction decide_action(std::string_view assistant_output,
                             bool expect_tool_return = true);

    void start_preload(const std::string& state_path);
    void cancel_preload();
    void on_new_arrival() { cancel_preload(); }

    bool is_preload_active() const { return preload_active_; }
    bool is_preload_cancelled() const { return preload_cancelled_; }
    const std::string& pending_state_path() const { return pending_state_path_; }

private:
    bool preload_active_ = false;
    bool preload_cancelled_ = false;
    std::string pending_state_path_;
};

}  // namespace promethevs::runtime
