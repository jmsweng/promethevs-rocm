#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "formats/b2_format.hpp"
#include "gpu/cpu_ref_backend.hpp"
#include "model/deepseek_v41.hpp"
#include "model/moe_traits.hpp"
#include "runtime/lane_context.hpp"
#include "runtime/lane_scheduler.hpp"
#include "runtime/scf_corrector.hpp"
#include "runtime/state_store.hpp"
#include "tokenizer/hf_tokenizer.hpp"

namespace {

using namespace promethevs::model;
using namespace promethevs::gpu;
using namespace promethevs::runtime;
using namespace promethevs::tokenizer;

MoEModelConfig make_tiny_config() {
    MoEModelConfig cfg;
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.n_layers = 4;
    cfg.n_mtp_layers = 1;
    cfg.n_heads = 4;
    cfg.head_dim = 64;
    cfg.qk_rope_head_dim = 32;
    cfg.q_lora_rank = 64;
    cfg.o_lora_rank = 32;
    cfg.o_groups = 2;
    cfg.n_routed_experts = 8;
    cfg.n_activated_experts = 2;
    cfg.dspark_n_routed_experts = 4;
    cfg.dspark_n_activated_experts = 2;
    cfg.dspark_block_size = 3;
    cfg.dspark_noise_token_id = 0;
    cfg.dspark_markov_rank = 32;
    cfg.dspark_target_layer_ids = {2, 3};
    cfg.hc_mult = 4;
    cfg.hc_sinkhorn_iters = 20;
    cfg.hc_eps = 1e-4f;
    cfg.norm_eps = 1e-6f;
    cfg.swiglu_limit = 7.0f;
    cfg.route_scale = 1.0f;
    cfg.window_size = 16;
    cfg.compress_ratios = {0, 2, 1, 1, 0};
    cfg.kv_source_layers = {1, 2};
    cfg.index_source_layers = {1, 2, 3};
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 32;
    cfg.index_topk = 8;
    cfg.candidate_source_layer = 2;
    cfg.candidate_topk_blocks = 4;
    cfg.candidate_block_size = 2;
    cfg.rope_theta = 10000.0f;
    cfg.compress_rope_theta = 10000.0f;
    cfg.original_seq_len = 4096;
    cfg.rope_factor = 40.0f;
    cfg.beta_fast = 32.0f;
    cfg.beta_slow = 1.0f;
    cfg.engram_layer_ids = {1};
    cfg.engram_num_embeddings = {128};
    cfg.engram_max_ngram_size = 3;
    cfg.engram_n_heads = 2;
    cfg.engram_head_dim = 32;
    cfg.engram_pad_token_id = 0;
    cfg.engram_compressed_vocab_size = 256;
    cfg.max_seq_len = 64;
    return cfg;
}

void attach_perturbed_b2(DeepSeekV41Model& model, const MoEModelConfig& cfg) {
    const uint32_t D_u = static_cast<uint32_t>(cfg.hidden_size);
    const uint32_t FF_u = static_cast<uint32_t>(cfg.moe_intermediate_size);
    std::vector<uint8_t> c_ff_d(static_cast<std::size_t>(FF_u) * (D_u / 2), 0x21u);
    std::vector<uint8_t> s_ff_d(static_cast<std::size_t>(FF_u) * (D_u / 32), 123u);
    std::vector<uint8_t> c_d_ff(static_cast<std::size_t>(D_u) * (FF_u / 2), 0x13u);
    std::vector<uint8_t> s_d_ff(static_cast<std::size_t>(D_u) * (FF_u / 32), 123u);
    std::vector<uint8_t> b2_w1(hv41b2::section_bytes(FF_u, D_u));
    std::vector<uint8_t> b2_w2(hv41b2::section_bytes(D_u, FF_u));
    std::vector<uint8_t> b2_w3(hv41b2::section_bytes(FF_u, D_u));
    hv41b2::encode_matrix(c_ff_d.data(), s_ff_d.data(), FF_u, D_u, 0, 0, 1, b2_w1.data());
    hv41b2::encode_matrix(c_d_ff.data(), s_d_ff.data(), D_u, FF_u, 0, 0, 2, b2_w2.data());
    hv41b2::encode_matrix(c_ff_d.data(), s_ff_d.data(), FF_u, D_u, 0, 0, 3, b2_w3.data());
    for (int l = 0; l < cfg.n_layers; ++l) {
        for (int e = 0; e < cfg.n_routed_experts; ++e) {
            model.attach_b2_expert(l, e, b2_w1, b2_w2, b2_w3);
        }
    }
}

int32_t argmax_lowest(const float* p, int n) {
    int32_t best = 0;
    float best_v = p[0];
    for (int i = 1; i < n; ++i) {
        if (p[i] > best_v) {
            best_v = p[i];
            best = i;
        }
    }
    return best;
}

std::string make_tiny_tokenizer_json() {
    // Minimal tokenizer.json with vocab:
    // 0:"<bos>", 1:"hello", 2:"world", 3:"5", 4:"+", 5:"foo", 6:"bar", 7:"<eos>"
    return R"({
  "model": {
    "type": "BPE",
    "vocab": {
      "<bos>": 0,
      "hello": 1,
      "world": 2,
      "5": 3,
      "+": 4,
      "foo": 5,
      "bar": 6,
      "<eos>": 7
    },
    "merges": []
  },
  "added_tokens": [
    {"id": 0, "content": "<bos>", "special": true},
    {"id": 7, "content": "<eos>", "special": true}
  ]
})";
}

// Deterministic mock MoEModel for testing near-tie acceptance and K=2 overturn rewrite.
class MockScfModel final : public MoEModel {
public:
    explicit MockScfModel(int vocab_size = 8) {
        cfg_ = make_tiny_config();
        cfg_.vocab_size = vocab_size;
        cfg_.n_layers = 1;
        cfg_.dspark_block_size = 3;
        cfg_.dspark_target_layer_ids = {0};
        cfg_.engram_layer_ids.clear();
        cfg_.engram_num_embeddings.clear();
        cfg_.compress_ratios = {0, 0};
    }

    const MoEModelConfig& config() const override { return cfg_; }

    // Scenario 1 (near_tie_mode = true):
    //   At pos 1 (last prompt token), Cheap predicts tok=1 ("hello") with small margin,
    //   Exact prefers tok=2 ("world") by gap 0.25 (< 0.50) -> NearTieKept!
    //   At pos 2, Cheap predicts tok=3 ("5", bad tie piece!) with small margin,
    //   Exact prefers tok=4 ("+") by gap 0.20 (< 0.50) -> Overturned to 4!
    // Scenario 2 (near_tie_mode = false, overturn_rewrite_mode):
    //   Draft guesses [5, 6, 5] after anchor.
    //   At pos 2 (guess 0 = 5): Cheap agrees with 5 (margin high), accepted.
    //   At pos 3 (guess 1 = 6): Cheap is unsure and disagrees with Exact (Overturned to 2!),
    //   K=2 rewrite re-runs pos 2 and pos 3 in Exact mode, storing exact marker in window_kv[0]
    //   so subsequent pos 4 depends on exact KV at pos 3!
    bool near_tie_mode = true;
    int exact_rewrite_calls = 0;

    void forward_tokens(ForwardState& state,
                        const int32_t* token_ids,
                        int seqlen,
                        int start_pos,
                        ExecMode mode,
                        promethevs::gpu::StreamKind /*stream*/,
                        std::vector<float>& out_logits,
                        std::vector<float>* out_main_hidden) override {
        if (state.layers.empty()) {
            state.init(cfg_);
        }
        const int V = cfg_.vocab_size;
        out_logits.assign(static_cast<std::size_t>(seqlen) * V, -10.0f);
        if (out_main_hidden) {
            out_main_hidden->assign(static_cast<std::size_t>(seqlen) * cfg_.hidden_size, 0.0f);
        }

        if (mode == ExecMode::Exact && seqlen == 2 && !near_tie_mode) {
            exact_rewrite_calls++;
        }

        for (int t = 0; t < seqlen; ++t) {
            const int pos = start_pos + t;
            const int32_t tok = token_ids[t];
            float* row = out_logits.data() + static_cast<std::size_t>(t) * V;

            // Record (mode, tok) into layer 0 window_kv so K=2 rewrite state is observable.
            const int widx = pos % cfg_.window_size;
            state.layers[0].window_kv[static_cast<std::size_t>(widx) * cfg_.head_dim] =
                (mode == ExecMode::Exact) ? 1.0f : 0.0f;
            state.layers[0].window_kv[static_cast<std::size_t>(widx) * cfg_.head_dim + 1] =
                static_cast<float>(tok);

            if (near_tie_mode) {
                if (pos == 1) {
                    if (mode == ExecMode::Cheap) {
                        row[1] = 1.10f;  // "hello"
                        row[2] = 1.00f;  // margin = 0.10 < 0.45 -> unsure
                    } else {
                        row[2] = 2.25f;  // "world"
                        row[1] = 2.00f;  // exact_gap = 0.25 < 0.50, non-digit -> NearTieKept!
                    }
                } else if (pos == 2) {
                    if (mode == ExecMode::Cheap) {
                        row[3] = 1.10f;  // "5" (digit!)
                        row[4] = 1.00f;  // margin = 0.10 < 0.45 -> unsure
                    } else {
                        row[4] = 2.20f;  // "+"
                        row[3] = 2.00f;  // exact_gap = 0.20 < 0.50, but "5" is bad tie -> Overturned!
                    }
                } else {
                    row[6] = 5.0f;
                }
            } else {
                // K=2 overturn rewrite mode: prompt [0, 1] -> pos 1 predicts 2
                if (pos == 1) {
                    row[2] = 5.0f;
                } else if (pos == 2) {
                    // Anchor=2 at pos 2 -> predicts guess_0 = 5 (confident)
                    row[5] = 5.0f;
                } else if (pos == 3) {
                    // Guess_0=5 at pos 3 -> Cheap predicts 6 (unsure), Exact overturns to 2!
                    if (mode == ExecMode::Cheap) {
                        row[6] = 1.05f;
                        row[2] = 1.00f;
                    } else {
                        row[2] = 3.00f;
                        row[6] = 1.00f;
                    }
                } else if (pos == 4) {
                    // Depends on exact KV at pos 3!
                    const bool prev_exact =
                        (state.layers[0].window_kv[static_cast<std::size_t>(3 % cfg_.window_size) * cfg_.head_dim] > 0.5f);
                    if (prev_exact && tok == 2) {
                        row[6] = 5.0f;
                    } else {
                        row[1] = 5.0f;
                    }
                } else {
                    row[6] = 5.0f;
                }
            }
        }
        state.seq_pos = start_pos + seqlen;
    }

    void forward_draft(ForwardState& state,
                       int32_t /*anchor_token*/,
                       const float* /*main_hidden*/,
                       int start_pos,
                       ExecMode /*mode*/,
                       promethevs::gpu::StreamKind /*stream*/,
                       std::vector<int32_t>& out_tokens,
                       std::vector<float>& out_conf) override {
        // Propose [5, 6, 5] so guess 0 (5) is accepted and guess 1 (6) is overturned.
        out_tokens = {5, 6, 5};
        out_conf = {0.9f, 0.9f, 0.9f};
        state.dspark_pos = start_pos + 1;
    }

private:
    MoEModelConfig cfg_;
};

bool test_margin_and_bad_tie() {
    std::cout << "[1] Testing compute_margin & is_bad_tie_piece...\n";
    // Lowest index tie-break
    std::vector<float> l1 = {2.0f, 2.0f, 1.0f};
    MarginResult m1 = compute_margin(l1.data(), 3, 0.45f);
    if (m1.top1_id != 0 || m1.top2_id != 1 || m1.margin != 0.0f || !m1.unsure) {
        std::cerr << "FAIL: tie-break lowest index\n";
        return false;
    }

    // NaN ALWAYS sets unsure = true (even if threshold is -1e9)
    std::vector<float> l2 = {std::numeric_limits<float>::quiet_NaN(), 3.0f, 1.0f};
    MarginResult m2 = compute_margin(l2.data(), 3, -1e9f);
    if (!std::isnan(m2.margin) || !m2.unsure) {
        std::cerr << "FAIL: NaN margin did not set unsure=true\n";
        return false;
    }

    // Confident margin
    std::vector<float> l3 = {1.0f, 2.5f, 1.5f};
    MarginResult m3 = compute_margin(l3.data(), 3, 0.45f);
    if (m3.top1_id != 1 || m3.top2_id != 2 || std::fabs(m3.margin - 1.0f) > 1e-6f || m3.unsure) {
        std::cerr << "FAIL: confident margin\n";
        return false;
    }

    // is_bad_tie_piece
    if (!is_bad_tie_piece("") || !is_bad_tie_piece("5") || !is_bad_tie_piece("a9b") ||
        !is_bad_tie_piece("+") || !is_bad_tie_piece("x=1") || !is_bad_tie_piece("10%")) {
        std::cerr << "FAIL: bad tie piece not flagged\n";
        return false;
    }
    if (is_bad_tie_piece("hello") || is_bad_tie_piece(" world")) {
        std::cerr << "FAIL: good tie piece flagged as bad\n";
        return false;
    }
    std::cout << "  PASSED.\n";
    return true;
}

bool test_exact_parity_mode() {
    std::cout << "[2] Testing Exact parity mode (margin_threshold=1e9, tie_accept_gap=0.0)...\n";
    auto cfg = make_tiny_config();
    CpuRefBackend backend(false);
    DeepSeekV41Model model(cfg, &backend);
    model.init_synthetic_weights(42);
    attach_perturbed_b2(model, cfg);

    const std::vector<int32_t> prompt = {1, 5, 12, 42, 7, 99};
    const int gen_len = 6;

    // Plain step-by-step Exact reference
    ForwardState ref_st;
    ref_st.init(cfg);
    std::vector<float> ref_logits;
    model.forward_tokens(ref_st, prompt.data(), static_cast<int>(prompt.size()), 0,
                         ExecMode::Exact, StreamKind::Lane0, ref_logits);
    std::vector<int32_t> ref_ids;
    int pos = static_cast<int>(prompt.size());
    for (int i = 0; i < gen_len; ++i) {
        const float* last = ref_logits.data() +
                            (ref_logits.size() - static_cast<std::size_t>(cfg.vocab_size));
        int32_t tok = argmax_lowest(last, cfg.vocab_size);
        ref_ids.push_back(tok);
        if (i + 1 < gen_len) {
            model.forward_tokens(ref_st, &tok, 1, pos, ExecMode::Exact, StreamKind::Lane0, ref_logits);
            pos++;
        }
    }

    // LaneScheduler in Exact parity mode
    SchedulerConfig scfg;
    scfg.num_lanes = 5;
    scfg.draft_block_size = 4;
    scfg.expert_skip = 0.12f;
    scfg.prompt_exact = true;
    scfg.max_seq_len = cfg.max_seq_len;
    scfg.scf.margin_threshold = 1e9f;
    scfg.scf.tie_accept_gap = 0.0f;
    scfg.scf.hist_k = 2;
    scfg.scf.parallel_corr = true;

    LaneScheduler sched(&model, nullptr, scfg);
    std::vector<int32_t> cb_ids;
    GenerateStats st = sched.generate(prompt, gen_len, -1,
                                      [&](int32_t t) { cb_ids.push_back(t); });
    if (st.generated_ids != ref_ids || cb_ids != ref_ids) {
        std::cerr << "FAIL: Exact parity mismatch!\n  ref:";
        for (int32_t x : ref_ids) std::cerr << " " << x;
        std::cerr << "\n  got:";
        for (int32_t x : st.generated_ids) std::cerr << " " << x;
        std::cerr << "\n";
        return false;
    }
    std::cout << "  PASSED (" << st.timers.summary_string() << ").\n";
    return true;
}

bool test_near_tie_and_k2_rewrite() {
    std::cout << "[3] Testing Near-tie acceptance & K=2 overturn rewrite...\n";
    HfTokenizer tok;
    if (!tok.load_json_blob(make_tiny_tokenizer_json())) {
        std::cerr << "FAIL: could not load tiny tokenizer\n";
        return false;
    }

    // 3a. Near-tie acceptance vs digit overturn
    {
        MockScfModel mock(8);
        mock.near_tie_mode = true;
        SchedulerConfig scfg;
        scfg.num_lanes = 1;  // plain step-by-step to isolate near-tie logic
        scfg.prompt_exact = false;
        scfg.max_seq_len = 32;
        scfg.scf.margin_threshold = 0.45f;
        scfg.scf.tie_accept_gap = 0.50f;
        scfg.scf.hist_k = 2;
        scfg.scf.parallel_corr = true;

        LaneScheduler sched(&mock, &tok, scfg);
        GenerateStats st = sched.generate({0, 1}, 2, -1);
        // Step 0 (pos 1): cheap=1 ("hello"), exact=2 ("world"), gap=0.25 < 0.50 -> NearTieKept -> 1!
        // Step 1 (pos 2): cheap=3 ("5", digit!), exact=4 ("+"), gap=0.20 < 0.50 -> Overturned -> 4!
        if (st.generated_ids != std::vector<int32_t>({1, 4}) ||
            st.timers.near_ties_kept != 1 || st.timers.overturns != 1) {
            std::cerr << "FAIL: near-tie / bad-tie behavior mismatch ("
                      << st.timers.summary_string() << ")\n";
            return false;
        }
    }

    // 3b. Speculative K=2 overturn rewrite + downstream guess abort
    {
        MockScfModel mock(8);
        mock.near_tie_mode = false;
        SchedulerConfig scfg;
        scfg.num_lanes = 5;
        scfg.draft_block_size = 3;
        scfg.max_seq_len = 32;
        scfg.scf.margin_threshold = 0.45f;
        scfg.scf.tie_accept_gap = 0.50f;
        scfg.scf.hist_k = 2;
        scfg.scf.parallel_corr = true;

        LaneScheduler sched(&mock, &tok, scfg);
        GenerateStats st = sched.generate({0, 1}, 4, -1);
        // pos 1 -> anchor=2; draft=[5, 6, 5]
        // pos 2 -> guess_0=5 accepted
        // pos 3 -> guess_1=6 overturned to 2 (K=2 rewrite of pos 2..3 in Exact!)
        // pos 4 -> sees Exact KV at pos 3 + tok=2 -> emits 6!
        if (st.generated_ids != std::vector<int32_t>({2, 5, 2, 6}) ||
            st.timers.overturns != 1 || mock.exact_rewrite_calls < 1) {
            std::cerr << "FAIL: K=2 overturn rewrite mismatch ("
                      << st.timers.summary_string() << "), got:";
            for (int32_t x : st.generated_ids) std::cerr << " " << x;
            std::cerr << "\n";
            return false;
        }
    }

    std::cout << "  PASSED.\n";
    return true;
}

bool test_hvst_persistence() {
    std::cout << "[4] Testing .hvst save/restore, strict identity refusal & continuation...\n";
    auto cfg = make_tiny_config();
    CpuRefBackend backend(false);
    DeepSeekV41Model model(cfg, &backend);
    model.init_synthetic_weights(42);
    attach_perturbed_b2(model, cfg);

    SchedulerConfig scfg;
    scfg.num_lanes = 5;
    scfg.draft_block_size = 3;
    scfg.expert_skip = 0.12f;
    scfg.prompt_exact = true;
    scfg.max_seq_len = cfg.max_seq_len;

    const std::vector<int32_t> prompt = {1, 5, 12, 42};
    const std::string path = "/tmp/test_scf_state.hvst";
    const std::unordered_map<std::string, std::string> id_ok = {
        {"model", "deepseek_v41_tiny"},
        {"expert_skip", "0.12"},
    };
    const std::unordered_map<std::string, std::string> id_bad = {
        {"model", "deepseek_v41_tiny"},
        {"expert_skip", "0.25"},
    };

    std::vector<int32_t> cont_orig;
    std::vector<int32_t> next_prompt;
    {
        LaneScheduler sched1(&model, nullptr, scfg);
        GenerateStats st1 = sched1.generate(prompt, 3, -1);
        std::string err;
        if (!save_state(path, sched1, id_ok, err)) {
            std::cerr << "FAIL: save_state: " << err << "\n";
            return false;
        }
        next_prompt = prompt;
        next_prompt.insert(next_prompt.end(), st1.generated_ids.begin(), st1.generated_ids.end());
        GenerateStats st_cont = sched1.generate(next_prompt, 4, -1);
        cont_orig = st_cont.generated_ids;
    }

    LaneScheduler sched2(&model, nullptr, scfg);
    std::string err;
    if (load_state(path, sched2, id_bad, true, err)) {
        std::cerr << "FAIL: strict_identity=true should have refused mismatched identity\n";
        return false;
    }
    if (!load_state(path, sched2, id_ok, true, err)) {
        std::cerr << "FAIL: load_state failed: " << err << "\n";
        return false;
    }

    const int saved_seq_pos = sched2.leader().state.seq_pos;
    GenerateStats st2 = sched2.generate(next_prompt, 4, -1);
    if (st2.cached_prefix_tokens != saved_seq_pos ||
        st2.generated_ids != cont_orig) {
        std::cerr << "FAIL: restored continuation mismatch (cached="
                  << st2.cached_prefix_tokens << " expected=" << saved_seq_pos << ")\n  orig:";
        for (auto x : cont_orig) std::cerr << " " << x;
        std::cerr << "\n  rest:";
        for (auto x : st2.generated_ids) std::cerr << " " << x;
        std::cerr << "\n";
        return false;
    }
    std::remove(path.c_str());
    std::cout << "  PASSED.\n";
    return true;
}

bool test_hvhint_and_between_turn() {
    std::cout << "[5] Testing .hvhint round-trip & BetweenTurnController...\n";
    const std::string hpath = "/tmp/test_scf_hint.hvhint";
    HintRecord h_in;
    h_in.version = 1;
    h_in.action = "preload";
    h_in.tool_name = "get_weather";
    h_in.state_path = "/tmp/test_scf_state.hvst";
    h_in.prefix_tokens = 128;
    h_in.meta["turn"] = "3";

    std::string err;
    if (!save_hint(hpath, h_in, err)) {
        std::cerr << "FAIL: save_hint: " << err << "\n";
        return false;
    }
    HintRecord h_out;
    if (!load_hint(hpath, h_out, err)) {
        std::cerr << "FAIL: load_hint: " << err << "\n";
        return false;
    }
    if (h_out.version != 1 || h_out.action != "preload" ||
        h_out.tool_name != "get_weather" || h_out.state_path != h_in.state_path ||
        h_out.prefix_tokens != 128 || h_out.meta["turn"] != "3") {
        std::cerr << "FAIL: hint round-trip mismatch\n";
        return false;
    }
    std::remove(hpath.c_str());

    const std::string dsml =
        "Let me check.\n<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"get_weather\">\n"
        "<parameter name=\"city\">Austin</parameter>\n</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>";
    auto detected = BetweenTurnController::detect_tool_call(dsml);
    if (!detected.has_value() || *detected != "get_weather") {
        std::cerr << "FAIL: DSML tool-call boundary not detected\n";
        return false;
    }

    BetweenTurnController btc;
    if (btc.decide_action(dsml, true) != BetweenTurnController::TurnAction::Preload) {
        std::cerr << "FAIL: expected Preload action\n";
        return false;
    }
    btc.start_preload("/tmp/state.hvst");
    if (!btc.is_preload_active() || btc.is_preload_cancelled()) {
        std::cerr << "FAIL: preload not active\n";
        return false;
    }
    btc.on_new_arrival();
    if (btc.is_preload_active() || !btc.is_preload_cancelled()) {
        std::cerr << "FAIL: on_new_arrival did not cancel preload\n";
        return false;
    }
    std::cout << "  PASSED.\n";
    return true;
}

}  // namespace

int main() {
    if (!test_margin_and_bad_tie()) return 1;
    if (!test_exact_parity_mode()) return 1;
    if (!test_near_tie_and_k2_rewrite()) return 1;
    if (!test_hvst_persistence()) return 1;
    if (!test_hvhint_and_between_turn()) return 1;
    std::cout << "ALL M5 SCF/SCHEDULER/STATE TESTS PASSED.\n";
    return 0;
}
