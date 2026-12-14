#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "gpu/cpu_ref_backend.hpp"
#ifdef PROMETHEVS_HAS_HIP
#include "gpu/hip_backend.hpp"
#endif
#include "model/deepseek_v41.hpp"
#include "model/moe_traits.hpp"
#include "runtime/lane_scheduler.hpp"
#include "runtime/state_store.hpp"
#include "server/http_server.hpp"
#include "tokenizer/hf_tokenizer.hpp"

namespace {

std::atomic<bool> g_shutdown_requested{false};

void signal_handler(int /*sig*/) {
    g_shutdown_requested.store(true);
}

struct ServerArgs {
    std::string model_dir;
    std::string tokenizer_path;
    std::string state_dir = "./states";
    uint16_t port = 8099;
    int lanes = 5;
    float scf_margin = 0.45f;
    float scf_tie = 0.50f;
    int scf_hist_k = 2;
    float expert_skip = 0.12f;
    bool force_cpu = false;
    bool synthetic_smoke = false;
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  --model-dir <dirs>      Semicolon-separated safetensors directories\n"
        "  --tokenizer <path>      Path to HuggingFace tokenizer.json\n"
        "  --state-dir <dir>       Directory for .hvst state snapshots (default: ./states)\n"
        "  --port <N>              Loopback HTTP listen port (default: 8099)\n"
        "  --lanes <N>             Number of speculative lanes (default: 5)\n"
        "  --scf-margin <F>        SCF margin threshold (default: 0.45)\n"
        "  --scf-tie <F>           SCF near-tie threshold (default: 0.50)\n"
        "  --scf-hist-k <N>        SCF history K (default: 2)\n"
        "  --expert-skip <F>       Expert skip threshold (default: 0.12)\n"
        "  --cpu                   Force CpuRefBackend even if HIP is available\n"
        "  --synthetic-smoke       Boot with deterministic tiny synthetic weights\n"
        "  --help                  Show this help message\n",
        prog);
}

bool parse_args(int argc, char** argv, ServerArgs& args, bool& show_help) {
    show_help = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            show_help = true;
            return true;
        } else if (a == "--model-dir" && i + 1 < argc) {
            args.model_dir = argv[++i];
        } else if (a == "--tokenizer" && i + 1 < argc) {
            args.tokenizer_path = argv[++i];
        } else if (a == "--state-dir" && i + 1 < argc) {
            args.state_dir = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            args.port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (a == "--lanes" && i + 1 < argc) {
            args.lanes = std::atoi(argv[++i]);
        } else if (a == "--scf-margin" && i + 1 < argc) {
            args.scf_margin = std::strtof(argv[++i], nullptr);
        } else if (a == "--scf-tie" && i + 1 < argc) {
            args.scf_tie = std::strtof(argv[++i], nullptr);
        } else if (a == "--scf-hist-k" && i + 1 < argc) {
            args.scf_hist_k = std::atoi(argv[++i]);
        } else if (a == "--expert-skip" && i + 1 < argc) {
            args.expert_skip = std::strtof(argv[++i], nullptr);
        } else if (a == "--cpu") {
            args.force_cpu = true;
        } else if (a == "--synthetic-smoke") {
            args.synthetic_smoke = true;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

promethevs::model::MoEModelConfig make_synthetic_smoke_config() {
    auto cfg = promethevs::model::MoEModelConfig::deepseek_v41_flash_1017();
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
    cfg.hc_mult = 4;
    cfg.max_seq_len = 256;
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
    cfg.engram_layer_ids = {1};
    cfg.engram_num_embeddings = {128};
    cfg.engram_max_ngram_size = 3;
    cfg.engram_n_heads = 2;
    cfg.engram_head_dim = 32;
    cfg.dspark_n_routed_experts = 4;
    cfg.dspark_n_activated_experts = 2;
    cfg.dspark_block_size = 3;
    cfg.dspark_target_layer_ids = {2, 3};
    cfg.dspark_markov_rank = 16;
    return cfg;
}

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    ServerArgs args;
    bool show_help = false;
    if (!parse_args(argc, argv, args, show_help)) {
        print_usage(argv[0]);
        return 1;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    std::signal(SIGPIPE, SIG_IGN);

    // 1. Select compute backend
    std::unique_ptr<promethevs::gpu::ComputeBackend> backend;
#ifdef PROMETHEVS_HAS_HIP
    if (!args.force_cpu) {
        backend = std::make_unique<promethevs::gpu::HipBackend>(0);
    } else {
        backend = std::make_unique<promethevs::gpu::CpuRefBackend>(true);
    }
#else
    backend = std::make_unique<promethevs::gpu::CpuRefBackend>(true);
#endif
    std::fprintf(stderr, "[promethevs-server] backend=%s\n", backend->name());

    // 2. Initialize model
    promethevs::model::MoEModelConfig cfg = args.synthetic_smoke
                                                ? make_synthetic_smoke_config()
                                                : promethevs::model::MoEModelConfig::deepseek_v41_flash_1017();

    auto model = std::make_unique<promethevs::model::DeepSeekV41Model>(cfg, backend.get(), nullptr);
    model->set_expert_skip(args.expert_skip);

    if (args.synthetic_smoke) {
        model->init_synthetic_weights(42);
        std::fprintf(stderr, "[promethevs-server] loaded synthetic smoke weights (D=%d, L=%d)\n",
                     cfg.hidden_size, cfg.n_layers);
    } else if (!args.model_dir.empty()) {
        std::string err;
        if (!model->load_from_safetensors(args.model_dir, &err)) {
            std::fprintf(stderr, "[promethevs-server] failed to load model from '%s': %s\n",
                         args.model_dir.c_str(), err.c_str());
            return 1;
        }
    } else {
        std::fprintf(stderr, "[promethevs-server] error: specify --model-dir or --synthetic-smoke\n");
        return 1;
    }

    // 3. Initialize tokenizer
    promethevs::tokenizer::HfTokenizer tokenizer;
    bool has_tokenizer = false;
    if (!args.tokenizer_path.empty()) {
        has_tokenizer = tokenizer.load_file(args.tokenizer_path);
        if (!has_tokenizer) {
            std::fprintf(stderr, "[promethevs-server] warning: failed to load tokenizer '%s'\n",
                         args.tokenizer_path.c_str());
        }
    }

    // 4. Initialize scheduler & state store
    promethevs::runtime::SchedulerConfig sched_cfg;
    sched_cfg.num_lanes = args.lanes;
    sched_cfg.expert_skip = args.expert_skip;
    sched_cfg.max_seq_len = cfg.max_seq_len;
    sched_cfg.scf.margin_threshold = args.scf_margin;
    sched_cfg.scf.tie_accept_gap = args.scf_tie;
    sched_cfg.scf.hist_k = args.scf_hist_k;

    promethevs::runtime::LaneScheduler scheduler(
        model.get(), has_tokenizer ? &tokenizer : nullptr, sched_cfg);
    std::filesystem::create_directories(args.state_dir);
    std::unordered_map<std::string, std::string> identity_kv{
        {"prompt_exact", sched_cfg.prompt_exact ? "1" : "0"},
        {"expert_skip", std::to_string(args.expert_skip)},
        {"scf_margin", std::to_string(args.scf_margin)},
        {"scf_hist_k", std::to_string(args.scf_hist_k)},
    };
    const int32_t eos_id = has_tokenizer ? tokenizer.eos_id() : -1;
    std::mutex engine_mu;

    // 5. Wire EngineCallbacks
    promethevs::server::EngineCallbacks callbacks;
    callbacks.health_fn = [&]() -> std::string {
        return std::string("{\"status\":\"ok\",\"backend\":\"") + backend->name() +
               "\",\"synthetic\":" + (args.synthetic_smoke ? "true" : "false") + "}";
    };

    callbacks.complete_fn = [&](const promethevs::server::CompletionRequest& req,
                                const std::function<bool(const std::string& piece)>& on_piece,
                                promethevs::server::CompletionTimings& out_timings,
                                std::string& out_full_text) -> bool {
        std::lock_guard<std::mutex> lk(engine_mu);
        std::vector<int32_t> prompt_ids = req.prompt_ids;
        if (prompt_ids.empty()) {
            if (has_tokenizer) {
                prompt_ids = tokenizer.encode(req.prompt, true);
            } else {
                for (unsigned char c : req.prompt) {
                    prompt_ids.push_back(static_cast<int32_t>(c % cfg.vocab_size));
                }
                if (prompt_ids.empty()) prompt_ids.push_back(1);
            }
        }

        std::string decoded_accum;
        std::size_t emitted_bytes = 0;
        std::vector<int32_t> gen_ids;

        auto res = scheduler.generate(
            prompt_ids,
            req.n_predict,
            eos_id,
            [&](int32_t tok_id) {
                gen_ids.push_back(tok_id);
                std::string piece;
                if (has_tokenizer) {
                    std::string full = tokenizer.decode(gen_ids, true);
                    std::size_t safe = promethevs::tokenizer::HfTokenizer::utf8_complete_prefix(full);
                    if (safe > emitted_bytes) {
                        piece = full.substr(emitted_bytes, safe - emitted_bytes);
                        emitted_bytes = safe;
                    }
                    decoded_accum = full;
                } else {
                    piece = "tok_" + std::to_string(tok_id) + " ";
                    decoded_accum += piece;
                }
                if (req.stream && on_piece && !piece.empty()) {
                    on_piece(piece);
                }
            });

        out_full_text = decoded_accum;
        out_timings.prompt_n = static_cast<int>(prompt_ids.size());
        out_timings.predicted_n = static_cast<int>(gen_ids.size());
        out_timings.prefill_s = res.prefill_s;
        out_timings.decode_s = res.decode_s;
        out_timings.predicted_per_second = res.tok_per_s;
        out_timings.overturns = static_cast<long long>(res.timers.overturns);
        return true;
    };

    callbacks.state_save_fn = [&](const std::string& name) -> std::string {
        std::lock_guard<std::mutex> lk(engine_mu);
        std::string err;
        const std::string path = args.state_dir + "/" + name + ".hvst";
        bool ok = promethevs::runtime::save_state(path, scheduler, identity_kv, err);
        return std::string("{\"ok\":") + (ok ? "true" : "false") +
               ",\"name\":\"" + json_escape_str(name) +
               "\",\"error\":\"" + json_escape_str(err) + "\"}";
    };

    callbacks.state_load_fn = [&](const std::string& name) -> std::string {
        std::lock_guard<std::mutex> lk(engine_mu);
        std::string err;
        const std::string path = args.state_dir + "/" + name + ".hvst";
        bool ok = promethevs::runtime::load_state(path, scheduler, identity_kv, true, err);
        return std::string("{\"ok\":") + (ok ? "true" : "false") +
               ",\"name\":\"" + json_escape_str(name) +
               "\",\"error\":\"" + json_escape_str(err) + "\"}";
    };

    callbacks.state_list_fn = [&]() -> std::string {
        std::lock_guard<std::mutex> lk(engine_mu);
        std::vector<std::string> names;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(args.state_dir, ec)) {
            if (entry.path().extension() == ".hvst") {
                names.push_back(entry.path().stem().string());
            }
        }
        std::sort(names.begin(), names.end());
        std::ostringstream oss;
        oss << "{\"states\":[";
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << json_escape_str(names[i]) << "\"";
        }
        oss << "]}";
        return oss.str();
    };

    callbacks.audit_fn = [&](const std::string& prompt, int n_predict, float gate) -> std::string {
        std::lock_guard<std::mutex> lk(engine_mu);
        std::vector<int32_t> prompt_ids;
        if (has_tokenizer) {
            prompt_ids = tokenizer.encode(prompt, true);
        } else {
            for (unsigned char c : prompt) {
                prompt_ids.push_back(static_cast<int32_t>(c % cfg.vocab_size));
            }
            if (prompt_ids.empty()) prompt_ids.push_back(1);
        }
        auto res = scheduler.audit_generate(prompt_ids, n_predict, eos_id, gate);
        int checked = 0, agreed = 0, near_ties = 0, overturned = 0;
        for (const auto& r : res.audit_log) {
            if (r.outcome != promethevs::runtime::CorrOutcome::Skipped) ++checked;
            if (r.outcome == promethevs::runtime::CorrOutcome::Agreed) ++agreed;
            else if (r.outcome == promethevs::runtime::CorrOutcome::NearTieKept) ++near_ties;
            else if (r.outcome == promethevs::runtime::CorrOutcome::Overturned) ++overturned;
        }
        const int total = static_cast<int>(res.generated_ids.size());
        const double pct = total > 0 ? 100.0 * static_cast<double>(total - overturned) / static_cast<double>(total) : 100.0;
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"total_tokens\":%d,\"checked\":%d,\"agreed\":%d,\"near_ties\":%d,\"overturned\":%d,\"agreement_pct\":%.2f,\"decode_s\":%.6f}",
                      total, checked, agreed, near_ties, overturned, pct, res.decode_s);
        return std::string(buf);
    };

    // 6. Start HTTP server
    promethevs::server::HttpServer server(args.port, std::move(callbacks));
    if (!server.start()) {
        std::fprintf(stderr, "[promethevs-server] failed to bind 127.0.0.1:%u\n",
                     static_cast<unsigned>(args.port));
        return 1;
    }

    std::fprintf(stderr, "[promethevs-server] listening on http://127.0.0.1:%u\n",
                 static_cast<unsigned>(server.bound_port()));

    while (!g_shutdown_requested.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::fprintf(stderr, "[promethevs-server] shutting down...\n");
    server.stop();
    return 0;
}
