#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
#include "storage/expert_cache.hpp"
#include "storage/uring_io.hpp"
#include "tokenizer/hf_tokenizer.hpp"

namespace {

std::atomic<bool> g_shutdown_requested{false};

void signal_handler(int /*sig*/) {
    g_shutdown_requested.store(true);
}

struct ServerArgs {
    std::string model_dir;
    std::string config_path;
    std::string tokenizer_path;
    std::string b2_pack_path;
    std::string mtp_b2_pack_path;
    std::string plane_pack_path;
    std::string codebook_path;
    std::string engram_meta_path;
    std::string state_dir = "./states";
    double cache_gb = 16.0;
    int max_seq_len = 4096;
    uint16_t port = 8099;
    int lanes = 5;
    float scf_margin = 0.45f;
    float scf_tie = 0.50f;
    int scf_hist_k = 2;
    float expert_skip = 0.12f;
    bool prompt_exact = false;
    bool force_cpu = false;
    bool synthetic_smoke = false;
};

struct B2PackHeaderDisk {
    char     magic[8];            // "HV41B2PK"
    uint32_t version;             // 1
    uint32_t first_moe_layer;
    uint32_t num_moe_layers;
    uint32_t num_experts;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint64_t w1_section_bytes;
    uint64_t w2_section_bytes;
    uint64_t w3_section_bytes;
    uint64_t expert_record_bytes;
    uint64_t total_records;
    uint8_t  reserved[4096 - 72];
};

struct B2IndexHeaderDisk {
    char     magic[8];  // "HV41B2IX"
    uint32_t version;   // 1
    uint32_t count;
};

struct B2IndexEntryDisk {
    uint32_t layer;
    uint32_t expert;
    uint64_t offset;
    uint64_t w1_bytes;
    uint64_t w2_bytes;
    uint64_t w3_bytes;
};

bool pread_all(int fd, void* buf, std::size_t len, off_t offset) {
    auto* p = static_cast<uint8_t*>(buf);
    std::size_t got = 0;
    while (got < len) {
        const ssize_t r = ::pread(fd, p + got, len - got, offset + static_cast<off_t>(got));
        if (r <= 0) return false;
        got += static_cast<std::size_t>(r);
    }
    return true;
}

std::string first_dir_of(const std::string& dirs) {
    std::string d = dirs;
    const std::size_t semi = d.find(';');
    if (semi != std::string::npos) d = d.substr(0, semi);
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    return d;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  --model-dir <dirs>      Semicolon-separated safetensors directories\n"
        "  --config <path>         Path to config.json (auto-detected from --model-dir)\n"
        "  --tokenizer <path>      Path to HuggingFace tokenizer.json\n"
        "  --b2-pack <path>        Path to HV41B2PK expert pack (enables io_uring ExpertCache)\n"
        "  --mtp-b2-pack <path>    Path to MTP HV41B2PK pack (auto-detected beside --b2-pack)\n"
        "  --plane-pack <path>     Path to HV41PLPK correction plane pack\n"
        "  --codebook <path>       Path to HV41CB02 plane codebook (auto beside --plane-pack)\n"
        "  --engram-meta <path>    Path to HV41ENG2 engram_meta.bin\n"
        "  --cache-gb <F>          DRAM expert cache size in GiB (default: 16.0)\n"
        "  --max-seq-len <N>       Max sequence length for KV cache (default: 4096)\n"
        "  --state-dir <dir>       Directory for .hvst state snapshots (default: ./states)\n"
        "  --port <N>              Loopback HTTP listen port (default: 8099)\n"
        "  --lanes <N>             Number of speculative lanes (default: 5)\n"
        "  --scf-margin <F>        SCF margin threshold (default: 0.45)\n"
        "  --scf-tie <F>           SCF near-tie threshold (default: 0.50)\n"
        "  --scf-hist-k <N>        SCF history K (default: 2)\n"
        "  --expert-skip <F>       Expert skip threshold (default: 0.12)\n"
        "  --prompt-exact          Run prefill with exact FP4 experts (slower; default: b2)\n"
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
        } else if (a == "--config" && i + 1 < argc) {
            args.config_path = argv[++i];
        } else if (a == "--tokenizer" && i + 1 < argc) {
            args.tokenizer_path = argv[++i];
        } else if (a == "--b2-pack" && i + 1 < argc) {
            args.b2_pack_path = argv[++i];
        } else if (a == "--mtp-b2-pack" && i + 1 < argc) {
            args.mtp_b2_pack_path = argv[++i];
        } else if (a == "--plane-pack" && i + 1 < argc) {
            args.plane_pack_path = argv[++i];
        } else if (a == "--codebook" && i + 1 < argc) {
            args.codebook_path = argv[++i];
        } else if (a == "--engram-meta" && i + 1 < argc) {
            args.engram_meta_path = argv[++i];
        } else if (a == "--cache-gb" && i + 1 < argc) {
            args.cache_gb = std::strtod(argv[++i], nullptr);
        } else if (a == "--max-seq-len" && i + 1 < argc) {
            args.max_seq_len = std::atoi(argv[++i]);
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
        } else if (a == "--prompt-exact") {
            args.prompt_exact = true;
        } else if (a == "--no-prompt-exact") {
            args.prompt_exact = false;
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

    // 2. Load config (auto-detect config.json or inference/config.json from --model-dir)
    promethevs::model::MoEModelConfig cfg = args.synthetic_smoke
                                                ? make_synthetic_smoke_config()
                                                : promethevs::model::MoEModelConfig::deepseek_v41_flash_1214();
    if (!args.synthetic_smoke) {
        std::string cfg_path = args.config_path;
        if (cfg_path.empty() && !args.model_dir.empty()) {
            const std::string fd = first_dir_of(args.model_dir);
            if (std::filesystem::exists(fd + "/config.json")) {
                cfg_path = fd + "/config.json";
            } else if (std::filesystem::exists(fd + "/inference/config.json")) {
                cfg_path = fd + "/inference/config.json";
            }
        }
        if (!cfg_path.empty()) {
            std::ifstream cf(cfg_path);
            if (cf.is_open()) {
                std::stringstream ss;
                ss << cf.rdbuf();
                cfg = promethevs::model::MoEModelConfig::from_json(ss.str());
                std::fprintf(stderr, "[promethevs-server] loaded config from %s (L=%d, E=%d, D=%d, FF=%d)\n",
                             cfg_path.c_str(), cfg.n_layers, cfg.n_routed_experts,
                             cfg.hidden_size, cfg.moe_intermediate_size);
            }
        }
        if (args.max_seq_len > 0) {
            cfg.max_seq_len = args.max_seq_len;
        }
    }

    // 3. Optional io_uring ExpertCache from --b2-pack (supports semicolon-separated multi-pack sharding)
    std::vector<int> b2_fds;
    auto close_b2_fds = [&]() {
        for (int fd : b2_fds) {
            if (fd >= 0) ::close(fd);
        }
        b2_fds.clear();
    };
    std::unique_ptr<promethevs::storage::UringReader> uring_reader;
    std::unique_ptr<promethevs::storage::ExpertCache> expert_cache;
    std::size_t b2_w1_sec = 0, b2_w2_sec = 0, b2_w3_sec = 0;

    if (!args.b2_pack_path.empty()) {
        std::vector<std::string> b2_paths;
        {
            std::size_t pos = 0;
            while (pos < args.b2_pack_path.size()) {
                const std::size_t semi = args.b2_pack_path.find(';', pos);
                std::string part = (semi == std::string::npos)
                                       ? args.b2_pack_path.substr(pos)
                                       : args.b2_pack_path.substr(pos, semi - pos);
                if (!part.empty()) b2_paths.push_back(std::move(part));
                if (semi == std::string::npos) break;
                pos = semi + 1;
            }
        }
        const std::size_t cap_bytes = static_cast<std::size_t>(
            std::max(0.25, args.cache_gb) * 1024.0 * 1024.0 * 1024.0);
        uring_reader = std::make_unique<promethevs::storage::UringReader>(32);
        expert_cache = std::make_unique<promethevs::storage::ExpertCache>(
            cap_bytes, uring_reader.get());

        std::size_t total_reg = 0;
        for (std::size_t pi = 0; pi < b2_paths.size(); ++pi) {
            const std::string& bp = b2_paths[pi];
            int fd = ::open(bp.c_str(), O_RDONLY | O_DIRECT);
            if (fd < 0) fd = ::open(bp.c_str(), O_RDONLY);
            if (fd < 0) {
                std::fprintf(stderr, "[promethevs-server] error: failed to open --b2-pack %s\n", bp.c_str());
                close_b2_fds();
                return 1;
            }
            b2_fds.push_back(fd);

            B2PackHeaderDisk hdr{};
            if (!pread_all(fd, &hdr, sizeof(hdr), 0) || std::memcmp(hdr.magic, "HV41B2PK", 8) != 0) {
                std::fprintf(stderr, "[promethevs-server] error: invalid HV41B2PK header in %s\n", bp.c_str());
                close_b2_fds();
                return 1;
            }
            if (b2_w1_sec == 0) {
                b2_w1_sec = static_cast<std::size_t>(hdr.w1_section_bytes);
                b2_w2_sec = static_cast<std::size_t>(hdr.w2_section_bytes);
                b2_w3_sec = static_cast<std::size_t>(hdr.w3_section_bytes);
            }

            const std::string idx_path = bp + ".idx";
            int ix_fd = ::open(idx_path.c_str(), O_RDONLY);
            if (ix_fd < 0) {
                std::fprintf(stderr, "[promethevs-server] error: failed to open %s\n", idx_path.c_str());
                close_b2_fds();
                return 1;
            }
            B2IndexHeaderDisk ix_hdr{};
            if (!pread_all(ix_fd, &ix_hdr, sizeof(ix_hdr), 0) ||
                std::memcmp(ix_hdr.magic, "HV41B2IX", 8) != 0) {
                std::fprintf(stderr, "[promethevs-server] error: invalid HV41B2IX header in %s\n", idx_path.c_str());
                ::close(ix_fd);
                close_b2_fds();
                return 1;
            }
            std::vector<B2IndexEntryDisk> entries(ix_hdr.count);
            if (ix_hdr.count > 0 &&
                !pread_all(ix_fd, entries.data(),
                           entries.size() * sizeof(B2IndexEntryDisk), sizeof(ix_hdr))) {
                std::fprintf(stderr, "[promethevs-server] error: failed to read %s\n", idx_path.c_str());
                ::close(ix_fd);
                close_b2_fds();
                return 1;
            }
            ::close(ix_fd);

            for (const auto& e : entries) {
                expert_cache->register_location(
                    static_cast<uint16_t>(e.layer),
                    static_cast<uint16_t>(e.expert),
                    fd, e.offset,
                    static_cast<std::size_t>(hdr.expert_record_bytes),
                    true);
            }
            total_reg += entries.size();
            std::fprintf(stderr, "[promethevs-server] registered %zu b2 experts from %s\n",
                         entries.size(), bp.c_str());
        }
        std::fprintf(stderr, "[promethevs-server] ExpertCache ready: %zu b2 shard registrations across %zu file(s), %.2f GiB cap\n",
                     total_reg, b2_paths.size(), args.cache_gb);
    }

    // Optional MTP b2 pack (auto-detected beside --b2-pack as mtp_experts.b2pk)
    int mtp_b2_fd = -1;
    bool has_mtp_b2 = false;
    if (expert_cache) {
        std::string mtp_path = args.mtp_b2_pack_path;
        if (mtp_path.empty() && !args.b2_pack_path.empty()) {
            const auto cand = std::filesystem::path(first_dir_of(args.b2_pack_path)).parent_path() / "mtp_experts.b2pk";
            if (std::filesystem::exists(cand)) mtp_path = cand.string();
        }
        if (!mtp_path.empty()) {
            mtp_b2_fd = ::open(mtp_path.c_str(), O_RDONLY | O_DIRECT);
            if (mtp_b2_fd < 0) mtp_b2_fd = ::open(mtp_path.c_str(), O_RDONLY);
            B2PackHeaderDisk mhdr{};
            if (mtp_b2_fd >= 0 && pread_all(mtp_b2_fd, &mhdr, sizeof(mhdr), 0) &&
                std::memcmp(mhdr.magic, "HV41B2PK", 8) == 0) {
                const std::string midx_path = mtp_path + ".idx";
                int mix_fd = ::open(midx_path.c_str(), O_RDONLY);
                B2IndexHeaderDisk mix_hdr{};
                if (mix_fd >= 0 && pread_all(mix_fd, &mix_hdr, sizeof(mix_hdr), 0) &&
                    std::memcmp(mix_hdr.magic, "HV41B2IX", 8) == 0) {
                    std::vector<B2IndexEntryDisk> mentries(mix_hdr.count);
                    if (mix_hdr.count > 0 &&
                        pread_all(mix_fd, mentries.data(),
                                  mentries.size() * sizeof(B2IndexEntryDisk), sizeof(mix_hdr))) {
                        for (const auto& e : mentries) {
                            expert_cache->register_location(
                                static_cast<uint16_t>(1000u + e.layer),
                                static_cast<uint16_t>(e.expert),
                                mtp_b2_fd, e.offset,
                                static_cast<std::size_t>(mhdr.expert_record_bytes),
                                true);
                        }
                        has_mtp_b2 = true;
                        std::fprintf(stderr, "[promethevs-server] attached MTP b2 store: %zu experts from %s\n",
                                     mentries.size(), mtp_path.c_str());
                    }
                }
                if (mix_fd >= 0) ::close(mix_fd);
            }
            if (!has_mtp_b2 && mtp_b2_fd >= 0) {
                ::close(mtp_b2_fd);
                mtp_b2_fd = -1;
            }
        }
    }

    // 4. Initialize model
    auto model = std::make_unique<promethevs::model::DeepSeekV41Model>(
        cfg, backend.get(), expert_cache.get());
    model->set_expert_skip(args.expert_skip);
    model->set_has_mtp_b2(has_mtp_b2);
    if (b2_w1_sec > 0) {
        model->set_b2_section_sizes(b2_w1_sec, b2_w2_sec, b2_w3_sec);
    }

    // Attach optional plv1 correction plane store
    if (!args.plane_pack_path.empty()) {
        std::string cb_path = args.codebook_path;
        if (cb_path.empty()) {
            const auto dir = std::filesystem::path(first_dir_of(args.plane_pack_path)).parent_path();
            const auto cand = dir / "plane_codebook.bin";
            if (std::filesystem::exists(cand)) cb_path = cand.string();
        }
        std::string err;
        if (!model->attach_plane_store(args.plane_pack_path, "", cb_path, &err)) {
            std::fprintf(stderr, "[promethevs-server] error attaching plane store: %s\n", err.c_str());
            close_b2_fds();
            return 1;
        }
        std::fprintf(stderr, "[promethevs-server] attached plane store %s (codebook=%s)\n",
                     args.plane_pack_path.c_str(), cb_path.empty() ? "default" : cb_path.c_str());
    }

    // Load optional engram_meta.bin (auto-detect beside --b2-pack or --model-dir)
    if (!args.synthetic_smoke) {
        std::string em_path = args.engram_meta_path;
        if (em_path.empty() && !args.b2_pack_path.empty()) {
            const auto cand = std::filesystem::path(first_dir_of(args.b2_pack_path)).parent_path() / "engram_meta.bin";
            if (std::filesystem::exists(cand)) em_path = cand.string();
        }
        if (em_path.empty() && !args.model_dir.empty()) {
            const std::string cand = first_dir_of(args.model_dir) + "/engram_meta.bin";
            if (std::filesystem::exists(cand)) em_path = cand;
        }
        if (!em_path.empty()) {
            std::string err;
            if (!model->load_engram_meta(em_path, &err)) {
                std::fprintf(stderr, "[promethevs-server] warning: %s\n", err.c_str());
            } else {
                std::fprintf(stderr, "[promethevs-server] loaded engram_meta %s\n", em_path.c_str());
            }
        }
    }

    if (args.synthetic_smoke) {
        model->init_synthetic_weights(42);
        std::fprintf(stderr, "[promethevs-server] loaded synthetic smoke weights (D=%d, L=%d)\n",
                     cfg.hidden_size, cfg.n_layers);
    } else if (!args.model_dir.empty()) {
        std::string err;
        if (!model->load_from_safetensors(args.model_dir, &err)) {
            std::fprintf(stderr, "[promethevs-server] failed to load model from '%s': %s\n",
                         args.model_dir.c_str(), err.c_str());
            close_b2_fds();
            return 1;
        }
    } else {
        std::fprintf(stderr, "[promethevs-server] error: specify --model-dir or --synthetic-smoke\n");
        close_b2_fds();
        return 1;
    }

    // 5. Initialize tokenizer (auto-detect from --model-dir)
    promethevs::tokenizer::HfTokenizer tokenizer;
    bool has_tokenizer = false;
    std::string tok_path = args.tokenizer_path;
    if (tok_path.empty() && !args.model_dir.empty()) {
        const std::string cand = first_dir_of(args.model_dir) + "/tokenizer.json";
        if (std::filesystem::exists(cand)) tok_path = cand;
    }
    if (!tok_path.empty()) {
        has_tokenizer = tokenizer.load_file(tok_path);
        if (!has_tokenizer) {
            std::fprintf(stderr, "[promethevs-server] warning: failed to load tokenizer '%s'\n",
                         tok_path.c_str());
        } else {
            std::fprintf(stderr, "[promethevs-server] loaded tokenizer %s\n", tok_path.c_str());
        }
    }

    // 6. Initialize scheduler & state store
    promethevs::runtime::SchedulerConfig sched_cfg;
    sched_cfg.num_lanes = args.lanes;
    sched_cfg.prompt_exact = args.prompt_exact;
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

    // 7. Wire EngineCallbacks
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

        const auto orig_scf = scheduler.corrector().config();
        if (req.scf_margin >= 0.0f) {
            auto tmp_scf = orig_scf;
            tmp_scf.margin_threshold = req.scf_margin;
            scheduler.corrector().set_config(tmp_scf);
        }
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
        if (req.scf_margin >= 0.0f) {
            scheduler.corrector().set_config(orig_scf);
        }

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

    // 8. Start HTTP server
    promethevs::server::HttpServer server(args.port, std::move(callbacks));
    if (!server.start()) {
        std::fprintf(stderr, "[promethevs-server] failed to bind 127.0.0.1:%u\n",
                     static_cast<unsigned>(args.port));
        close_b2_fds();
        return 1;
    }

    std::fprintf(stderr, "[promethevs-server] listening on http://127.0.0.1:%u\n",
                 static_cast<unsigned>(server.bound_port()));

    while (!g_shutdown_requested.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::fprintf(stderr, "[promethevs-server] shutting down...\n");
    server.stop();
    close_b2_fds();
    if (mtp_b2_fd >= 0) ::close(mtp_b2_fd);
    return 0;
}
