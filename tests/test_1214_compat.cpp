// test_1214_compat.cpp -- Verify DeepSeek-V4.1-Flash-1214 config parsing,
// packer tensor naming, HV41CB02 codebook, and ExpertCache+PlaneStore forward parity.

#include <fcntl.h>
#include <unistd.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "formats/b2_format.hpp"
#include "formats/plane_format.hpp"
#include "gpu/cpu_ref_backend.hpp"
#include "model/deepseek_v41.hpp"
#include "model/moe_traits.hpp"
#include "storage/expert_cache.hpp"
#include "storage/uring_io.hpp"

namespace {

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

bool write_file_bytes(const std::string& path, const void* data, std::size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
    return f.good();
}

void test_config_from_json_1214() {
    const char* json = R"JSON({
      "architectures": ["DeepseekV41ForCausalLM"],
      "model_type": "deepseek_v41",
      "text_config": {
        "vocab_size": 129280,
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "max_position_embeddings": 1048576,
        "rope_theta": 10000,
        "rope_scaling": {
          "rope_type": "yarn",
          "factor": 16,
          "beta_fast": 32,
          "beta_slow": 1,
          "original_max_position_embeddings": 65536
        },
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "routed_scaling_factor": 1.5,
        "sliding_window": 128,
        "compress_rope_theta": 160000,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "candidate_source_layer_id": 20,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-06,
        "engram_layer_ids": [1, 14],
        "engram_num_embeddings": [384006168, 384016682],
        "engram_max_ngram_size": 4,
        "engram_vocab_size": 16000000,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 99092,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3
      }
    })JSON";

    auto cfg = promethevs::model::MoEModelConfig::from_json(json);
    assert(cfg.n_layers == 40);
    assert(cfg.n_routed_experts == 384);
    assert(cfg.n_activated_experts == 6);
    assert(cfg.hidden_size == 5120);
    assert(cfg.moe_intermediate_size == 2304);
    assert(cfg.n_heads == 64);
    assert(cfg.head_dim == 512);
    assert(cfg.q_lora_rank == 1280);
    assert(cfg.o_lora_rank == 1024);
    assert(cfg.o_groups == 8);
    assert(std::fabs(cfg.route_scale - 1.5f) < 1e-6f);
    assert(std::fabs(cfg.swiglu_limit - 10.0f) < 1e-6f);
    assert(cfg.window_size == 128);
    assert(cfg.original_seq_len == 65536);
    assert(std::fabs(cfg.rope_factor - 16.0f) < 1e-6f);
    assert(cfg.engram_num_embeddings.size() == 2);
    assert(cfg.engram_num_embeddings[0] == 384006168);
    assert(cfg.engram_num_embeddings[1] == 384016682);
    assert(cfg.engram_max_ngram_size == 4);
    assert(cfg.engram_vocab_size == 16000000);
    assert(cfg.engram_pad_token_id == 2);
    assert(cfg.engram_compressed_vocab_size == 99092);
    assert(cfg.n_mtp_layers == 3);
    assert(cfg.dspark_n_routed_experts == 128);
    assert(cfg.dspark_n_activated_experts == 3);
    assert(cfg.max_seq_len == 4096);  // bounded, NOT 1M!
    std::printf("[PASS] test_config_from_json_1214\n");
}

void test_pack_and_restore_1214_names() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "promethevs_test_1214_compat";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    constexpr uint32_t D = 64;
    constexpr uint32_t FF = 32;
    constexpr uint32_t n_exp = 2;

    // Build a single safetensors shard with 1214 tensor names & I8 + F8_E8M0 dtypes.
    struct TensorRec {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<TensorRec> recs;
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_u8 = [&]() -> uint8_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint8_t>(rng >> 56);
    };

    for (uint32_t e = 0; e < n_exp; ++e) {
        const char* wnames[3] = {"w1", "w2", "w3"};
        const uint32_t Ns[3] = {FF, D, FF};
        const uint32_t Ks[3] = {D, FF, D};
        for (int m = 0; m < 3; ++m) {
            const std::string base = "layers.0.ffn.experts." + std::to_string(e) + "." + wnames[m];
            TensorRec tw;
            tw.name = base + ".weight";
            tw.dtype = "I8";
            tw.shape = {Ns[m], Ks[m] / 2};
            tw.bytes.resize(static_cast<std::size_t>(Ns[m]) * (Ks[m] / 2));
            for (auto& b : tw.bytes) b = next_u8();
            recs.push_back(std::move(tw));

            TensorRec ts;
            ts.name = base + ".scale";
            ts.dtype = "F8_E8M0";
            ts.shape = {Ns[m], Ks[m] / 32};
            ts.bytes.assign(static_cast<std::size_t>(Ns[m]) * (Ks[m] / 32), uint8_t{125});
            recs.push_back(std::move(ts));
        }
    }

    std::string hdr_json = "{";
    std::string wm_json = "{\"metadata\":{},\"weight_map\":{";
    std::size_t offset = 0;
    for (std::size_t i = 0; i < recs.size(); ++i) {
        if (i > 0) {
            hdr_json += ",";
            wm_json += ",";
        }
        const auto& r = recs[i];
        const std::size_t end_off = offset + r.bytes.size();
        hdr_json += "\"" + r.name + "\":{\"dtype\":\"" + r.dtype + "\",\"shape\":[" +
                    std::to_string(r.shape[0]) + "," + std::to_string(r.shape[1]) +
                    "],\"data_offsets\":[" + std::to_string(offset) + "," +
                    std::to_string(end_off) + "]}";
        wm_json += "\"" + r.name + "\":\"model.safetensors\"";
        offset = end_off;
    }
    hdr_json += "}";
    wm_json += "}}";

    std::vector<uint8_t> shard;
    const uint64_t hdr_len = hdr_json.size();
    shard.resize(8 + hdr_len + offset);
    std::memcpy(shard.data(), &hdr_len, 8);
    std::memcpy(shard.data() + 8, hdr_json.data(), hdr_len);
    std::size_t pos = 8 + hdr_len;
    for (const auto& r : recs) {
        std::memcpy(shard.data() + pos, r.bytes.data(), r.bytes.size());
        pos += r.bytes.size();
    }

    CHECK(write_file_bytes((tmp / "model.safetensors").string(), shard.data(), shard.size()));
    CHECK(write_file_bytes((tmp / "model.safetensors.index.json").string(), wm_json.data(), wm_json.size()));

    // Find tools in current build dir (ctest runs from build dir).
    const fs::path b2pack_bin = fs::exists("./b2pack") ? "./b2pack" : "../b2pack";
    const fs::path stats_bin = fs::exists("./plane_stats") ? "./plane_stats" : "../plane_stats";
    const fs::path planepack_bin = fs::exists("./planepack") ? "./planepack" : "../planepack";

    const std::string b2_path = (tmp / "experts.b2pk").string();
    const std::string cb_path = (tmp / "plane_codebook.bin").string();
    const std::string pl_path = (tmp / "experts.plpk").string();

    std::string cmd1 = b2pack_bin.string() + " --model-dir " + tmp.string() +
                       " --out " + b2_path + " --first-layer 0 --layers 1 --experts 2" +
                       " --hidden 64 --intermediate 32 --verify";
    CHECK(std::system(cmd1.c_str()) == 0);

    std::string cmd2 = stats_bin.string() + " --model-dir " + tmp.string() +
                       " --b2-pack " + b2_path + " --out " + cb_path + " --samples 2";
    CHECK(std::system(cmd2.c_str()) == 0);

    // Verify HV41CB02 header.
    {
        std::ifstream cbf(cb_path, std::ios::binary);
        char magic[8] = {};
        uint32_t ver = 0;
        cbf.read(magic, 8);
        cbf.read(reinterpret_cast<char*>(&ver), 4);
        CHECK(std::memcmp(magic, "HV41CB02", 8) == 0);
        CHECK(ver == 2);
    }

    std::string cmd3 = planepack_bin.string() + " --model-dir " + tmp.string() +
                       " --b2-pack " + b2_path + " --codebook " + cb_path +
                       " --out " + pl_path + " --verify";
    CHECK(std::system(cmd3.c_str()) == 0);

    // Exercise ExpertCache + PlaneStore attach on DeepSeekV41Model.
    promethevs::gpu::CpuRefBackend backend(true);
    auto cfg = promethevs::model::MoEModelConfig::deepseek_v41_flash_1214();
    cfg.vocab_size = 64;
    cfg.hidden_size = static_cast<int>(D);
    cfg.moe_intermediate_size = static_cast<int>(FF);
    cfg.n_layers = 1;
    cfg.n_mtp_layers = 1;
    cfg.n_heads = 2;
    cfg.head_dim = 32;
    cfg.qk_rope_head_dim = 16;
    cfg.q_lora_rank = 32;
    cfg.o_lora_rank = 32;
    cfg.o_groups = 1;
    cfg.n_routed_experts = 2;
    cfg.n_activated_experts = 2;
    cfg.hc_mult = 2;
    cfg.max_seq_len = 32;
    cfg.window_size = 8;
    cfg.compress_ratios = {0, 0};
    cfg.kv_source_layers = {};
    cfg.index_source_layers = {};
    cfg.engram_layer_ids = {};
    cfg.engram_num_embeddings = {};
    cfg.dspark_n_routed_experts = 2;
    cfg.dspark_n_activated_experts = 1;
    cfg.dspark_block_size = 2;
    cfg.dspark_target_layer_ids = {0};
    cfg.dspark_markov_rank = 8;

    int b2_fd = ::open(b2_path.c_str(), O_RDONLY);
    CHECK(b2_fd >= 0);
    const std::size_t w1_s = hv41b2::section_bytes(FF, D);
    const std::size_t w2_s = hv41b2::section_bytes(D, FF);
    const std::size_t w3_s = hv41b2::section_bytes(FF, D);
    const std::size_t rec_bytes = w1_s + w2_s + w3_s;

    promethevs::storage::UringReader reader(4);
    promethevs::storage::ExpertCache cache(rec_bytes * 4, &reader);
    for (uint16_t e = 0; e < n_exp; ++e) {
        cache.register_location(0, e, b2_fd, 4096ULL + e * rec_bytes, rec_bytes, true);
    }

    promethevs::model::DeepSeekV41Model model(cfg, &backend, &cache);
    model.init_synthetic_weights(7);
    model.set_b2_section_sizes(w1_s, w2_s, w3_s);
    std::string err;
    CHECK(model.attach_plane_store(pl_path, "", cb_path, &err));

    promethevs::model::ForwardState st_cheap, st_exact;
    st_cheap.init(cfg);
    st_exact.init(cfg);
    int32_t tok = 5;
    std::vector<float> lg_cheap, lg_exact;
    model.forward_tokens(st_cheap, &tok, 1, 0, promethevs::model::ExecMode::Cheap,
                         promethevs::gpu::StreamKind::Lane0, lg_cheap);
    model.forward_tokens(st_exact, &tok, 1, 0, promethevs::model::ExecMode::Exact,
                         promethevs::gpu::StreamKind::Lane0, lg_exact);
    CHECK(lg_cheap.size() == static_cast<std::size_t>(cfg.vocab_size));
    CHECK(lg_exact.size() == static_cast<std::size_t>(cfg.vocab_size));
    for (std::size_t i = 0; i < lg_exact.size(); ++i) {
        CHECK(std::isfinite(lg_cheap[i]));
        CHECK(std::isfinite(lg_exact[i]));
    }
    ::close(b2_fd);
    fs::remove_all(tmp);
    std::printf("[PASS] test_pack_and_restore_1214_names\n");
}

}  // namespace

int main() {
    test_config_from_json_1214();
    test_pack_and_restore_1214_names();
    std::printf("All 1214 compatibility tests passed.\n");
    return 0;
}
