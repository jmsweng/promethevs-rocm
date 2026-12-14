#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "formats/b2_format.hpp"
#include "gpu/cpu_ref_backend.hpp"
#ifdef PROMETHEVS_HAS_HIP
#include "gpu/hip_backend.hpp"
#endif
#include "model/deepseek_v41.hpp"
#include "model/moe_traits.hpp"

namespace {

using namespace promethevs::model;
using namespace promethevs::gpu;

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

int argmax_row(const float* p, int n) {
    int best = 0;
    float best_v = p[0];
    for (int i = 1; i < n; ++i) {
        if (p[i] > best_v) {
            best_v = p[i];
            best = i;
        }
    }
    return best;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

bool run_synthetic_tests() {
    std::cout << "[test_model_tiny_parity] Running synthetic in-memory tests...\n";
    auto cfg = make_tiny_config();
    CpuRefBackend cpu_ref(false);
    DeepSeekV41Model model(cfg, &cpu_ref);
    model.init_synthetic_weights(42);

    ForwardState st;
    st.init(cfg);
    std::vector<int32_t> prompt = {1, 5, 12, 42, 7, 99};
    std::vector<float> logits_exact, mh;
    model.forward_tokens(st, prompt.data(), static_cast<int>(prompt.size()), 0,
                         ExecMode::Exact, StreamKind::Lane0, logits_exact, &mh);
    if (logits_exact.size() != prompt.size() * static_cast<std::size_t>(cfg.vocab_size)) {
        std::cerr << "FAIL: unexpected logits size\n";
        return false;
    }

    // Test ForwardState::copy_from and rewind
    ForwardState st_copy;
    st_copy.copy_from(st);
    int32_t next_tok = argmax_row(logits_exact.data() + (prompt.size() - 1) * cfg.vocab_size, cfg.vocab_size);
    std::vector<float> dec_a, dec_b;
    model.forward_tokens(st, &next_tok, 1, 6, ExecMode::Exact, StreamKind::Lane0, dec_a);
    st.rewind(6);
    model.forward_tokens(st, &next_tok, 1, 6, ExecMode::Exact, StreamKind::Lane0, dec_b);
    float rew_diff = max_abs_diff(dec_a, dec_b);
    if (rew_diff > 1e-6f) {
        std::cerr << "FAIL: rewind parity diff=" << rew_diff << "\n";
        return false;
    }

    // Test Cheap mode with b2 expert attached + expert_skip
    const uint32_t D_u = static_cast<uint32_t>(cfg.hidden_size);
    const uint32_t FF_u = static_cast<uint32_t>(cfg.moe_intermediate_size);
    std::vector<uint8_t> c_ff_d(static_cast<std::size_t>(FF_u) * (D_u / 2), 0x11u);
    std::vector<uint8_t> s_ff_d(static_cast<std::size_t>(FF_u) * (D_u / 32), 122u);
    std::vector<uint8_t> c_d_ff(static_cast<std::size_t>(D_u) * (FF_u / 2), 0x11u);
    std::vector<uint8_t> s_d_ff(static_cast<std::size_t>(D_u) * (FF_u / 32), 122u);
    std::vector<uint8_t> b2_w1(hv41b2::section_bytes(FF_u, D_u));
    std::vector<uint8_t> b2_w2(hv41b2::section_bytes(D_u, FF_u));
    std::vector<uint8_t> b2_w3(hv41b2::section_bytes(FF_u, D_u));
    hv41b2::encode_matrix(c_ff_d.data(), s_ff_d.data(), FF_u, D_u, 0, 0, 1, b2_w1.data());
    hv41b2::encode_matrix(c_d_ff.data(), s_d_ff.data(), D_u, FF_u, 0, 0, 2, b2_w2.data());
    hv41b2::encode_matrix(c_ff_d.data(), s_ff_d.data(), FF_u, D_u, 0, 0, 3, b2_w3.data());
    for (int e = 0; e < cfg.n_routed_experts; ++e) {
        model.attach_b2_expert(0, e, b2_w1, b2_w2, b2_w3);
    }
    model.set_expert_skip(0.05f);
    std::vector<float> logits_cheap;
    model.forward_tokens(st_copy, &next_tok, 1, 6, ExecMode::Cheap, StreamKind::Lane0, logits_cheap);

    // Test DSpark draft
    std::vector<int32_t> d_toks;
    std::vector<float> d_conf;
    model.forward_draft(st, prompt[0], mh.data(), 0, ExecMode::Exact, StreamKind::Draft, d_toks, d_conf);
    model.forward_draft(st, next_tok, mh.data(), 1, ExecMode::Exact, StreamKind::Draft, d_toks, d_conf);
    if (static_cast<int>(d_toks.size()) != cfg.dspark_block_size ||
        static_cast<int>(d_conf.size()) != cfg.dspark_block_size) {
        std::cerr << "FAIL: unexpected draft output size\n";
        return false;
    }

#ifdef PROMETHEVS_HAS_HIP
    HipBackend hip(0);
    DeepSeekV41Model model_hip(cfg, &hip);
    model_hip.init_synthetic_weights(42);
    ForwardState st_hip;
    st_hip.init(cfg);
    std::vector<float> logits_hip;
    model_hip.forward_tokens(st_hip, prompt.data(), static_cast<int>(prompt.size()), 0,
                             ExecMode::Exact, StreamKind::Lane0, logits_hip);
    float hip_diff = max_abs_diff(logits_exact, logits_hip);
    std::cout << "  Synthetic HipBackend vs CpuRefBackend max_abs_diff=" << hip_diff << "\n";
    if (logits_hip.size() != logits_exact.size()) {
        std::cerr << "FAIL: HipBackend logits size mismatch\n";
        return false;
    }
    for (float v : logits_hip) {
        if (!std::isfinite(v)) {
            std::cerr << "FAIL: HipBackend produced non-finite logit\n";
            return false;
        }
    }
#endif
    std::cout << "  Synthetic tests PASSED.\n";
    return true;
}

bool run_golden_parity(const std::string& dir) {
    std::cout << "[test_model_tiny_parity] Loading TINY_V41_DIR=" << dir << "\n";
    std::ifstream cf(dir + "/config.json");
    if (!cf.is_open()) {
        std::cerr << "FAIL: cannot open config.json in " << dir << "\n";
        return false;
    }
    std::stringstream ss;
    ss << cf.rdbuf();
    MoEModelConfig cfg = MoEModelConfig::from_json(ss.str());

    std::ifstream gf(dir + "/golden.bin", std::ios::binary);
    if (!gf.is_open()) {
        std::cerr << "FAIL: cannot open golden.bin in " << dir << "\n";
        return false;
    }
    uint32_t magic = 0, prefill_len = 0;
    gf.read(reinterpret_cast<char*>(&magic), 4);
    gf.read(reinterpret_cast<char*>(&prefill_len), 4);
    if (magic != 0x474F4C44u) {
        std::cerr << "FAIL: invalid golden.bin magic\n";
        return false;
    }
    std::vector<int32_t> prefill_tokens(prefill_len);
    gf.read(reinterpret_cast<char*>(prefill_tokens.data()), static_cast<std::streamsize>(prefill_len * 4));
    std::vector<float> g_prefill_logits(static_cast<std::size_t>(prefill_len) * cfg.vocab_size);
    gf.read(reinterpret_cast<char*>(g_prefill_logits.data()),
            static_cast<std::streamsize>(g_prefill_logits.size() * 4));

    int32_t g_tok1 = 0, g_tok2 = 0, g_anchor = 0, g_blk = 0;
    std::vector<float> g_dec1(cfg.vocab_size), g_dec2(cfg.vocab_size);
    gf.read(reinterpret_cast<char*>(&g_tok1), 4);
    gf.read(reinterpret_cast<char*>(g_dec1.data()), static_cast<std::streamsize>(g_dec1.size() * 4));
    gf.read(reinterpret_cast<char*>(&g_tok2), 4);
    gf.read(reinterpret_cast<char*>(g_dec2.data()), static_cast<std::streamsize>(g_dec2.size() * 4));
    gf.read(reinterpret_cast<char*>(&g_anchor), 4);
    gf.read(reinterpret_cast<char*>(&g_blk), 4);
    std::vector<int32_t> g_draft_toks(g_blk);
    std::vector<float> g_draft_conf(g_blk);
    gf.read(reinterpret_cast<char*>(g_draft_toks.data()), static_cast<std::streamsize>(g_blk * 4));
    gf.read(reinterpret_cast<char*>(g_draft_conf.data()), static_cast<std::streamsize>(g_blk * 4));

    auto verify_backend = [&](ComputeBackend* backend) -> bool {
        DeepSeekV41Model model(cfg, backend);
        std::string err;
        if (!model.load_from_safetensors(dir, &err)) {
            std::cerr << "FAIL load_from_safetensors: " << err << "\n";
            return false;
        }
        ForwardState st;
        st.init(cfg);
        std::vector<float> p_logits, mh_prefill, d1_logits, d2_logits, mh_dec2;
        model.forward_tokens(st, prefill_tokens.data(), static_cast<int>(prefill_len), 0,
                             ExecMode::Exact, StreamKind::Lane0, p_logits, &mh_prefill);
        int c_tok1 = argmax_row(p_logits.data() + (prefill_len - 1) * cfg.vocab_size, cfg.vocab_size);
        model.forward_tokens(st, &c_tok1, 1, static_cast<int>(prefill_len),
                             ExecMode::Exact, StreamKind::Lane0, d1_logits);
        int c_tok2 = argmax_row(d1_logits.data(), cfg.vocab_size);
        model.forward_tokens(st, &c_tok2, 1, static_cast<int>(prefill_len) + 1,
                             ExecMode::Exact, StreamKind::Lane0, d2_logits, &mh_dec2);

        std::vector<int32_t> d_toks;
        std::vector<float> d_conf;
        model.forward_draft(st, prefill_tokens[0], mh_prefill.data(), 0,
                            ExecMode::Exact, StreamKind::Draft, d_toks, d_conf);
        model.forward_draft(st, c_tok2, mh_dec2.data(), 1,
                            ExecMode::Exact, StreamKind::Draft, d_toks, d_conf);

        const float dp = max_abs_diff(p_logits, g_prefill_logits);
        const float d1 = max_abs_diff(d1_logits, g_dec1);
        const float d2 = max_abs_diff(d2_logits, g_dec2);
        const float dc = max_abs_diff(d_conf, g_draft_conf);
        std::cout << "  [" << backend->name() << "] prefill_diff=" << dp
                  << " dec1_diff=" << d1 << " dec2_diff=" << d2
                  << " draft_conf_diff=" << dc
                  << " tok1=(" << c_tok1 << " vs " << g_tok1 << ")"
                  << " tok2=(" << c_tok2 << " vs " << g_tok2 << ")\n";

        if (dp >= 2e-2f || d1 >= 2e-2f || d2 >= 2e-2f || dc >= 2e-2f) return false;
        if (c_tok1 != g_tok1 || c_tok2 != g_tok2) return false;
        if (d_toks != g_draft_toks) return false;
        for (uint32_t t = 0; t < prefill_len; ++t) {
            int ca = argmax_row(p_logits.data() + t * cfg.vocab_size, cfg.vocab_size);
            int ga = argmax_row(g_prefill_logits.data() + t * cfg.vocab_size, cfg.vocab_size);
            if (ca != ga) return false;
        }
        return true;
    };

    CpuRefBackend cpu_ref(false);
    if (!verify_backend(&cpu_ref)) return false;

#ifdef PROMETHEVS_HAS_HIP
    HipBackend hip(0);
    if (!verify_backend(&hip)) return false;
#endif
    std::cout << "  Golden parity PASSED.\n";
    return true;
}

}  // namespace

int main() {
    if (!run_synthetic_tests()) return 1;
    if (const char* dir = std::getenv("TINY_V41_DIR")) {
        if (*dir != '\0' && !run_golden_parity(dir)) return 1;
    }
    return 0;
}
