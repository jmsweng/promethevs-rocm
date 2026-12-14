#include "runtime/state_store.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>

#include "formats/b2_format.hpp"

namespace promethevs::runtime {

namespace {

constexpr char kStateMagic[8] = {'H', 'V', '4', '1', 'S', 'T', '0', '1'};
constexpr uint32_t kStateVersion = 1;

class BinWriter {
public:
    void write_bytes(const void* data, std::size_t n) {
        if (n == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), p, p + n);
    }

    template <typename T>
    void write_pod(const T& v) {
        write_bytes(&v, sizeof(T));
    }

    void write_str(const std::string& s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        write_pod(len);
        write_bytes(s.data(), len);
    }

    template <typename T>
    void write_vec(const std::vector<T>& v) {
        const uint32_t len = static_cast<uint32_t>(v.size());
        write_pod(len);
        write_bytes(v.data(), static_cast<std::size_t>(len) * sizeof(T));
    }

    std::vector<uint8_t>& buf() { return buf_; }
    const std::vector<uint8_t>& buf() const { return buf_; }

private:
    std::vector<uint8_t> buf_;
};

class BinReader {
public:
    BinReader(const uint8_t* data, std::size_t size) : data_(data), size_(size) {}

    bool read_bytes(void* dst, std::size_t n) {
        if (n > size_ - pos_) return false;
        if (n > 0) {
            std::memcpy(dst, data_ + pos_, n);
            pos_ += n;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& v) {
        return read_bytes(&v, sizeof(T));
    }

    bool read_str(std::string& s) {
        uint32_t len = 0;
        if (!read_pod(len)) return false;
        if (static_cast<std::size_t>(len) > size_ - pos_) return false;
        s.resize(len);
        return read_bytes(s.data(), len);
    }

    template <typename T>
    bool read_vec(std::vector<T>& v) {
        uint32_t len = 0;
        if (!read_pod(len)) return false;
        const std::size_t bytes = static_cast<std::size_t>(len) * sizeof(T);
        if (bytes > size_ - pos_) return false;
        v.resize(len);
        return read_bytes(v.data(), bytes);
    }

    std::size_t remaining() const { return size_ - pos_; }

private:
    const uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t pos_ = 0;
};

template <typename T>
void hash_pod(BinWriter& w, const T& v) {
    w.write_pod(v);
}

template <typename T>
void hash_vec(BinWriter& w, const std::vector<T>& v) {
    w.write_vec(v);
}

void write_forward_state(BinWriter& w, const model::ForwardState& st) {
    w.write_pod(st.max_seq_len);
    w.write_pod(st.seq_pos);
    w.write_pod(st.dspark_pos);

    const uint32_t n_layers = static_cast<uint32_t>(st.layers.size());
    w.write_pod(n_layers);
    for (const auto& lk : st.layers) {
        w.write_vec(lk.window_kv);
        w.write_vec(lk.comp_kv);
        w.write_vec(lk.comp_kv_state);
        w.write_vec(lk.comp_score_state);
        w.write_pod(lk.comp_partial_count);
        w.write_pod(lk.comp_len);
        w.write_vec(lk.index_k_cache);
    }

    const uint32_t n_dspark = static_cast<uint32_t>(st.dspark_window_kv.size());
    w.write_pod(n_dspark);
    for (const auto& dkv : st.dspark_window_kv) {
        w.write_vec(dkv);
    }
    w.write_vec(st.engram_token_history);
}

bool read_forward_state(BinReader& r, model::ForwardState& st, std::string& err) {
    uint32_t n_layers = 0;
    if (!r.read_pod(st.max_seq_len) || !r.read_pod(st.seq_pos) ||
        !r.read_pod(st.dspark_pos) || !r.read_pod(n_layers)) {
        err = "load_state: truncated ForwardState header";
        return false;
    }
    st.layers.resize(n_layers);
    for (uint32_t l = 0; l < n_layers; ++l) {
        auto& lk = st.layers[l];
        if (!r.read_vec(lk.window_kv) || !r.read_vec(lk.comp_kv) ||
            !r.read_vec(lk.comp_kv_state) || !r.read_vec(lk.comp_score_state) ||
            !r.read_pod(lk.comp_partial_count) || !r.read_pod(lk.comp_len) ||
            !r.read_vec(lk.index_k_cache)) {
            err = "load_state: truncated LayerKVState";
            return false;
        }
    }

    uint32_t n_dspark = 0;
    if (!r.read_pod(n_dspark)) {
        err = "load_state: truncated dspark count";
        return false;
    }
    st.dspark_window_kv.resize(n_dspark);
    for (uint32_t i = 0; i < n_dspark; ++i) {
        if (!r.read_vec(st.dspark_window_kv[i])) {
            err = "load_state: truncated dspark_window_kv";
            return false;
        }
    }
    if (!r.read_vec(st.engram_token_history)) {
        err = "load_state: truncated engram_token_history";
        return false;
    }
    return true;
}

}  // namespace

uint64_t hash_model_config(const model::MoEModelConfig& cfg) {
    BinWriter w;
    hash_pod(w, cfg.vocab_size);
    hash_pod(w, cfg.hidden_size);
    hash_pod(w, cfg.moe_intermediate_size);
    hash_pod(w, cfg.n_layers);
    hash_pod(w, cfg.n_mtp_layers);
    hash_pod(w, cfg.n_heads);
    hash_pod(w, cfg.head_dim);
    hash_pod(w, cfg.qk_rope_head_dim);
    hash_pod(w, cfg.q_lora_rank);
    hash_pod(w, cfg.o_lora_rank);
    hash_pod(w, cfg.o_groups);
    hash_pod(w, cfg.n_routed_experts);
    hash_pod(w, cfg.n_activated_experts);
    hash_pod(w, cfg.dspark_n_routed_experts);
    hash_pod(w, cfg.dspark_n_activated_experts);
    hash_pod(w, cfg.dspark_block_size);
    hash_pod(w, cfg.dspark_noise_token_id);
    hash_pod(w, cfg.dspark_markov_rank);
    hash_vec(w, cfg.dspark_target_layer_ids);
    hash_pod(w, cfg.hc_mult);
    hash_pod(w, cfg.hc_sinkhorn_iters);
    hash_pod(w, cfg.hc_eps);
    hash_pod(w, cfg.norm_eps);
    hash_pod(w, cfg.swiglu_limit);
    hash_pod(w, cfg.route_scale);
    hash_pod(w, cfg.window_size);
    hash_vec(w, cfg.compress_ratios);
    hash_vec(w, cfg.kv_source_layers);
    hash_vec(w, cfg.index_source_layers);
    hash_pod(w, cfg.index_n_heads);
    hash_pod(w, cfg.index_head_dim);
    hash_pod(w, cfg.index_topk);
    hash_pod(w, cfg.candidate_source_layer);
    hash_pod(w, cfg.candidate_topk_blocks);
    hash_pod(w, cfg.candidate_block_size);
    hash_pod(w, cfg.rope_theta);
    hash_pod(w, cfg.compress_rope_theta);
    hash_pod(w, cfg.original_seq_len);
    hash_pod(w, cfg.rope_factor);
    hash_pod(w, cfg.beta_fast);
    hash_pod(w, cfg.beta_slow);
    hash_vec(w, cfg.engram_layer_ids);
    hash_vec(w, cfg.engram_num_embeddings);
    hash_pod(w, cfg.engram_max_ngram_size);
    hash_pod(w, cfg.engram_n_heads);
    hash_pod(w, cfg.engram_head_dim);
    hash_pod(w, cfg.engram_pad_token_id);
    hash_pod(w, cfg.engram_compressed_vocab_size);
    hash_pod(w, cfg.max_seq_len);
    const int32_t fmt = static_cast<int32_t>(cfg.expert_format);
    hash_pod(w, fmt);
    return hv41b2::hash64(w.buf().data(), w.buf().size());
}

bool save_state(const std::string& path,
                const LaneScheduler& sched,
                const std::unordered_map<std::string, std::string>& identity,
                std::string& err) {
    if (!sched.model()) {
        err = "save_state: scheduler has null model";
        return false;
    }

    BinWriter w;
    w.write_bytes(kStateMagic, sizeof(kStateMagic));
    w.write_pod(kStateVersion);
    const uint64_t cfg_hash = hash_model_config(sched.model()->config());
    w.write_pod(cfg_hash);

    // Sorted identity KV pairs for deterministic serialization.
    std::vector<std::pair<std::string, std::string>> kv(identity.begin(), identity.end());
    std::sort(kv.begin(), kv.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const uint32_t kv_count = static_cast<uint32_t>(kv.size());
    w.write_pod(kv_count);
    for (const auto& [k, v] : kv) {
        w.write_str(k);
        w.write_str(v);
    }

    w.write_vec(sched.token_history());
    const LaneContext& leader = sched.leader();
    w.write_vec(leader.tokens);
    w.write_vec(leader.last_logits);
    w.write_vec(leader.last_main_hidden);

    write_forward_state(w, leader.state);
    write_forward_state(w, sched.draft_state());
    write_forward_state(w, sched.corrector().scfx().state);
    w.write_vec(sched.corrector().scfx().tokens);

    const uint64_t checksum = hv41b2::hash64(w.buf().data(), w.buf().size());
    w.write_pod(checksum);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        err = "save_state: failed to open file for writing: " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(w.buf().data()),
              static_cast<std::streamsize>(w.buf().size()));
    if (!out.good()) {
        err = "save_state: write error: " + path;
        return false;
    }
    return true;
}

bool load_state(const std::string& path,
                LaneScheduler& sched,
                const std::unordered_map<std::string, std::string>& expected_identity,
                bool strict_identity,
                std::string& err) {
    if (!sched.model()) {
        err = "load_state: scheduler has null model";
        return false;
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        err = "load_state: failed to open file: " + path;
        return false;
    }
    const std::streamsize fsize = in.tellg();
    if (fsize < static_cast<std::streamsize>(sizeof(kStateMagic) + sizeof(uint32_t) + sizeof(uint64_t))) {
        err = "load_state: file too small";
        return false;
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<std::size_t>(fsize));
    if (!in.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        err = "load_state: failed to read file";
        return false;
    }

    const std::size_t payload_size = buf.size() - sizeof(uint64_t);
    uint64_t stored_checksum = 0;
    std::memcpy(&stored_checksum, buf.data() + payload_size, sizeof(uint64_t));
    const uint64_t calc_checksum = hv41b2::hash64(buf.data(), payload_size);
    if (stored_checksum != calc_checksum) {
        err = "load_state: checksum mismatch";
        return false;
    }

    BinReader r(buf.data(), payload_size);
    char magic[8]{};
    uint32_t version = 0;
    uint64_t cfg_hash = 0;
    if (!r.read_bytes(magic, sizeof(magic)) || !r.read_pod(version) || !r.read_pod(cfg_hash)) {
        err = "load_state: truncated header";
        return false;
    }
    if (std::memcmp(magic, kStateMagic, sizeof(kStateMagic)) != 0) {
        err = "load_state: invalid magic";
        return false;
    }
    if (version != kStateVersion) {
        err = "load_state: unsupported version";
        return false;
    }
    const uint64_t expected_cfg_hash = hash_model_config(sched.model()->config());
    if (cfg_hash != expected_cfg_hash) {
        err = "load_state: model config hash mismatch";
        return false;
    }

    uint32_t kv_count = 0;
    if (!r.read_pod(kv_count)) {
        err = "load_state: truncated identity map";
        return false;
    }
    std::unordered_map<std::string, std::string> stored_identity;
    for (uint32_t i = 0; i < kv_count; ++i) {
        std::string k, v;
        if (!r.read_str(k) || !r.read_str(v)) {
            err = "load_state: truncated identity entry";
            return false;
        }
        stored_identity.emplace(std::move(k), std::move(v));
    }

    if (strict_identity && stored_identity != expected_identity) {
        err = "load_state: strict identity mismatch";
        return false;
    }

    std::vector<int32_t> tok_hist;
    std::vector<int32_t> leader_tokens;
    std::vector<float> last_logits;
    std::vector<float> last_main_hidden;
    if (!r.read_vec(tok_hist) || !r.read_vec(leader_tokens) ||
        !r.read_vec(last_logits) || !r.read_vec(last_main_hidden)) {
        err = "load_state: truncated token/logit state";
        return false;
    }

    model::ForwardState st;
    model::ForwardState draft_st;
    model::ForwardState scfx_st;
    std::vector<int32_t> scfx_tokens;
    if (!read_forward_state(r, st, err) ||
        !read_forward_state(r, draft_st, err) ||
        !read_forward_state(r, scfx_st, err) ||
        !r.read_vec(scfx_tokens)) {
        return false;
    }

    if (r.remaining() != 0) {
        err = "load_state: unexpected trailing bytes";
        return false;
    }

    sched.leader().state = std::move(st);
    sched.leader().tokens = std::move(leader_tokens);
    sched.leader().last_logits = std::move(last_logits);
    sched.leader().last_main_hidden = std::move(last_main_hidden);
    sched.draft_state() = std::move(draft_st);
    sched.corrector().scfx().state = std::move(scfx_st);
    sched.corrector().scfx().tokens = std::move(scfx_tokens);
    sched.set_token_history(std::move(tok_hist));
    sched.sync_lanes_from_leader();
    return true;
}

bool save_hint(const std::string& path, const HintRecord& hint, std::string& err) {
    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open()) {
        err = "save_hint: failed to open file for writing: " + path;
        return false;
    }
    out << "HV41HINT " << hint.version << "\n";
    out << "action=" << hint.action << "\n";
    out << "tool_name=" << hint.tool_name << "\n";
    out << "state_path=" << hint.state_path << "\n";
    out << "prefix_tokens=" << hint.prefix_tokens << "\n";

    std::vector<std::pair<std::string, std::string>> sorted_meta(hint.meta.begin(), hint.meta.end());
    std::sort(sorted_meta.begin(), sorted_meta.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [k, v] : sorted_meta) {
        out << "meta." << k << "=" << v << "\n";
    }
    if (!out.good()) {
        err = "save_hint: write error: " + path;
        return false;
    }
    return true;
}

bool load_hint(const std::string& path, HintRecord& hint, std::string& err) {
    std::ifstream in(path);
    if (!in.is_open()) {
        err = "load_hint: failed to open file: " + path;
        return false;
    }
    std::string header;
    if (!std::getline(in, header)) {
        err = "load_hint: empty file";
        return false;
    }
    if (!header.empty() && header.back() == '\r') {
        header.pop_back();
    }
    if (header.rfind("HV41HINT ", 0) != 0) {
        err = "load_hint: invalid header";
        return false;
    }
    hint = HintRecord{};
    hint.version = std::stoi(header.substr(9));

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) continue;
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = line.substr(0, eq);
        const std::string val = line.substr(eq + 1);
        if (key == "action") {
            hint.action = val;
        } else if (key == "tool_name") {
            hint.tool_name = val;
        } else if (key == "state_path") {
            hint.state_path = val;
        } else if (key == "prefix_tokens") {
            hint.prefix_tokens = std::stoi(val);
        } else if (key.rfind("meta.", 0) == 0) {
            hint.meta[key.substr(5)] = val;
        }
    }
    return true;
}

std::optional<std::string> BetweenTurnController::detect_tool_call(std::string_view text) {
    // Match <｜DSML｜ invoke name="..."> (fullwidth vertical line U+FF5C) or ASCII <|DSML| invoke name="...">
    const std::string_view markers[] = {
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C",
        "<|DSML|",
    };
    for (std::string_view marker : markers) {
        std::size_t pos = text.find(marker);
        while (pos != std::string_view::npos) {
            const std::size_t gt = text.find('>', pos + marker.size());
            if (gt == std::string_view::npos) break;
            const std::string_view tag = text.substr(pos + marker.size(), gt - (pos + marker.size()));
            const std::size_t inv = tag.find("invoke");
            if (inv != std::string_view::npos) {
                const std::size_t name_kw = tag.find("name=", inv);
                if (name_kw != std::string_view::npos) {
                    const std::size_t q1 = tag.find('"', name_kw + 5);
                    if (q1 != std::string_view::npos) {
                        const std::size_t q2 = tag.find('"', q1 + 1);
                        if (q2 != std::string_view::npos) {
                            return std::string(tag.substr(q1 + 1, q2 - (q1 + 1)));
                        }
                    }
                }
            }
            pos = text.find(marker, gt + 1);
        }
    }
    return std::nullopt;
}

BetweenTurnController::TurnAction BetweenTurnController::decide_action(
    std::string_view assistant_output,
    bool expect_tool_return) {
    if (detect_tool_call(assistant_output).has_value()) {
        return expect_tool_return ? TurnAction::Preload : TurnAction::Retain;
    }
    return TurnAction::Park;
}

void BetweenTurnController::start_preload(const std::string& state_path) {
    pending_state_path_ = state_path;
    preload_active_ = true;
    preload_cancelled_ = false;
}

void BetweenTurnController::cancel_preload() {
    if (preload_active_) {
        preload_cancelled_ = true;
        preload_active_ = false;
    }
}

}  // namespace promethevs::runtime
