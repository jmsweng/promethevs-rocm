#include "model/deepseek_v41.hpp"

#include <fcntl.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "formats/b2_format.hpp"
#include "formats/e2m1_e4m3.hpp"
#include "formats/safetensors.hpp"

namespace promethevs::model {

namespace {

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    return std::bit_cast<float>(u);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(u);
}

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float rand_uniform(uint64_t& state, float lo, float hi) {
    const uint64_t r = splitmix64(state) >> 11;
    const float u = static_cast<float>(r) * (1.0f / 9007199254740992.0f);
    return lo + (hi - lo) * u;
}

inline float swiglu_scalar(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = std::min(gate, limit);
        up = std::clamp(up, -limit, limit);
    }
    const float sig = 1.0f / (1.0f + std::exp(-gate));
    return (gate * sig) * up;
}

inline void apply_rope_interleaved_tail(float* x,
                                        const float* freqs_cos,
                                        const float* freqs_sin,
                                        int S, int H, int rd, int stride_d,
                                        bool inverse) {
    const int half = rd / 2;
    const int tail_off = stride_d - rd;
    for (int s = 0; s < S; ++s) {
        const float* cs = freqs_cos + static_cast<std::size_t>(s) * half;
        const float* sn = freqs_sin + static_cast<std::size_t>(s) * half;
        for (int h = 0; h < H; ++h) {
            float* xh = x + (static_cast<std::size_t>(s) * H + h) * stride_d + tail_off;
            for (int i = 0; i < half; ++i) {
                const float x0 = xh[2 * i];
                const float x1 = xh[2 * i + 1];
                const float c = cs[i];
                const float sv = inverse ? -sn[i] : sn[i];
                xh[2 * i] = x0 * c - x1 * sv;
                xh[2 * i + 1] = x0 * sv + x1 * c;
            }
        }
    }
}

inline void matmul_f32_nt(const float* a, const float* w, int M, int N, int K, float* out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<long long>(M) * N >= 1024)
#endif
    for (int n = 0; n < N; ++n) {
        const float* wn = w + static_cast<std::size_t>(n) * K;
        for (int m = 0; m < M; ++m) {
            const float* am = a + static_cast<std::size_t>(m) * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += am[k] * wn[k];
            }
            out[static_cast<std::size_t>(m) * N + n] = acc;
        }
    }
}

namespace pl_disk {

struct PlaneIndexHeader {
    char     magic[8];  // "HV41PLIX"
    uint32_t version;   // 1
    uint32_t count;
};

struct PlaneIndexEntry {
    uint32_t layer;
    uint32_t expert;
    uint64_t offset;
    uint64_t w1_bytes;
    uint64_t w2_bytes;
    uint64_t w3_bytes;
};

struct CodebookDisk {
    char             magic[8];      // "HV41CB02"
    uint32_t         version;       // 2
    uint32_t         samples_used;
    hv41pl::Codebook cb;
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

bool validate_codebook(const hv41pl::Codebook& cb) {
    for (int a = 0; a < 15; ++a) {
        for (int b = 0; b < 15; ++b) {
            for (int k = 0; k < 7; ++k) {
                const int8_t off = cb.top7[a][b][k];
                if (off == 99) continue;
                if (off < -a || off > b) return false;
            }
        }
    }
    return true;
}

}  // namespace pl_disk

bool read_tensor_f32(const promethevs::fmt::SafetensorsIndex& idx,
                     const std::string& name,
                     std::vector<float>& out,
                     bool required = true) {
    auto tv = idx.get_tensor(name);
    if (!tv.valid()) {
        return !required;
    }
    std::size_t count = 1;
    for (int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
    out.resize(count);
    using DType = promethevs::fmt::DType;
    if (tv.dtype == DType::F32) {
        std::memcpy(out.data(), tv.ptr, count * sizeof(float));
    } else if (tv.dtype == DType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.ptr);
        for (std::size_t i = 0; i < count; ++i) out[i] = bf16_to_f32(src[i]);
    } else if (tv.dtype == DType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.ptr);
        for (std::size_t i = 0; i < count; ++i) out[i] = f16_to_f32(src[i]);
    } else if (tv.dtype == DType::F8_E8M0 || tv.dtype == DType::U8) {
        for (std::size_t i = 0; i < count; ++i) out[i] = hv41rq::E8M0_TABLE[tv.ptr[i]];
    } else if (tv.dtype == DType::F8_E4M3) {
        for (std::size_t i = 0; i < count; ++i) out[i] = hv41rq::E4M3_TABLE[tv.ptr[i]];
    } else {
        return false;
    }
    return true;
}

bool read_linear_fp8(const promethevs::fmt::SafetensorsIndex& idx,
                     const std::string& prefix,
                     int expected_N,
                     int expected_K,
                     DeepSeekV41Model::LinearFP8& out,
                     bool required = true) {
    auto tv = idx.get_tensor(prefix + ".weight");
    if (!tv.valid()) {
        return !required;
    }
    out.N = expected_N;
    out.K = expected_K;

    using DType = promethevs::fmt::DType;
    if (tv.dtype == DType::F8_E4M3 || tv.dtype == DType::U8) {
        const std::size_t n_bytes = static_cast<std::size_t>(expected_N) * expected_K;
        if (tv.nbytes != n_bytes) return false;
        out.w_q.resize(n_bytes);
        std::memcpy(out.w_q.data(), tv.ptr, n_bytes);

        std::vector<float> scales;
        if (!read_tensor_f32(idx, prefix + ".scale", scales, false) || scales.empty()) {
            if (!read_tensor_f32(idx, prefix + ".weight_scale_inv", scales, false) || scales.empty()) {
                const std::size_t nb = (static_cast<std::size_t>(expected_N) + 31) / 32;
                const std::size_t kb = static_cast<std::size_t>(expected_K) / 32;
                scales.assign(nb * kb, 1.0f);
            }
        }
        out.w_s = std::move(scales);
        out.f32.clear();
        return true;
    }

    out.w_q.clear();
    out.w_s.clear();
    return read_tensor_f32(idx, prefix + ".weight", out.f32, required);
}

bool read_fp4_expert(const promethevs::fmt::SafetensorsIndex& idx,
                     const std::string& prefix,
                     DeepSeekV41Model::FP4Expert& exp) {
    auto load_pair = [&](const std::string& wname,
                         std::vector<uint8_t>& codes,
                         std::vector<uint8_t>& scales) -> bool {
        auto tc = idx.get_tensor(prefix + "." + wname + ".weight");
        auto ts = idx.get_tensor(prefix + "." + wname + ".scale");
        if (!ts.valid()) ts = idx.get_tensor(prefix + "." + wname + ".weight_scale_inv");
        if (!ts.valid()) ts = idx.get_tensor(prefix + "." + wname + ".weight_scale");
        if (!tc.valid() || !ts.valid()) return false;
        codes.assign(tc.ptr, tc.ptr + tc.nbytes);
        scales.assign(ts.ptr, ts.ptr + ts.nbytes);
        return true;
    };
    return load_pair("w1", exp.w1_c, exp.w1_s) &&
           load_pair("w2", exp.w2_c, exp.w2_s) &&
           load_pair("w3", exp.w3_c, exp.w3_s);
}

bool read_linear_fp8_any(const promethevs::fmt::SafetensorsIndex& idx,
                         const std::string& prefix,
                         DeepSeekV41Model::LinearFP8& out,
                         bool required = true) {
    auto tv = idx.get_tensor(prefix + ".weight");
    if (!tv.valid()) return !required;
    if (tv.shape.size() != 2) return false;
    return read_linear_fp8(idx, prefix,
                           static_cast<int>(tv.shape[0]),
                           static_cast<int>(tv.shape[1]),
                           out, required);
}

void make_synthetic_linear(DeepSeekV41Model::LinearFP8& lin, int N, int K, uint64_t& rng, float scale = 0.05f) {
    lin.N = N;
    lin.K = K;
    lin.f32.clear();
    lin.w_q.resize(static_cast<std::size_t>(N) * K);
    const std::size_t nb = (static_cast<std::size_t>(N) + 31) / 32;
    const std::size_t kb = static_cast<std::size_t>(K) / 32;
    lin.w_s.assign(nb * kb, scale);
    static constexpr uint8_t kCodes[8] = {0x00, 0x30, 0x38, 0x34, 0xB0, 0xB8, 0xB4, 0x28};
    for (std::size_t i = 0; i < lin.w_q.size(); ++i) {
        lin.w_q[i] = kCodes[splitmix64(rng) & 7u];
    }
}

void make_synthetic_fp4_expert(DeepSeekV41Model::FP4Expert& exp, int D, int FF, uint64_t& rng) {
    auto fill_mat = [&](int rows, int cols, std::vector<uint8_t>& c, std::vector<uint8_t>& s) {
        c.resize(static_cast<std::size_t>(rows) * (cols / 2));
        s.resize(static_cast<std::size_t>(rows) * (cols / 32));
        for (std::size_t i = 0; i < c.size(); ++i) {
            const uint8_t lo = static_cast<uint8_t>(splitmix64(rng) & 0xFu);
            const uint8_t hi = static_cast<uint8_t>(splitmix64(rng) & 0xFu);
            c[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        std::fill(s.begin(), s.end(), uint8_t{122});
    };
    fill_mat(FF, D, exp.w1_c, exp.w1_s);
    fill_mat(D, FF, exp.w2_c, exp.w2_s);
    fill_mat(FF, D, exp.w3_c, exp.w3_s);
}

}  // namespace

DeepSeekV41Model::PlaneStore::~PlaneStore() {
    for (int f : fds) {
        if (f >= 0) {
            if (reader) reader->close_file(f);
            else ::close(f);
        }
    }
    fds.clear();
    fd = -1;
}

DeepSeekV41Model::DeepSeekV41Model(MoEModelConfig cfg,
                                   gpu::ComputeBackend* backend,
                                   storage::ExpertCache* cache)
    : cfg_(std::move(cfg)), backend_(backend), cache_(cache) {
    if (!backend_) {
        throw std::invalid_argument("DeepSeekV41Model: backend must not be null");
    }
    if (cfg_.hidden_size % 32 == 0 && cfg_.moe_intermediate_size % 32 == 0 &&
        cfg_.hidden_size % 8 == 0 && cfg_.moe_intermediate_size % 8 == 0) {
        b2_w1_bytes_ = hv41b2::section_bytes(cfg_.moe_intermediate_size, cfg_.hidden_size);
        b2_w2_bytes_ = hv41b2::section_bytes(cfg_.hidden_size, cfg_.moe_intermediate_size);
        b2_w3_bytes_ = hv41b2::section_bytes(cfg_.moe_intermediate_size, cfg_.hidden_size);
    }
    layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
    mtp_layers_.resize(static_cast<std::size_t>(std::max(1, cfg_.n_mtp_layers)));
    engrams_.resize(cfg_.engram_layer_ids.size());
    for (std::size_t i = 0; i < cfg_.engram_layer_ids.size(); ++i) {
        engrams_[i].layer_id = cfg_.engram_layer_ids[i];
        engrams_[i].num_embeddings = (i < cfg_.engram_num_embeddings.size())
                                         ? cfg_.engram_num_embeddings[i]
                                         : 128;
        engrams_[i].emb_dim = cfg_.engram_n_heads * cfg_.engram_head_dim;
        engram_layer_map_[cfg_.engram_layer_ids[i]] = static_cast<int>(i);
    }
    precompute_yarn_rope();
    init_engram_hash();
}

void DeepSeekV41Model::set_b2_section_sizes(std::size_t w1_bytes,
                                            std::size_t w2_bytes,
                                            std::size_t w3_bytes) {
    b2_w1_bytes_ = w1_bytes;
    b2_w2_bytes_ = w2_bytes;
    b2_w3_bytes_ = w3_bytes;
}

bool DeepSeekV41Model::attach_plane_store(const std::string& pl_pack_path,
                                          const std::string& pl_idx_path,
                                          const std::string& cb_path,
                                          std::string* err) {
    // Support semicolon-separated multi-pack paths (e.g. dual-NVMe sharding); later shards override earlier ones.
    std::vector<std::string> pack_paths;
    {
        std::size_t pos = 0;
        while (pos < pl_pack_path.size()) {
            const std::size_t semi = pl_pack_path.find(';', pos);
            std::string part = (semi == std::string::npos) ? pl_pack_path.substr(pos)
                                                           : pl_pack_path.substr(pos, semi - pos);
            if (!part.empty()) pack_paths.push_back(std::move(part));
            if (semi == std::string::npos) break;
            pos = semi + 1;
        }
    }
    if (pack_paths.empty()) {
        if (err) *err = "Empty plane pack path";
        return false;
    }

    auto ps = std::make_unique<PlaneStore>();
    ps->reader = std::make_unique<storage::UringReader>(64, 4 * 1024 * 1024, 16);
    for (std::size_t pi = 0; pi < pack_paths.size(); ++pi) {
        const std::string& pp = pack_paths[pi];
        const std::string idx_p = (pi == 0 && !pl_idx_path.empty()) ? pl_idx_path : (pp + ".idx");
        int cur_fd = ps->reader->open_file(pp);
        if (cur_fd < 0) {
            cur_fd = ::open(pp.c_str(), O_RDONLY);
        }
        if (cur_fd < 0) {
            if (err) *err = "Failed to open plane pack: " + pp;
            return false;
        }
        ps->fds.push_back(cur_fd);
        if (ps->fd < 0) ps->fd = cur_fd;

        int ix_fd = ::open(idx_p.c_str(), O_RDONLY);
        if (ix_fd < 0) {
            if (err) *err = "Failed to open plane index: " + idx_p;
            return false;
        }
        pl_disk::PlaneIndexHeader hdr{};
        if (!pl_disk::pread_all(ix_fd, &hdr, sizeof(hdr), 0) ||
            std::memcmp(hdr.magic, "HV41PLIX", 8) != 0) {
            ::close(ix_fd);
            if (err) *err = "Invalid HV41PLIX header: " + idx_p;
            return false;
        }
        std::vector<pl_disk::PlaneIndexEntry> entries(hdr.count);
        if (hdr.count > 0 &&
            !pl_disk::pread_all(ix_fd, entries.data(),
                                entries.size() * sizeof(pl_disk::PlaneIndexEntry), sizeof(hdr))) {
            ::close(ix_fd);
            if (err) *err = "Failed to read HV41PLIX entries: " + idx_p;
            return false;
        }
        ::close(ix_fd);

        ps->index.reserve(std::max(ps->index.size(), entries.size()));
        for (const auto& e : entries) {
            const uint32_t key = storage::make_key(static_cast<uint16_t>(e.layer),
                                                   static_cast<uint16_t>(e.expert));
            ps->index[key] = PlaneIndexLoc{cur_fd, e.offset, e.w1_bytes, e.w2_bytes, e.w3_bytes};
        }
    }

    if (!cb_path.empty()) {
        int cb_fd = ::open(cb_path.c_str(), O_RDONLY);
        if (cb_fd >= 0) {
            pl_disk::CodebookDisk disk{};
            if (pl_disk::pread_all(cb_fd, &disk, sizeof(disk), 0) &&
                std::memcmp(disk.magic, "HV41CB02", 8) == 0 &&
                disk.version == 2 &&
                pl_disk::validate_codebook(disk.cb)) {
                ps->cb = disk.cb;
            }
            ::close(cb_fd);
        }
    }

    ps->tables = std::make_unique<hv41pl::Tables>(ps->cb);
    if (backend_) {
        backend_->set_plv1_lut(&ps->tables->lut[0][0], hv41b2::NSUB * 16);
    }
    plane_store_ = std::move(ps);
    return true;
}

bool DeepSeekV41Model::load_engram_meta(const std::string& path, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        if (err) *err = "Failed to open engram_meta: " + path;
        return false;
    }
    char magic[8] = {};
    f.read(magic, 8);
    if (std::memcmp(magic, "HV41ENG2", 8) != 0) {
        if (err) *err = "Invalid HV41ENG2 magic in: " + path;
        return false;
    }
    uint32_t ver = 0;
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&engram_meta_.vocab_size), 4);
    f.read(reinterpret_cast<char*>(&engram_meta_.compressed_vocab_size), 4);
    f.read(reinterpret_cast<char*>(&engram_meta_.pad_compressed_id), 4);
    f.read(reinterpret_cast<char*>(&engram_meta_.n_engram_layers), 4);
    f.read(reinterpret_cast<char*>(&engram_meta_.max_ngram_size), 4);
    f.read(reinterpret_cast<char*>(&engram_meta_.n_heads), 4);
    if (!f.good() || ver != 2) {
        if (err) *err = "Invalid HV41ENG2 header in: " + path;
        return false;
    }

    engram_meta_.token_map.resize(engram_meta_.vocab_size);
    f.read(reinterpret_cast<char*>(engram_meta_.token_map.data()),
           static_cast<std::streamsize>(engram_meta_.vocab_size * sizeof(int32_t)));

    const uint32_t n_layers = engram_meta_.n_engram_layers;
    const uint32_t max_ng = engram_meta_.max_ngram_size;
    const uint32_t n_cols = (max_ng > 1 ? (max_ng - 1) : 0) * engram_meta_.n_heads;

    std::vector<int64_t> mult_buf(static_cast<std::size_t>(n_layers) * max_ng);
    std::vector<int64_t> prime_buf(static_cast<std::size_t>(n_layers) * n_cols);
    std::vector<int64_t> off_buf(static_cast<std::size_t>(n_layers) * n_cols);

    f.read(reinterpret_cast<char*>(mult_buf.data()),
           static_cast<std::streamsize>(mult_buf.size() * sizeof(int64_t)));
    f.read(reinterpret_cast<char*>(prime_buf.data()),
           static_cast<std::streamsize>(prime_buf.size() * sizeof(int64_t)));
    f.read(reinterpret_cast<char*>(off_buf.data()),
           static_cast<std::streamsize>(off_buf.size() * sizeof(int64_t)));
    if (!f.good()) {
        if (err) *err = "Truncated HV41ENG2 payload in: " + path;
        return false;
    }

    for (uint32_t k = 0; k < n_layers && k < engrams_.size(); ++k) {
        auto& eng = engrams_[k];
        eng.n_hash_cols = static_cast<int>(n_cols);
        eng.hash_multipliers.resize(max_ng);
        for (uint32_t n = 0; n < max_ng; ++n) {
            eng.hash_multipliers[n] = static_cast<uint64_t>(mult_buf[k * max_ng + n]);
        }
        eng.primes.assign(prime_buf.begin() + static_cast<std::ptrdiff_t>(k * n_cols),
                          prime_buf.begin() + static_cast<std::ptrdiff_t>((k + 1) * n_cols));
        eng.offsets.assign(off_buf.begin() + static_cast<std::ptrdiff_t>(k * n_cols),
                           off_buf.begin() + static_cast<std::ptrdiff_t>((k + 1) * n_cols));
    }

    engram_meta_.loaded = true;
    return true;
}

void DeepSeekV41Model::precompute_yarn_rope() {
    const int rd = cfg_.qk_rope_head_dim;
    const int half = rd / 2;
    const int max_s = std::max(1, cfg_.max_seq_len);

    auto compute_table = [&](float theta, int orig_len, float factor,
                             std::vector<float>& cos_out, std::vector<float>& sin_out) {
        cos_out.resize(static_cast<std::size_t>(max_s) * half);
        sin_out.resize(static_cast<std::size_t>(max_s) * half);
        std::vector<double> inv_freq(half);
        const double pi = 3.14159265358979323846;

        for (int i = 0; i < half; ++i) {
            const double base = 1.0 / std::pow(static_cast<double>(theta),
                                               static_cast<double>(2 * i) / static_cast<double>(rd));
            if (orig_len > 0 && factor > 1.0f) {
                auto find_corr = [&](float n_rot) -> double {
                    return (static_cast<double>(rd) *
                            std::log(static_cast<double>(orig_len) / (static_cast<double>(n_rot) * 2.0 * pi))) /
                           (2.0 * std::log(static_cast<double>(theta)));
                };
                const double low = std::max(std::floor(find_corr(cfg_.beta_fast)), 0.0);
                const double high = std::min(std::ceil(find_corr(cfg_.beta_slow)), static_cast<double>(rd - 1));
                const double span = std::max(high - low, 1e-3);
                const double ramp = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
                const double smooth = 1.0 - ramp;
                inv_freq[i] = (base / static_cast<double>(factor)) * (1.0 - smooth) + base * smooth;
            } else {
                inv_freq[i] = base;
            }
        }
        const float mscale = (!cfg_.v41_1214_exact && orig_len > 0 && factor > 1.0f)
                                 ? static_cast<float>(0.1 * std::log(static_cast<double>(factor)) + 1.0)
                                 : 1.0f;
        for (int pos = 0; pos < max_s; ++pos) {
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(pos) * inv_freq[i];
                cos_out[static_cast<std::size_t>(pos) * half + i] = static_cast<float>(std::cos(ang)) * mscale;
                sin_out[static_cast<std::size_t>(pos) * half + i] = static_cast<float>(std::sin(ang)) * mscale;
            }
        }
    };

    compute_table(cfg_.rope_theta, 0, 1.0f, rope_cos_, rope_sin_);
    compute_table(cfg_.compress_rope_theta, cfg_.original_seq_len, cfg_.rope_factor,
                  comp_rope_cos_, comp_rope_sin_);
}

void DeepSeekV41Model::init_engram_hash(uint64_t seed) {
    uint64_t s = seed;
    for (auto& eng : engrams_) {
        eng.hash_multipliers.resize(static_cast<std::size_t>(cfg_.engram_max_ngram_size));
        for (int n = 0; n < cfg_.engram_max_ngram_size; ++n) {
            eng.hash_multipliers[static_cast<std::size_t>(n)] = splitmix64(s) | 1ULL;
        }
    }
}

void DeepSeekV41Model::attach_b2_expert(int layer, int expert,
                                        std::vector<uint8_t> b2_w1,
                                        std::vector<uint8_t> b2_w2,
                                        std::vector<uint8_t> b2_w3) {
    if (layer < 0 || layer >= cfg_.n_layers) return;
    auto& lw = layers_[static_cast<std::size_t>(layer)];
    if (expert < 0 || expert >= static_cast<int>(lw.routed_b2.size())) return;
    auto& be = lw.routed_b2[static_cast<std::size_t>(expert)];
    be.w1 = std::move(b2_w1);
    be.w2 = std::move(b2_w2);
    be.w3 = std::move(b2_w3);
    be.attached = true;
}

bool DeepSeekV41Model::load_from_safetensors(const std::string& model_dirs, std::string* err) {
    st_index_ = std::make_unique<promethevs::fmt::SafetensorsIndex>();
    if (!st_index_->open(model_dirs, "model.safetensors.index.json", err)) {
        st_index_.reset();
        return false;
    }
    const auto& idx = *st_index_;

    const int D = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate_size;

    if (!read_tensor_f32(idx, "embed.weight", embed_weight_, true)) {
        if (err) *err = "Missing embed.weight";
        return false;
    }
    if (!read_tensor_f32(idx, "norm.weight", norm_weight_, true)) {
        if (err) *err = "Missing norm.weight";
        return false;
    }
    if (!read_linear_fp8(idx, "head", cfg_.vocab_size, D, head_weight_, true)) {
        if (err) *err = "Missing head.weight";
        return false;
    }

    auto is_in = [](const std::vector<int>& v, int val) {
        return std::find(v.begin(), v.end(), val) != v.end();
    };

    const bool lazy_routed = (cache_ != nullptr) || (cfg_.n_routed_experts > 32);

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[static_cast<std::size_t>(l)];
        const std::string p = "layers." + std::to_string(l);

        // Hyper-connections (1214 naming first, legacy fallback)
        const bool hc_ok =
            (read_tensor_f32(idx, p + ".hc_attn_fn", lw.attn_hc_mix, false) ||
             read_tensor_f32(idx, p + ".attn_hc_mix.weight", lw.attn_hc_mix, false)) &&
            (read_tensor_f32(idx, p + ".hc_attn_scale", lw.attn_hc_scale, false) ||
             read_tensor_f32(idx, p + ".attn_hc_scale", lw.attn_hc_scale, false)) &&
            (read_tensor_f32(idx, p + ".hc_attn_base", lw.attn_hc_base, false) ||
             read_tensor_f32(idx, p + ".attn_hc_base", lw.attn_hc_base, false)) &&
            (read_tensor_f32(idx, p + ".hc_ffn_fn", lw.ffn_hc_mix, false) ||
             read_tensor_f32(idx, p + ".ffn_hc_mix.weight", lw.ffn_hc_mix, false)) &&
            (read_tensor_f32(idx, p + ".hc_ffn_scale", lw.ffn_hc_scale, false) ||
             read_tensor_f32(idx, p + ".ffn_hc_scale", lw.ffn_hc_scale, false)) &&
            (read_tensor_f32(idx, p + ".hc_ffn_base", lw.ffn_hc_base, false) ||
             read_tensor_f32(idx, p + ".ffn_hc_base", lw.ffn_hc_base, false));
        if (!hc_ok) {
            if (err) *err = "Missing HC weights in layer " + std::to_string(l);
            return false;
        }

        if (!read_tensor_f32(idx, p + ".attn_norm.weight", lw.attn_norm, true) ||
            !read_linear_fp8(idx, p + ".attn.wq_a", cfg_.q_lora_rank, D, lw.wq_a, true) ||
            !read_tensor_f32(idx, p + ".attn.q_norm.weight", lw.q_norm, true) ||
            !read_linear_fp8(idx, p + ".attn.wq_b", cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank, lw.wq_b, true) ||
            !read_linear_fp8(idx, p + ".attn.wkv", cfg_.head_dim, D, lw.wkv, true) ||
            !read_linear_fp8_any(idx, p + ".attn.wo_a", lw.wo_a, true) ||
            !read_linear_fp8_any(idx, p + ".attn.wo_b", lw.wo_b, true)) {
            if (err) *err = "Missing attention weights in layer " + std::to_string(l);
            return false;
        }
        read_tensor_f32(idx, p + ".attn.kv_norm.weight", lw.kv_norm, false);
        read_tensor_f32(idx, p + ".attn.attn_sink", lw.attn_sink, false);

        const int cr = (l < static_cast<int>(cfg_.compress_ratios.size())) ? cfg_.compress_ratios[l] : 0;
        if (cr > 0 && idx.has_tensor(p + ".attn.compressor.proj.weight")) {
            lw.has_compressor = true;
            read_linear_fp8(idx, p + ".attn.compressor.proj", cfg_.head_dim, cfg_.head_dim, lw.comp_proj, true);
            read_tensor_f32(idx, p + ".attn.compressor.score", lw.comp_score, false);
        } else if (cr > 0 && idx.has_tensor(p + ".attn.compressor.wkv.weight")) {
            lw.has_compressor = true;
            read_linear_fp8_any(idx, p + ".attn.compressor.wkv", lw.comp_proj, true);
            read_linear_fp8_any(idx, p + ".attn.compressor.wgate", lw.comp_wgate, false);
            read_tensor_f32(idx, p + ".attn.compressor.norm.weight", lw.comp_norm, false);
        }
        if (is_in(cfg_.index_source_layers, l) && idx.has_tensor(p + ".attn.indexer.wq.weight")) {
            lw.has_indexer = true;
            read_linear_fp8(idx, p + ".attn.indexer.wq", cfg_.index_n_heads * cfg_.index_head_dim, D, lw.idx_wq, true);
            read_linear_fp8(idx, p + ".attn.indexer.wk", cfg_.index_head_dim, D, lw.idx_wk, true);
        } else if (is_in(cfg_.index_source_layers, l) && idx.has_tensor(p + ".attn.indexer.wq_b.weight")) {
            lw.has_indexer = true;
            read_linear_fp8_any(idx, p + ".attn.indexer.wq_b", lw.idx_wq, true);
            read_linear_fp8_any(idx, p + ".attn.indexer.wk", lw.idx_wk, true);
        }

        const std::string moe_p = idx.has_tensor(p + ".ffn.gate.weight") ? (p + ".ffn") : (p + ".moe");
        if (!read_tensor_f32(idx, p + ".ffn_norm.weight", lw.ffn_norm, true) ||
            !read_tensor_f32(idx, moe_p + ".gate.weight", lw.gate_w, true)) {
            if (err) *err = "Missing MoE gate/norm in layer " + std::to_string(l);
            return false;
        }
        read_tensor_f32(idx, moe_p + ".gate.bias", lw.gate_bias, false);

        lw.routed_b2.resize(static_cast<std::size_t>(cfg_.n_routed_experts));
        if (!lazy_routed) {
            lw.routed_fp4.resize(static_cast<std::size_t>(cfg_.n_routed_experts));
            for (int e = 0; e < cfg_.n_routed_experts; ++e) {
                if (!read_fp4_expert(idx, moe_p + ".experts." + std::to_string(e),
                                     lw.routed_fp4[static_cast<std::size_t>(e)])) {
                    if (err) *err = "Missing FP4 expert " + std::to_string(e) + " in layer " + std::to_string(l);
                    return false;
                }
            }
        }
        if (!read_linear_fp8(idx, moe_p + ".shared_experts.w1", FF, D, lw.shared_w1, true) ||
            !read_linear_fp8(idx, moe_p + ".shared_experts.w2", D, FF, lw.shared_w2, true) ||
            !read_linear_fp8(idx, moe_p + ".shared_experts.w3", FF, D, lw.shared_w3, true)) {
            if (err) *err = "Missing shared_experts in layer " + std::to_string(l);
            return false;
        }
    }

    // Engram tables: zero-copy mmap for 1214 (189 GiB!), eager copy only for tiny legacy tables.
    for (std::size_t k = 0; k < engrams_.size(); ++k) {
        auto& eng = engrams_[k];
        const std::string p1214 = "layers." + std::to_string(eng.layer_id) + ".engram";
        const std::string plegacy = "engram." + std::to_string(k);
        if (idx.has_tensor(p1214 + ".embed.weight")) {
            auto tv = idx.get_tensor(p1214 + ".embed.weight");
            auto ts = idx.get_tensor(p1214 + ".embed.scale");
            if (tv.valid()) {
                eng.table_q_ptr = tv.ptr;
                eng.table_s_u8_ptr = ts.valid() ? ts.ptr : nullptr;
                if (tv.shape.size() == 2) {
                    eng.num_embeddings = static_cast<int>(tv.shape[0]);
                    eng.emb_dim = static_cast<int>(tv.shape[1]);
                }
                if (!read_linear_fp8_any(idx, p1214 + ".wkv", eng.wkv, true) ||
                    !read_tensor_f32(idx, p1214 + ".q_weight", eng.q_w, true) ||
                    !read_tensor_f32(idx, p1214 + ".k_weight", eng.k_w, true)) {
                    if (err) *err = "Missing 1214 Engram weights for layer " + std::to_string(eng.layer_id);
                    return false;
                }
            }
        } else {
            auto tv = idx.get_tensor(plegacy + ".table.weight");
            if (tv.valid()) {
                eng.table_q.assign(tv.ptr, tv.ptr + tv.nbytes);
                if (!read_tensor_f32(idx, plegacy + ".table.scale", eng.table_s, false) || eng.table_s.empty()) {
                    eng.table_s.assign(static_cast<std::size_t>(eng.num_embeddings) * (eng.emb_dim / 32), 1.0f);
                }
                if (!read_linear_fp8(idx, plegacy + ".wkv", 2 * D, eng.emb_dim, eng.wkv, true) ||
                    !read_tensor_f32(idx, plegacy + ".q_w", eng.q_w, true) ||
                    !read_tensor_f32(idx, plegacy + ".k_w", eng.k_w, true)) {
                    if (err) *err = "Missing Engram weights for index " + std::to_string(k);
                    return false;
                }
            }
        }
    }

    {
        std::string first_dir = model_dirs;
        const std::size_t semi = first_dir.find(';');
        if (semi != std::string::npos) first_dir = first_dir.substr(0, semi);
        while (first_dir.size() > 1 && first_dir.back() == '/') first_dir.pop_back();
        if (!engram_meta_.loaded) {
            std::ifstream test_em(first_dir + "/engram_meta.bin", std::ios::binary);
            if (test_em.is_open()) {
                test_em.close();
                load_engram_meta(first_dir + "/engram_meta.bin", nullptr);
            }
        }
        std::ifstream hf(first_dir + "/engram_hash.bin", std::ios::binary);
        if (hf.is_open()) {
            uint32_t magic = 0, ver = 0, n_eng = 0, max_ng = 0;
            hf.read(reinterpret_cast<char*>(&magic), 4);
            hf.read(reinterpret_cast<char*>(&ver), 4);
            hf.read(reinterpret_cast<char*>(&n_eng), 4);
            hf.read(reinterpret_cast<char*>(&max_ng), 4);
            if (hf.good() && magic == 0x454E4748u && ver == 1 &&
                n_eng == engrams_.size() && max_ng == static_cast<uint32_t>(cfg_.engram_max_ngram_size)) {
                for (auto& eng : engrams_) {
                    eng.hash_multipliers.resize(max_ng);
                    hf.read(reinterpret_cast<char*>(eng.hash_multipliers.data()),
                            static_cast<std::streamsize>(max_ng * sizeof(uint64_t)));
                }
            }
        }
    }

    const bool lazy_mtp_experts = (cfg_.dspark_n_routed_experts > 32);
    for (int j = 0; j < static_cast<int>(mtp_layers_.size()); ++j) {
        auto& dw = mtp_layers_[static_cast<std::size_t>(j)];
        const std::string p = "mtp." + std::to_string(j);
        if (!idx.has_tensor(p + ".attn_norm.weight")) continue;

        read_tensor_f32(idx, p + ".hc_attn_fn", dw.attn_hc_mix, false);
        read_tensor_f32(idx, p + ".hc_attn_scale", dw.attn_hc_scale, false);
        read_tensor_f32(idx, p + ".hc_attn_base", dw.attn_hc_base, false);
        read_tensor_f32(idx, p + ".hc_ffn_fn", dw.ffn_hc_mix, false);
        read_tensor_f32(idx, p + ".hc_ffn_scale", dw.ffn_hc_scale, false);
        read_tensor_f32(idx, p + ".hc_ffn_base", dw.ffn_hc_base, false);

        read_tensor_f32(idx, p + ".attn_norm.weight", dw.attn_norm, true);
        read_linear_fp8(idx, p + ".attn.wq_a", cfg_.q_lora_rank, D, dw.wq_a, true);
        read_tensor_f32(idx, p + ".attn.q_norm.weight", dw.q_norm, true);
        read_linear_fp8(idx, p + ".attn.wq_b", cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank, dw.wq_b, true);
        read_linear_fp8(idx, p + ".attn.wkv", cfg_.head_dim, D, dw.wkv, true);
        read_tensor_f32(idx, p + ".attn.kv_norm.weight", dw.kv_norm, false);
        read_tensor_f32(idx, p + ".attn.attn_sink", dw.attn_sink, false);
        read_linear_fp8_any(idx, p + ".attn.wo_a", dw.wo_a, true);
        read_linear_fp8_any(idx, p + ".attn.wo_b", dw.wo_b, true);

        const std::string mp = idx.has_tensor(p + ".ffn.gate.weight") ? (p + ".ffn") : (p + ".moe");
        read_tensor_f32(idx, p + ".ffn_norm.weight", dw.ffn_norm, true);
        read_tensor_f32(idx, mp + ".gate.weight", dw.gate_w, true);
        read_tensor_f32(idx, mp + ".gate.bias", dw.gate_bias, false);

        if (!lazy_mtp_experts) {
            dw.routed_fp4.resize(static_cast<std::size_t>(cfg_.dspark_n_routed_experts));
            for (int e = 0; e < cfg_.dspark_n_routed_experts; ++e) {
                read_fp4_expert(idx, mp + ".experts." + std::to_string(e),
                                dw.routed_fp4[static_cast<std::size_t>(e)]);
            }
        }
        read_linear_fp8(idx, mp + ".shared_experts.w1", FF, D, dw.shared_w1, true);
        read_linear_fp8(idx, mp + ".shared_experts.w2", D, FF, dw.shared_w2, true);
        read_linear_fp8(idx, mp + ".shared_experts.w3", FF, D, dw.shared_w3, true);

        read_linear_fp8_any(idx, p + ".main_proj", dw.main_proj, false);
        read_tensor_f32(idx, p + ".main_norm.weight", dw.main_norm, false);
        read_tensor_f32(idx, p + ".norm.weight", dw.norm, false);
        read_tensor_f32(idx, p + ".markov_head.embed.weight", dw.markov_embed, false);
        read_tensor_f32(idx, p + ".markov_head.head.weight", dw.markov_head, false);
        read_tensor_f32(idx, p + ".confidence_head.proj.weight", dw.conf_proj, false);

        read_tensor_f32(idx, p + ".hidden_proj.weight", dw.hidden_proj, false);
        read_tensor_f32(idx, p + ".markov_u.weight", dw.markov_u, false);
        read_tensor_f32(idx, p + ".markov_v.weight", dw.markov_v, false);
        read_tensor_f32(idx, p + ".conf.weight", dw.conf_w, false);
        std::vector<float> cb;
        if (read_tensor_f32(idx, p + ".conf.bias", cb, false) && !cb.empty()) {
            dw.conf_b = cb[0];
        }
    }

    return true;
}

void DeepSeekV41Model::init_synthetic_weights(uint64_t seed) {
    uint64_t rng = seed;
    const int D = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate_size;
    const int hc = cfg_.hc_mult;
    const int hc_mix_rows = 2 * hc + hc * hc;

    embed_weight_.resize(static_cast<std::size_t>(cfg_.vocab_size) * D);
    for (float& v : embed_weight_) v = rand_uniform(rng, -0.1f, 0.1f);

    norm_weight_.assign(static_cast<std::size_t>(D), 1.0f);
    make_synthetic_linear(head_weight_, cfg_.vocab_size, D, rng, 0.05f);

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[static_cast<std::size_t>(l)];
        lw.attn_hc_mix.resize(static_cast<std::size_t>(hc_mix_rows) * hc * D);
        for (float& v : lw.attn_hc_mix) v = rand_uniform(rng, -0.02f, 0.02f);
        lw.attn_hc_scale.assign({0.1f, 0.1f, 0.1f});
        lw.attn_hc_base.assign(static_cast<std::size_t>(hc_mix_rows), 0.0f);

        lw.ffn_hc_mix.resize(static_cast<std::size_t>(hc_mix_rows) * hc * D);
        for (float& v : lw.ffn_hc_mix) v = rand_uniform(rng, -0.02f, 0.02f);
        lw.ffn_hc_scale.assign({0.1f, 0.1f, 0.1f});
        lw.ffn_hc_base.assign(static_cast<std::size_t>(hc_mix_rows), 0.0f);

        lw.attn_norm.assign(static_cast<std::size_t>(D), 1.0f);
        make_synthetic_linear(lw.wq_a, cfg_.q_lora_rank, D, rng, 0.04f);
        lw.q_norm.assign(static_cast<std::size_t>(cfg_.q_lora_rank), 1.0f);
        make_synthetic_linear(lw.wq_b, cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank, rng, 0.04f);
        make_synthetic_linear(lw.wkv, cfg_.head_dim, D, rng, 0.04f);
        make_synthetic_linear(lw.wo_a, cfg_.o_lora_rank, (cfg_.n_heads / cfg_.o_groups) * cfg_.head_dim, rng, 0.04f);
        make_synthetic_linear(lw.wo_b, D, cfg_.o_lora_rank, rng, 0.04f);

        lw.ffn_norm.assign(static_cast<std::size_t>(D), 1.0f);
        lw.gate_w.resize(static_cast<std::size_t>(cfg_.n_routed_experts) * D);
        for (float& v : lw.gate_w) v = rand_uniform(rng, -0.1f, 0.1f);
        lw.gate_bias.assign(static_cast<std::size_t>(cfg_.n_routed_experts), 0.0f);

        lw.routed_fp4.resize(static_cast<std::size_t>(cfg_.n_routed_experts));
        lw.routed_b2.resize(static_cast<std::size_t>(cfg_.n_routed_experts));
        for (int e = 0; e < cfg_.n_routed_experts; ++e) {
            make_synthetic_fp4_expert(lw.routed_fp4[static_cast<std::size_t>(e)], D, FF, rng);
        }
        make_synthetic_linear(lw.shared_w1, FF, D, rng, 0.04f);
        make_synthetic_linear(lw.shared_w2, D, FF, rng, 0.04f);
        make_synthetic_linear(lw.shared_w3, FF, D, rng, 0.04f);
    }

    for (auto& eng : engrams_) {
        eng.table_q.resize(static_cast<std::size_t>(eng.num_embeddings) * eng.emb_dim);
        for (uint8_t& q : eng.table_q) q = (splitmix64(rng) & 1u) ? 0x38u : 0xB8u;
        eng.table_s.assign(static_cast<std::size_t>(eng.num_embeddings) * (eng.emb_dim / 32), 0.05f);
        make_synthetic_linear(eng.wkv, 2 * D, eng.emb_dim, rng, 0.04f);
        eng.q_w.assign(static_cast<std::size_t>(D), 1.0f);
        eng.k_w.assign(static_cast<std::size_t>(D), 1.0f);
    }

    for (auto& dw : mtp_layers_) {
        dw.attn_norm.assign(static_cast<std::size_t>(D), 1.0f);
        make_synthetic_linear(dw.wq_a, cfg_.q_lora_rank, D, rng, 0.04f);
        dw.q_norm.assign(static_cast<std::size_t>(cfg_.q_lora_rank), 1.0f);
        make_synthetic_linear(dw.wq_b, cfg_.n_heads * cfg_.head_dim, cfg_.q_lora_rank, rng, 0.04f);
        make_synthetic_linear(dw.wkv, cfg_.head_dim, D, rng, 0.04f);
        make_synthetic_linear(dw.wo_a, cfg_.o_lora_rank, (cfg_.n_heads / cfg_.o_groups) * cfg_.head_dim, rng, 0.04f);
        make_synthetic_linear(dw.wo_b, D, cfg_.o_lora_rank, rng, 0.04f);

        dw.ffn_norm.assign(static_cast<std::size_t>(D), 1.0f);
        dw.gate_w.resize(static_cast<std::size_t>(cfg_.dspark_n_routed_experts) * D);
        for (float& v : dw.gate_w) v = rand_uniform(rng, -0.1f, 0.1f);
        dw.gate_bias.assign(static_cast<std::size_t>(cfg_.dspark_n_routed_experts), 0.0f);
        dw.routed_fp4.resize(static_cast<std::size_t>(cfg_.dspark_n_routed_experts));
        for (int e = 0; e < cfg_.dspark_n_routed_experts; ++e) {
            make_synthetic_fp4_expert(dw.routed_fp4[static_cast<std::size_t>(e)], D, FF, rng);
        }
        make_synthetic_linear(dw.shared_w1, FF, D, rng, 0.04f);
        make_synthetic_linear(dw.shared_w2, D, FF, rng, 0.04f);
        make_synthetic_linear(dw.shared_w3, FF, D, rng, 0.04f);

        const int n_tgt = std::max(1, static_cast<int>(cfg_.dspark_target_layer_ids.size()));
        dw.hidden_proj.resize(static_cast<std::size_t>(D) * n_tgt * D);
        for (float& v : dw.hidden_proj) v = rand_uniform(rng, -0.05f, 0.05f);
        dw.markov_u.resize(static_cast<std::size_t>(cfg_.dspark_markov_rank) * D);
        for (float& v : dw.markov_u) v = rand_uniform(rng, -0.05f, 0.05f);
        dw.markov_v.resize(static_cast<std::size_t>(cfg_.vocab_size) * cfg_.dspark_markov_rank);
        for (float& v : dw.markov_v) v = rand_uniform(rng, -0.05f, 0.05f);
        dw.conf_w.resize(static_cast<std::size_t>(D));
        for (float& v : dw.conf_w) v = rand_uniform(rng, -0.1f, 0.1f);
        dw.conf_b = 0.0f;
    }
}

void DeepSeekV41Model::run_linear(const LinearFP8& w, const float* x, int M, float* out,
                                  gpu::StreamKind stream) const {
    if (!w.w_q.empty()) {
        backend_->linear_fp8_f32(x, w.w_q.data(), w.w_s.data(), M, w.N, w.K, out, stream);
    } else if (!w.f32.empty()) {
        backend_->linear_f32(x, w.f32.data(), M, w.N, w.K, out, stream);
    }
}

void DeepSeekV41Model::run_grouped_wo_a(const LinearFP8& wo_a, const float* x, int M, float* out,
                                        gpu::StreamKind stream) const {
    const int G = cfg_.o_groups;
    const int in_g = (cfg_.n_heads / G) * cfg_.head_dim;
    const int wo_out = wo_a.N;
    const int out_g = wo_out / G;

    if (!wo_a.w_q.empty()) {
        backend_->grouped_wo_a_fp8_f32(x, wo_a.w_q.data(), wo_a.w_s.data(),
                                       M, G, out_g, in_g, out, stream);
    } else if (!wo_a.f32.empty()) {
        for (int g = 0; g < G; ++g) {
            const float* wg = wo_a.f32.data() + static_cast<std::size_t>(g) * out_g * in_g;
            for (int m = 0; m < M; ++m) {
                const float* xm = x + static_cast<std::size_t>(m) * (G * in_g) + static_cast<std::size_t>(g) * in_g;
                float* om = out + static_cast<std::size_t>(m) * wo_out + static_cast<std::size_t>(g) * out_g;
                matmul_f32_nt(xm, wg, 1, out_g, in_g, om);
            }
        }
    }
}

bool DeepSeekV41Model::resolve_fp4_expert_from_index(int layer, int expert,
                                                     const uint8_t*& w1_c, const uint8_t*& w1_s,
                                                     const uint8_t*& w2_c, const uint8_t*& w2_s,
                                                     const uint8_t*& w3_c, const uint8_t*& w3_s) const {
    if (!st_index_) return false;
    const std::string p = "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert);
    auto c1 = st_index_->get_tensor(p + ".w1.weight");
    auto s1 = st_index_->get_tensor(p + ".w1.scale");
    auto c2 = st_index_->get_tensor(p + ".w2.weight");
    auto s2 = st_index_->get_tensor(p + ".w2.scale");
    auto c3 = st_index_->get_tensor(p + ".w3.weight");
    auto s3 = st_index_->get_tensor(p + ".w3.scale");
    if (!c1.valid() || !s1.valid() || !c2.valid() || !s2.valid() || !c3.valid() || !s3.valid()) {
        return false;
    }
    w1_c = c1.ptr; w1_s = s1.ptr;
    w2_c = c2.ptr; w2_s = s2.ptr;
    w3_c = c3.ptr; w3_s = s3.ptr;
    return true;
}

bool DeepSeekV41Model::restore_fp4_from_plane(int layer, int expert,
                                              const uint8_t* b2_rec,
                                              std::vector<uint8_t>& c1, std::vector<uint8_t>& s1,
                                              std::vector<uint8_t>& c2, std::vector<uint8_t>& s2,
                                              std::vector<uint8_t>& c3, std::vector<uint8_t>& s3) const {
    if (!plane_store_ || plane_store_->fd < 0 || !b2_rec) return false;
    const uint32_t key = storage::make_key(static_cast<uint16_t>(layer),
                                           static_cast<uint16_t>(expert));
    auto it = plane_store_->index.find(key);
    if (it == plane_store_->index.end()) return false;
    const auto& loc = it->second;
    const std::size_t total = static_cast<std::size_t>(loc.w1_bytes + loc.w2_bytes + loc.w3_bytes);
    std::vector<uint8_t> pl_buf(total);
    if (plane_store_->reader) {
        storage::ReadOp op{loc.fd, loc.offset, pl_buf.data(), total, -1};
        if (!plane_store_->reader->read_batch(std::span<const storage::ReadOp>(&op, 1))) {
            return false;
        }
    } else if (!pl_disk::pread_all(loc.fd, pl_buf.data(), total, static_cast<off_t>(loc.offset))) {
        return false;
    }

    const uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t FF = static_cast<uint32_t>(cfg_.moe_intermediate_size);
    c1.resize(static_cast<std::size_t>(FF) * (D / 2));
    s1.resize(static_cast<std::size_t>(FF) * (D / 32));
    c2.resize(static_cast<std::size_t>(D) * (FF / 2));
    s2.resize(static_cast<std::size_t>(D) * (FF / 32));
    c3.resize(static_cast<std::size_t>(FF) * (D / 2));
    s3.resize(static_cast<std::size_t>(FF) * (D / 32));

    const uint8_t* b2secs[3] = {
        b2_rec,
        b2_rec + b2_w1_bytes_,
        b2_rec + b2_w1_bytes_ + b2_w2_bytes_
    };
    const uint8_t* plsecs[3] = {
        pl_buf.data(),
        pl_buf.data() + loc.w1_bytes,
        pl_buf.data() + loc.w1_bytes + loc.w2_bytes
    };
    const uint32_t Ns[3] = {FF, D, FF};
    const uint32_t Ks[3] = {D, FF, D};
    uint8_t* codes[3] = {c1.data(), c2.data(), c3.data()};
    uint8_t* scales[3] = {s1.data(), s2.data(), s3.data()};

    return hv41pl::restore_expert(b2secs, plsecs, Ns, Ks, codes, scales, 0, false,
                                  &plane_store_->cb, plane_store_->tables.get()) == 0;
}

void DeepSeekV41Model::run_engram(int engram_idx, const ForwardState& state,
                                  const int32_t* token_ids, int seqlen, int start_pos,
                                  float* h, gpu::StreamKind stream) const {
    const auto& eng = engrams_[static_cast<std::size_t>(engram_idx)];
    const bool has_mmap = (eng.table_q_ptr != nullptr);
    if (!has_mmap && eng.table_q.empty()) return;

    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;

    // Exact DeepSeek-V4.1-Flash-1214 Engram path (zero-copy mmap + prime-bucketed XOR hashing).
    if (has_mmap && engram_meta_.loaded && eng.wkv.N == (hc + 1) * D && !eng.primes.empty()) {
        const int n_cols = eng.n_hash_cols;
        const int hd = cfg_.engram_head_dim;
        const int kb = hd / 32;
        const int in_dim = n_cols * hd;
        std::vector<float> emb_buf(static_cast<std::size_t>(seqlen) * in_dim, 0.0f);

        const int max_n = static_cast<int>(engram_meta_.max_ngram_size);
        const int32_t pad_c = static_cast<int32_t>(engram_meta_.pad_compressed_id);
        const int n_heads = static_cast<int>(engram_meta_.n_heads);

        for (int t = 0; t < seqlen; ++t) {
            const int pos = start_pos + t;
            uint64_t rolling = 0;
            for (int shift = 0; shift < max_n; ++shift) {
                const int p = pos - shift;
                int32_t ctok = pad_c;
                if (p >= 0) {
                    int32_t raw_tok = cfg_.engram_pad_token_id;
                    if (p >= start_pos && (p - start_pos) < seqlen) {
                        raw_tok = token_ids[p - start_pos];
                    } else if (p < static_cast<int>(state.engram_token_history.size())) {
                        raw_tok = state.engram_token_history[static_cast<std::size_t>(p)];
                    }
                    if (raw_tok >= 0 && static_cast<uint32_t>(raw_tok) < engram_meta_.vocab_size) {
                        ctok = engram_meta_.token_map[static_cast<std::size_t>(raw_tok)];
                    }
                }
                const int64_t prod = static_cast<int64_t>(ctok) *
                                     static_cast<int64_t>(eng.hash_multipliers[static_cast<std::size_t>(shift)]);
                if (shift == 0) {
                    rolling = static_cast<uint64_t>(prod);
                } else {
                    rolling ^= static_cast<uint64_t>(prod);
                    const int ng_idx = shift - 1;
                    for (int hh = 0; hh < n_heads; ++hh) {
                        const int col = ng_idx * n_heads + hh;
                        const int64_t prime = eng.primes[static_cast<std::size_t>(col)];
                        const int64_t off = eng.offsets[static_cast<std::size_t>(col)];
                        const int64_t rem = ((static_cast<int64_t>(rolling) % prime) + prime) % prime;
                        const int64_t row = rem + off;
                        const uint8_t* q_row = eng.table_q_ptr + static_cast<std::size_t>(row) * hd;
                        float* dst = emb_buf.data() + static_cast<std::size_t>(t) * in_dim +
                                     static_cast<std::size_t>(col) * hd;
                        if (eng.table_s_u8_ptr) {
                            const uint8_t* s_row = eng.table_s_u8_ptr + static_cast<std::size_t>(row) * kb;
                            for (int b = 0; b < kb; ++b) {
                                const float sc = hv41rq::E8M0_TABLE[s_row[b]];
                                for (int i = 0; i < 32; ++i) {
                                    dst[b * 32 + i] = hv41rq::E4M3_TABLE[q_row[b * 32 + i]] * sc;
                                }
                            }
                        } else {
                            for (int i = 0; i < hd; ++i) {
                                dst[i] = hv41rq::E4M3_TABLE[q_row[i]];
                            }
                        }
                    }
                }
            }
        }

        std::vector<float> kv(static_cast<std::size_t>(seqlen) * (hc + 1) * D);
        run_linear(eng.wkv, emb_buf.data(), seqlen, kv.data(), stream);

        const float eps = cfg_.norm_eps;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
        for (int t = 0; t < seqlen; ++t) {
            const float* kv_t = kv.data() + static_cast<std::size_t>(t) * (hc + 1) * D;
            const float* val = kv_t + static_cast<std::size_t>(hc) * D;
            for (int m = 0; m < hc; ++m) {
                float* hm = h + (static_cast<std::size_t>(t) * hc + m) * D;
                const float* km = kv_t + static_cast<std::size_t>(m) * D;
                const float* qw = eng.q_w.data() + static_cast<std::size_t>(m) * D;
                const float* kw = eng.k_w.data() + static_cast<std::size_t>(m) * D;
                float hh_sq = 0.0f, kk_sq = 0.0f, dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    hh_sq += hm[d] * hm[d];
                    kk_sq += km[d] * km[d];
                    dot += hm[d] * (qw[d] * kw[d]) * km[d];
                }
                const float rstd_h = 1.0f / std::sqrt(hh_sq / static_cast<float>(D) + eps);
                const float rstd_k = 1.0f / std::sqrt(kk_sq / static_cast<float>(D) + eps);
                const float scaled = dot * rstd_h * rstd_k * inv_sqrt_d;
                const float sroot = std::copysign(std::sqrt(std::max(std::abs(scaled), 1e-6f)), scaled);
                const float gate = 1.0f / (1.0f + std::exp(-sroot));
                for (int d = 0; d < D; ++d) {
                    hm[d] += gate * val[d];
                }
            }
        }
        return;
    }

    // Legacy synthetic/tiny Engram path.
    if (eng.table_q.empty()) return;
    const int emb_dim = eng.emb_dim;
    const int kb = emb_dim / 32;
    std::vector<float> emb_buf(static_cast<std::size_t>(seqlen) * emb_dim, 0.0f);

    for (int t = 0; t < seqlen; ++t) {
        const int pos = start_pos + t;
        uint64_t hval = 0;
        const int max_n = cfg_.engram_max_ngram_size;
        for (int n = 0; n < max_n; ++n) {
            const int p = pos - n;
            int32_t tok = cfg_.engram_pad_token_id;
            if (p >= 0) {
                if (p >= start_pos && (p - start_pos) < seqlen) {
                    tok = token_ids[p - start_pos];
                } else if (p < static_cast<int>(state.engram_token_history.size())) {
                    tok = state.engram_token_history[static_cast<std::size_t>(p)];
                }
            }
            hval ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) *
                    eng.hash_multipliers[static_cast<std::size_t>(n)];
        }
        const int row = static_cast<int>(hval % static_cast<uint64_t>(eng.num_embeddings));
        const uint8_t* q_row = eng.table_q.data() + static_cast<std::size_t>(row) * emb_dim;
        const float* s_row = eng.table_s.data() + static_cast<std::size_t>(row) * kb;
        float* dst = emb_buf.data() + static_cast<std::size_t>(t) * emb_dim;
        for (int b = 0; b < kb; ++b) {
            const float sc = s_row[b];
            for (int i = 0; i < 32; ++i) {
                dst[b * 32 + i] = hv41rq::E4M3_TABLE[q_row[b * 32 + i]] * sc;
            }
        }
    }

    std::vector<float> kv(static_cast<std::size_t>(seqlen) * 2 * D);
    run_linear(eng.wkv, emb_buf.data(), seqlen, kv.data(), stream);

    std::vector<float> key(static_cast<std::size_t>(seqlen) * D);
    std::vector<float> val(static_cast<std::size_t>(seqlen) * D);
    for (int t = 0; t < seqlen; ++t) {
        std::memcpy(key.data() + static_cast<std::size_t>(t) * D,
                    kv.data() + static_cast<std::size_t>(t) * 2 * D,
                    static_cast<std::size_t>(D) * sizeof(float));
        std::memcpy(val.data() + static_cast<std::size_t>(t) * D,
                    kv.data() + static_cast<std::size_t>(t) * 2 * D + D,
                    static_cast<std::size_t>(D) * sizeof(float));
    }
    backend_->engram_fuse(h, key.data(), val.data(), eng.q_w.data(), eng.k_w.data(),
                          seqlen, cfg_.hc_mult, D, cfg_.norm_eps, stream);
}

void DeepSeekV41Model::run_hc_pre(const std::vector<float>& mix_w,
                                  const std::vector<float>& scale,
                                  const std::vector<float>& base,
                                  const float* h, int N_tok,
                                  std::vector<float>& pre_out,
                                  std::vector<float>& post_out,
                                  std::vector<float>& comb_out,
                                  std::vector<float>& h_in,
                                  gpu::StreamKind stream) const {
    const int hc = cfg_.hc_mult;
    const int D = cfg_.hidden_size;
    const int mix_rows = 2 * hc + hc * hc;

    std::vector<float> mixes(static_cast<std::size_t>(N_tok) * mix_rows);
    if (cfg_.v41_1214_exact) {
        // Exact DeepSeek-V4.1-Flash-1214 Block.hc_mixes: normalize flattened [hc*D] per token by rsqrt.
        const int flat_d = hc * D;
        std::vector<float> h_norm(static_cast<std::size_t>(N_tok) * flat_d);
        for (int t = 0; t < N_tok; ++t) {
            const float* src = h + static_cast<std::size_t>(t) * flat_d;
            float* dst = h_norm.data() + static_cast<std::size_t>(t) * flat_d;
            double ss = 0.0;
            for (int i = 0; i < flat_d; ++i) ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
            const float rsqrt = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(flat_d)) + cfg_.norm_eps);
            for (int i = 0; i < flat_d; ++i) dst[i] = src[i] * rsqrt;
        }
        backend_->linear_f32(h_norm.data(), mix_w.data(), N_tok, mix_rows, flat_d, mixes.data(), stream);
    } else {
        backend_->linear_f32(h, mix_w.data(), N_tok, mix_rows, hc * D, mixes.data(), stream);
    }

    pre_out.resize(static_cast<std::size_t>(N_tok) * hc);
    post_out.resize(static_cast<std::size_t>(N_tok) * hc);
    comb_out.resize(static_cast<std::size_t>(N_tok) * hc * hc);
    backend_->hc_split_sinkhorn(mixes.data(), scale.data(), base.data(),
                                N_tok, hc, cfg_.hc_sinkhorn_iters, cfg_.hc_eps,
                                pre_out.data(), post_out.data(), comb_out.data(), stream);

    h_in.assign(static_cast<std::size_t>(N_tok) * D, 0.0f);
    for (int t = 0; t < N_tok; ++t) {
        for (int m = 0; m < hc; ++m) {
            const float w = pre_out[static_cast<std::size_t>(t) * hc + m];
            const float* hm = h + (static_cast<std::size_t>(t) * hc + m) * D;
            float* dst = h_in.data() + static_cast<std::size_t>(t) * D;
            for (int d = 0; d < D; ++d) {
                dst[d] += w * hm[d];
            }
        }
    }
}

void DeepSeekV41Model::apply_hc_post(const float* comb, const float* post,
                                     const float* sub_out, float* h,
                                     int N_tok, int hc_mult, int D) {
    std::vector<float> h_new(static_cast<std::size_t>(hc_mult) * D);
    for (int t = 0; t < N_tok; ++t) {
        const float* ct = comb + static_cast<std::size_t>(t) * hc_mult * hc_mult;
        const float* pt = post + static_cast<std::size_t>(t) * hc_mult;
        const float* st = sub_out + static_cast<std::size_t>(t) * D;
        float* ht = h + static_cast<std::size_t>(t) * hc_mult * D;

        for (int m = 0; m < hc_mult; ++m) {
            float* dst = h_new.data() + static_cast<std::size_t>(m) * D;
            const float pm = pt[m];
            for (int d = 0; d < D; ++d) {
                dst[d] = pm * st[d];
            }
            for (int k = 0; k < hc_mult; ++k) {
                const float cmk = ct[m * hc_mult + k];
                const float* hk = ht + static_cast<std::size_t>(k) * D;
                for (int d = 0; d < D; ++d) {
                    dst[d] += cmk * hk[d];
                }
            }
        }
        std::memcpy(ht, h_new.data(), static_cast<std::size_t>(hc_mult) * D * sizeof(float));
    }
}

void DeepSeekV41Model::forward_tokens(ForwardState& state,
                                      const int32_t* token_ids,
                                      int seqlen,
                                      int start_pos,
                                      ExecMode mode,
                                      gpu::StreamKind stream,
                                      std::vector<float>& out_logits,
                                      std::vector<float>* out_main_hidden) {
    if (state.layers.empty()) {
        state.init(cfg_);
    }
    if (static_cast<int>(state.engram_token_history.size()) < start_pos + seqlen) {
        state.engram_token_history.resize(static_cast<std::size_t>(start_pos + seqlen),
                                          cfg_.engram_pad_token_id);
    }
    for (int t = 0; t < seqlen; ++t) {
        state.engram_token_history[static_cast<std::size_t>(start_pos + t)] = token_ids[t];
    }

    const int D = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate_size;
    const int hc = cfg_.hc_mult;
    const int H = cfg_.n_heads;
    const int HD = cfg_.head_dim;
    const int RD = cfg_.qk_rope_head_dim;
    const int half_rd = RD / 2;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> h(static_cast<std::size_t>(seqlen) * hc * D);
    for (int t = 0; t < seqlen; ++t) {
        const float* emb = embed_weight_.data() + static_cast<std::size_t>(token_ids[t]) * D;
        for (int m = 0; m < hc; ++m) {
            std::memcpy(h.data() + (static_cast<std::size_t>(t) * hc + m) * D,
                        emb, static_cast<std::size_t>(D) * sizeof(float));
        }
    }

    const int n_tgt = static_cast<int>(cfg_.dspark_target_layer_ids.size());
    if (out_main_hidden) {
        out_main_hidden->assign(static_cast<std::size_t>(seqlen) * std::max(1, n_tgt) * D, 0.0f);
    }

    std::vector<float> pre_out, post_out, comb_out, h_in;
    std::vector<float> norm_buf(static_cast<std::size_t>(seqlen) * D);
    std::vector<float> q_a(static_cast<std::size_t>(seqlen) * cfg_.q_lora_rank);
    std::vector<float> q(static_cast<std::size_t>(seqlen) * H * HD);
    std::vector<float> kv_new(static_cast<std::size_t>(seqlen) * HD);
    std::vector<float> attn_out(static_cast<std::size_t>(seqlen) * H * HD);
    std::vector<float> o_lora(static_cast<std::size_t>(seqlen) * cfg_.o_lora_rank);
    std::vector<float> sub_out(static_cast<std::size_t>(seqlen) * D);
    struct ExactRestoreSlot {
        std::vector<uint8_t> pl_buf;
        std::vector<uint8_t> c1, s1, c2, s2, c3, s3;
        std::vector<float> x;
        std::vector<float> rw;
        std::vector<int> toks;
    };
    std::vector<ExactRestoreSlot> exact_pool;

    // For DeepSeek-V4.1-Flash-1214 staggered HC pre_mix (initialized to one-hot [1, 0, ...]).
    std::vector<float> cur_pre_mix(static_cast<std::size_t>(seqlen) * hc, 0.0f);
    for (int t = 0; t < seqlen; ++t) {
        cur_pre_mix[static_cast<std::size_t>(t) * hc] = 1.0f;
    }
    auto collapse_hc = [&](const float* h_in_ptr, const float* pm_ptr, std::vector<float>& out_d) {
        out_d.assign(static_cast<std::size_t>(seqlen) * D, 0.0f);
        for (int t = 0; t < seqlen; ++t) {
            float* dst = out_d.data() + static_cast<std::size_t>(t) * D;
            for (int m = 0; m < hc; ++m) {
                const float w = pm_ptr[static_cast<std::size_t>(t) * hc + m];
                const float* hm = h_in_ptr + (static_cast<std::size_t>(t) * hc + m) * D;
                for (int d = 0; d < D; ++d) dst[d] += w * hm[d];
            }
        }
    };
    auto apply_hc_post_1214 = [&](const float* comb, const float* post, const float* sub, float* h_ptr) {
        // y[out] = post[out] * sub + sum_{in} comb[in * hc + out] * residual[in]
        std::vector<float> h_new(static_cast<std::size_t>(hc) * D);
        for (int t = 0; t < seqlen; ++t) {
            const float* ct = comb + static_cast<std::size_t>(t) * hc * hc;
            const float* pt = post + static_cast<std::size_t>(t) * hc;
            const float* st = sub + static_cast<std::size_t>(t) * D;
            float* ht = h_ptr + static_cast<std::size_t>(t) * hc * D;
            for (int out_m = 0; out_m < hc; ++out_m) {
                float* dst = h_new.data() + static_cast<std::size_t>(out_m) * D;
                const float pm = pt[out_m];
                for (int d = 0; d < D; ++d) dst[d] = pm * st[d];
                for (int in_k = 0; in_k < hc; ++in_k) {
                    const float c_in_out = ct[in_k * hc + out_m];
                    const float* hk = ht + static_cast<std::size_t>(in_k) * D;
                    for (int d = 0; d < D; ++d) dst[d] += c_in_out * hk[d];
                }
            }
            std::memcpy(ht, h_new.data(), static_cast<std::size_t>(hc) * D * sizeof(float));
        }
    };

    const bool do_prof = (std::getenv("PROMETHEVS_PROFILE") != nullptr);
    using clk = std::chrono::steady_clock;
    const auto t_fwd0 = clk::now();
    double ms_engram = 0, ms_hc = 0, ms_attn = 0, ms_gate = 0, ms_io = 0, ms_exp = 0, ms_shared = 0, ms_head = 0;
    int active_kv_src = -1;

#ifdef __linux__
    // Upfront asynchronous NVMe readahead for ALL Engram layers before Layer 0 starts!
    if (engram_meta_.loaded && !engrams_.empty()) {
        const int max_n = static_cast<int>(engram_meta_.max_ngram_size);
        const int32_t pad_c = static_cast<int32_t>(engram_meta_.pad_compressed_id);
        const int n_heads = static_cast<int>(engram_meta_.n_heads);
        const int hd = cfg_.engram_head_dim;
        const int kb = hd / 32;
        for (const auto& eng : engrams_) {
            if (!eng.table_q_ptr || eng.primes.empty()) continue;
            for (int t = 0; t < seqlen; ++t) {
                const int pos = start_pos + t;
                uint64_t rolling = 0;
                for (int shift = 0; shift < max_n; ++shift) {
                    const int p = pos - shift;
                    int32_t ctok = pad_c;
                    if (p >= 0) {
                        int32_t raw_tok = cfg_.engram_pad_token_id;
                        if (p >= start_pos && (p - start_pos) < seqlen) {
                            raw_tok = token_ids[p - start_pos];
                        } else if (p < static_cast<int>(state.engram_token_history.size())) {
                            raw_tok = state.engram_token_history[static_cast<std::size_t>(p)];
                        }
                        if (raw_tok >= 0 && static_cast<uint32_t>(raw_tok) < engram_meta_.vocab_size) {
                            ctok = engram_meta_.token_map[static_cast<std::size_t>(raw_tok)];
                        }
                    }
                    const int64_t prod = static_cast<int64_t>(ctok) *
                                         static_cast<int64_t>(eng.hash_multipliers[static_cast<std::size_t>(shift)]);
                    if (shift == 0) {
                        rolling = static_cast<uint64_t>(prod);
                    } else {
                        rolling ^= static_cast<uint64_t>(prod);
                        const int ng_idx = shift - 1;
                        for (int hh = 0; hh < n_heads; ++hh) {
                            const int col = ng_idx * n_heads + hh;
                            const int64_t prime = eng.primes[static_cast<std::size_t>(col)];
                            const int64_t off = eng.offsets[static_cast<std::size_t>(col)];
                            const int64_t rem = ((static_cast<int64_t>(rolling) % prime) + prime) % prime;
                            const int64_t row = rem + off;
                            const uintptr_t qa = reinterpret_cast<uintptr_t>(eng.table_q_ptr + static_cast<std::size_t>(row) * hd);
                            const uintptr_t qp = qa & ~uintptr_t(4095);
                            (void)::madvise(reinterpret_cast<void*>(qp), static_cast<std::size_t>((qa - qp) + hd), MADV_WILLNEED);
                            if (eng.table_s_u8_ptr) {
                                const uintptr_t sa = reinterpret_cast<uintptr_t>(eng.table_s_u8_ptr + static_cast<std::size_t>(row) * kb);
                                const uintptr_t sp = sa & ~uintptr_t(4095);
                                (void)::madvise(reinterpret_cast<void*>(sp), static_cast<std::size_t>((sa - sp) + kb), MADV_WILLNEED);
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto tl0 = clk::now();
        auto eng_it = engram_layer_map_.find(l);
        if (eng_it != engram_layer_map_.end()) {
            run_engram(eng_it->second, state, token_ids, seqlen, start_pos, h.data(), stream);
        }
        const auto tl1 = clk::now();
        ms_engram += std::chrono::duration<double, std::milli>(tl1 - tl0).count();

        if (out_main_hidden) {
            auto tgt_it = std::find(cfg_.dspark_target_layer_ids.begin(),
                                    cfg_.dspark_target_layer_ids.end(), l);
            if (tgt_it != cfg_.dspark_target_layer_ids.end()) {
                const int ti = static_cast<int>(tgt_it - cfg_.dspark_target_layer_ids.begin());
                const float inv_hc = 1.0f / static_cast<float>(hc);
                for (int t = 0; t < seqlen; ++t) {
                    float* dst = out_main_hidden->data() +
                                 (static_cast<std::size_t>(t) * n_tgt + ti) * D;
                    for (int d = 0; d < D; ++d) {
                        float sum = 0.0f;
                        for (int m = 0; m < hc; ++m) {
                            sum += h[(static_cast<std::size_t>(t) * hc + m) * D + d];
                        }
                        dst[d] = sum * inv_hc;
                    }
                }
            }
        }

        const auto& lw = layers_[static_cast<std::size_t>(l)];
        auto& lk = state.layers[static_cast<std::size_t>(l)];

        const auto ta0 = clk::now();
        run_hc_pre(lw.attn_hc_mix, lw.attn_hc_scale, lw.attn_hc_base,
                   h.data(), seqlen, pre_out, post_out, comb_out, h_in, stream);
        if (cfg_.v41_1214_exact) {
            collapse_hc(h.data(), cur_pre_mix.data(), h_in);
        }
        const auto ta1 = clk::now();
        ms_hc += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

        const int cr = (l < static_cast<int>(cfg_.compress_ratios.size())) ? cfg_.compress_ratios[l] : 0;
        const float* cos_tbl = (cr > 0) ? comp_rope_cos_.data() : rope_cos_.data();
        const float* sin_tbl = (cr > 0) ? comp_rope_sin_.data() : rope_sin_.data();
        const float* cos_pos = cos_tbl + static_cast<std::size_t>(start_pos) * half_rd;
        const float* sin_pos = sin_tbl + static_cast<std::size_t>(start_pos) * half_rd;

        const bool need_comp_norm = (cfg_.v41_1214_exact && cr > 0 && lw.has_compressor && !lw.comp_proj.empty());
        bool q_on_gpu = false;
        if (cfg_.v41_1214_exact && !lw.wq_a.w_q.empty() && !lw.wq_b.w_q.empty() &&
            !lw.wkv.w_q.empty() && !lw.wo_a.w_q.empty() && !lw.wo_b.w_q.empty()) {
            q_on_gpu = backend_->attn_qkv_rope_1214_fp8(
                h_in.data(), lw.attn_norm.data(),
                lw.wq_a.w_q.data(), lw.wq_a.w_s.data(), cfg_.q_lora_rank,
                lw.q_norm.data(),
                lw.wq_b.w_q.data(), lw.wq_b.w_s.data(), H, HD,
                lw.wkv.w_q.data(), lw.wkv.w_s.data(),
                lw.kv_norm.empty() ? nullptr : lw.kv_norm.data(),
                cos_pos, sin_pos, RD,
                seqlen, D, cfg_.norm_eps,
                kv_new.data(), need_comp_norm ? norm_buf.data() : nullptr, stream);
        }

        if (q_on_gpu) {
            for (int t = 0; t < seqlen; ++t) {
                const int slot = (start_pos + t) % cfg_.window_size;
                std::memcpy(lk.window_kv.data() + static_cast<std::size_t>(slot) * HD,
                            kv_new.data() + static_cast<std::size_t>(t) * HD,
                            static_cast<std::size_t>(HD) * sizeof(float));
            }
        } else {
            backend_->rmsnorm(h_in.data(), lw.attn_norm.data(), seqlen, D, cfg_.norm_eps, norm_buf.data(), stream);

            run_linear(lw.wq_a, norm_buf.data(), seqlen, q_a.data(), stream);
            backend_->rmsnorm(q_a.data(), lw.q_norm.data(), seqlen, cfg_.q_lora_rank, cfg_.norm_eps, q_a.data(), stream);
            run_linear(lw.wq_b, q_a.data(), seqlen, q.data(), stream);

            if (cfg_.v41_1214_exact) {
                apply_rope_interleaved_tail(q.data(), cos_pos, sin_pos, seqlen, H, RD, HD, false);
            } else {
                backend_->yarn_rope(q.data(), cos_pos, sin_pos, 1, seqlen, H, RD, HD, false, stream);
            }

            run_linear(lw.wkv, norm_buf.data(), seqlen, kv_new.data(), stream);
            if (!lw.kv_norm.empty()) {
                backend_->rmsnorm(kv_new.data(), lw.kv_norm.data(), seqlen, HD, cfg_.norm_eps, kv_new.data(), stream);
            }
            if (cfg_.v41_1214_exact) {
                apply_rope_interleaved_tail(kv_new.data(), cos_pos, sin_pos, seqlen, 1, RD, HD, false);
            } else {
                backend_->yarn_rope(kv_new.data(), cos_pos, sin_pos, 1, seqlen, 1, RD, HD, false, stream);
            }

            std::vector<uint8_t> kv_q(static_cast<std::size_t>(seqlen) * HD);
            std::vector<float> kv_s(static_cast<std::size_t>(seqlen) * (HD / 32));
            backend_->act_quant_fp8(kv_new.data(), seqlen, HD, kv_q.data(), kv_s.data());
            for (int t = 0; t < seqlen; ++t) {
                const int slot = (start_pos + t) % cfg_.window_size;
                float* dst = lk.window_kv.data() + static_cast<std::size_t>(slot) * HD;
                const uint8_t* q_row = kv_q.data() + static_cast<std::size_t>(t) * HD;
                const float* s_row = kv_s.data() + static_cast<std::size_t>(t) * (HD / 32);
                for (int b = 0; b < HD / 32; ++b) {
                    const float sc = s_row[b];
                    for (int i = 0; i < 32; ++i) {
                        dst[b * 32 + i] = hv41rq::E4M3_TABLE[q_row[b * 32 + i]] * sc;
                    }
                }
            }
        }

        const int S_win = cfg_.window_size;
        if (cfg_.v41_1214_exact && cr > 0) {
            if (lw.has_compressor && !lw.comp_proj.empty()) {
                active_kv_src = l;
                std::vector<float> c_kv(static_cast<std::size_t>(seqlen) * HD);
                run_linear(lw.comp_proj, norm_buf.data(), seqlen, c_kv.data(), stream);
                if (cr == 1) {
                    if (!lw.comp_norm.empty()) {
                        backend_->rmsnorm(c_kv.data(), lw.comp_norm.data(), seqlen, HD,
                                          cfg_.norm_eps, c_kv.data(), stream);
                    }
                    apply_rope_interleaved_tail(c_kv.data(),
                                                cos_tbl + static_cast<std::size_t>(start_pos) * half_rd,
                                                sin_tbl + static_cast<std::size_t>(start_pos) * half_rd,
                                                seqlen, 1, RD, HD, false);
                    backend_->fp4_act_quant_inplace(c_kv.data(), seqlen, HD, 16, true);
                    for (int t = 0; t < seqlen; ++t) {
                        const int g_idx = start_pos + t;
                        if ((g_idx + 1) * HD <= static_cast<int>(lk.comp_kv.size())) {
                            std::memcpy(lk.comp_kv.data() + static_cast<std::size_t>(g_idx) * HD,
                                        c_kv.data() + static_cast<std::size_t>(t) * HD,
                                        static_cast<std::size_t>(HD) * sizeof(float));
                        }
                    }
                    lk.comp_len = start_pos + seqlen;
                } else {
                    std::vector<float> c_sc(static_cast<std::size_t>(seqlen) * HD, 0.0f);
                    if (!lw.comp_wgate.empty()) {
                        run_linear(lw.comp_wgate, norm_buf.data(), seqlen, c_sc.data(), stream);
                    }
                    std::vector<float> pooled(static_cast<std::size_t>(HD));
                    for (int t = 0; t < seqlen; ++t) {
                        const int pos = start_pos + t;
                        const int slot = pos % cr;
                        std::memcpy(lk.comp_kv_state.data() + static_cast<std::size_t>(slot) * HD,
                                    c_kv.data() + static_cast<std::size_t>(t) * HD,
                                    static_cast<std::size_t>(HD) * sizeof(float));
                        std::memcpy(lk.comp_score_state.data() + static_cast<std::size_t>(slot) * HD,
                                    c_sc.data() + static_cast<std::size_t>(t) * HD,
                                    static_cast<std::size_t>(HD) * sizeof(float));
                        if ((pos + 1) % cr == 0) {
                            for (int d = 0; d < HD; ++d) {
                                float smax = -std::numeric_limits<float>::infinity();
                                for (int s = 0; s < cr; ++s) {
                                    smax = std::max(smax, lk.comp_score_state[static_cast<std::size_t>(s) * HD + d]);
                                }
                                float ssum = 0.0f;
                                float val = 0.0f;
                                for (int s = 0; s < cr; ++s) {
                                    const float w = std::exp(lk.comp_score_state[static_cast<std::size_t>(s) * HD + d] - smax);
                                    ssum += w;
                                    val += w * lk.comp_kv_state[static_cast<std::size_t>(s) * HD + d];
                                }
                                pooled[static_cast<std::size_t>(d)] = (ssum > 0.0f) ? (val / ssum) : 0.0f;
                            }
                            if (!lw.comp_norm.empty()) {
                                backend_->rmsnorm(pooled.data(), lw.comp_norm.data(), 1, HD,
                                                  cfg_.norm_eps, pooled.data(), stream);
                            }
                            const int rope_pos = pos + 1 - cr;
                            apply_rope_interleaved_tail(pooled.data(),
                                                        cos_tbl + static_cast<std::size_t>(rope_pos) * half_rd,
                                                        sin_tbl + static_cast<std::size_t>(rope_pos) * half_rd,
                                                        1, 1, RD, HD, false);
                            backend_->fp4_act_quant_inplace(pooled.data(), 1, HD, 16, true);
                            const int g_idx = pos / cr;
                            if ((g_idx + 1) * HD <= static_cast<int>(lk.comp_kv.size())) {
                                std::memcpy(lk.comp_kv.data() + static_cast<std::size_t>(g_idx) * HD,
                                            pooled.data(),
                                            static_cast<std::size_t>(HD) * sizeof(float));
                            }
                            lk.comp_len = g_idx + 1;
                        }
                    }
                }
            }

            const int compress_len = (active_kv_src >= 0) ? ((start_pos + seqlen) / cr) : 0;
            const int comp_topk = std::min(cfg_.index_topk > 0 ? cfg_.index_topk : compress_len, compress_len);
            const int total_topk = S_win + comp_topk;
            std::vector<int32_t> topk_idxs(static_cast<std::size_t>(seqlen) * total_topk, -1);

            for (int t = 0; t < seqlen; ++t) {
                const int cur_pos = start_pos + t;
                const int first_valid = std::max(0, cur_pos - S_win + 1);
                const int w_cnt = std::min(S_win, cur_pos - first_valid + 1);
                int32_t* row_idx = topk_idxs.data() + static_cast<std::size_t>(t) * total_topk;
                for (int j = 0; j < w_cnt; ++j) {
                    row_idx[j] = (cur_pos - j) % S_win;
                }
                const int c_avail = (cur_pos + 1) / cr;
                const int c_cnt = std::min(comp_topk, c_avail);
                const int c_start = std::max(0, c_avail - c_cnt);
                for (int j = 0; j < c_cnt; ++j) {
                    row_idx[S_win + j] = S_win + c_start + j;
                }
            }

            bool out_done = false;
            const int G = cfg_.o_groups;
            const int in_g = (cfg_.n_heads / G) * cfg_.head_dim;
            const int out_g = lw.wo_a.N / G;
            if (compress_len > 0 && active_kv_src >= 0) {
                const auto& src_lk = state.layers[static_cast<std::size_t>(active_kv_src)];
                const int S_total = S_win + compress_len;
                std::vector<float> kv_cat(static_cast<std::size_t>(S_total) * HD);
                std::memcpy(kv_cat.data(), lk.window_kv.data(),
                            static_cast<std::size_t>(S_win) * HD * sizeof(float));
                std::memcpy(kv_cat.data() + static_cast<std::size_t>(S_win) * HD,
                            src_lk.comp_kv.data(),
                            static_cast<std::size_t>(compress_len) * HD * sizeof(float));
                if (q_on_gpu) {
                    out_done = backend_->sparse_attn_rope_out_proj_1214_fp8(
                        kv_cat.data(), lw.attn_sink.empty() ? nullptr : lw.attn_sink.data(),
                        topk_idxs.data(), seqlen, H, HD, S_total, total_topk, softmax_scale,
                        cos_pos, sin_pos, RD, G, out_g, in_g, D,
                        lw.wo_a.w_q.data(), lw.wo_a.w_s.data(),
                        lw.wo_b.w_q.data(), lw.wo_b.w_s.data(), sub_out.data(), stream);
                }
                if (!out_done) {
                    backend_->sparse_attn(q.data(), kv_cat.data(),
                                          lw.attn_sink.empty() ? nullptr : lw.attn_sink.data(),
                                          topk_idxs.data(), 1, seqlen, H, HD, S_total, total_topk,
                                          softmax_scale, attn_out.data(), stream);
                }
            } else {
                if (q_on_gpu) {
                    out_done = backend_->sparse_attn_rope_out_proj_1214_fp8(
                        lk.window_kv.data(), lw.attn_sink.empty() ? nullptr : lw.attn_sink.data(),
                        topk_idxs.data(), seqlen, H, HD, S_win, total_topk, softmax_scale,
                        cos_pos, sin_pos, RD, G, out_g, in_g, D,
                        lw.wo_a.w_q.data(), lw.wo_a.w_s.data(),
                        lw.wo_b.w_q.data(), lw.wo_b.w_s.data(), sub_out.data(), stream);
                }
                if (!out_done) {
                    backend_->sparse_attn(q.data(), lk.window_kv.data(),
                                          lw.attn_sink.empty() ? nullptr : lw.attn_sink.data(),
                                          topk_idxs.data(), 1, seqlen, H, HD, S_win, total_topk,
                                          softmax_scale, attn_out.data(), stream);
                }
            }
            if (!out_done) {
                apply_rope_interleaved_tail(attn_out.data(), cos_pos, sin_pos, seqlen, H, RD, HD, true);
                if (!lw.wo_a.w_q.empty() && !lw.wo_b.w_q.empty()) {
                    backend_->attn_out_proj_fp8(attn_out.data(), seqlen, G, out_g, in_g, D,
                                                lw.wo_a.w_q.data(), lw.wo_a.w_s.data(),
                                                lw.wo_b.w_q.data(), lw.wo_b.w_s.data(),
                                                sub_out.data(), stream);
                } else {
                    o_lora.resize(static_cast<std::size_t>(seqlen) * static_cast<std::size_t>(lw.wo_a.N));
                    run_grouped_wo_a(lw.wo_a, attn_out.data(), seqlen, o_lora.data(), stream);
                    run_linear(lw.wo_b, o_lora.data(), seqlen, sub_out.data(), stream);
                }
            }
        } else {
            if (cr > 0) {
                for (int t = 0; t < seqlen; ++t) {
                    const float* src = kv_new.data() + static_cast<std::size_t>(t) * HD;
                    for (int d = 0; d < HD; ++d) {
                        lk.comp_kv_state[static_cast<std::size_t>(d)] += src[d];
                    }
                    ++lk.comp_partial_count;
                    if (lk.comp_partial_count == cr) {
                        const float inv_cr = 1.0f / static_cast<float>(cr);
                        for (int d = 0; d < HD; ++d) {
                            lk.comp_kv_state[static_cast<std::size_t>(d)] *= inv_cr;
                        }
                        backend_->fp4_act_quant_inplace(lk.comp_kv_state.data(), 1, HD, 16, true);
                        if (lk.comp_len * HD < static_cast<int>(lk.comp_kv.size())) {
                            std::memcpy(lk.comp_kv.data() + static_cast<std::size_t>(lk.comp_len) * HD,
                                        lk.comp_kv_state.data(),
                                        static_cast<std::size_t>(HD) * sizeof(float));
                            ++lk.comp_len;
                        }
                        std::fill(lk.comp_kv_state.begin(), lk.comp_kv_state.end(), 0.0f);
                        lk.comp_partial_count = 0;
                    }
                }
            }

            const int topk = std::min(cfg_.window_size, cfg_.index_topk > 0 ? cfg_.index_topk : cfg_.window_size);
            std::vector<int32_t> topk_idxs(static_cast<std::size_t>(seqlen) * topk, -1);

            for (int t = 0; t < seqlen; ++t) {
                const int cur_pos = start_pos + t;
                const int first_valid = std::max(0, cur_pos - cfg_.window_size + 1);
                const int count = std::min(topk, cur_pos - first_valid + 1);
                for (int j = 0; j < count; ++j) {
                    const int p = cur_pos - j;
                    topk_idxs[static_cast<std::size_t>(t) * topk + j] = p % S_win;
                }
            }

            bool out_done = false;
            const int G = cfg_.o_groups;
            const int in_g = (cfg_.n_heads / G) * cfg_.head_dim;
            const int out_g = lw.wo_a.N / G;
            if (q_on_gpu) {
                out_done = backend_->sparse_attn_rope_out_proj_1214_fp8(
                    lk.window_kv.data(), lw.attn_sink.empty() ? nullptr : lw.attn_sink.data(),
                    topk_idxs.data(), seqlen, H, HD, S_win, topk, softmax_scale,
                    cos_pos, sin_pos, RD, G, out_g, in_g, D,
                    lw.wo_a.w_q.data(), lw.wo_a.w_s.data(),
                    lw.wo_b.w_q.data(), lw.wo_b.w_s.data(), sub_out.data(), stream);
            }
            if (!out_done) {
                backend_->sparse_attn(q.data(), lk.window_kv.data(),
                                      lw.attn_sink.empty() ? nullptr : lw.attn_sink.data(),
                                      topk_idxs.data(), 1, seqlen, H, HD, S_win, topk,
                                      softmax_scale, attn_out.data(), stream);
                if (cfg_.v41_1214_exact) {
                    apply_rope_interleaved_tail(attn_out.data(), cos_pos, sin_pos, seqlen, H, RD, HD, true);
                } else {
                    backend_->yarn_rope(attn_out.data(), cos_pos, sin_pos, 1, seqlen, H, RD, HD, true, stream);
                }
                if (!lw.wo_a.w_q.empty() && !lw.wo_b.w_q.empty()) {
                    backend_->attn_out_proj_fp8(attn_out.data(), seqlen, G, out_g, in_g, D,
                                                lw.wo_a.w_q.data(), lw.wo_a.w_s.data(),
                                                lw.wo_b.w_q.data(), lw.wo_b.w_s.data(),
                                                sub_out.data(), stream);
                } else {
                    o_lora.resize(static_cast<std::size_t>(seqlen) * static_cast<std::size_t>(lw.wo_a.N));
                    run_grouped_wo_a(lw.wo_a, attn_out.data(), seqlen, o_lora.data(), stream);
                    run_linear(lw.wo_b, o_lora.data(), seqlen, sub_out.data(), stream);
                }
            }
        }

        std::vector<float> attn_pre_saved;
        if (cfg_.v41_1214_exact) {
            attn_pre_saved = pre_out;
            apply_hc_post_1214(comb_out.data(), post_out.data(), sub_out.data(), h.data());
        } else {
            apply_hc_post(comb_out.data(), post_out.data(), sub_out.data(), h.data(), seqlen, hc, D);
        }
        const auto ta2 = clk::now();
        ms_attn += std::chrono::duration<double, std::milli>(ta2 - ta1).count();

        run_hc_pre(lw.ffn_hc_mix, lw.ffn_hc_scale, lw.ffn_hc_base,
                   h.data(), seqlen, pre_out, post_out, comb_out, h_in, stream);
        if (cfg_.v41_1214_exact) {
            collapse_hc(h.data(), attn_pre_saved.data(), h_in);
        }

        backend_->rmsnorm(h_in.data(), lw.ffn_norm.data(), seqlen, D, cfg_.norm_eps, norm_buf.data(), stream);

        const int E = cfg_.n_routed_experts;
        const int K_act = cfg_.n_activated_experts;
        std::vector<float> router_logits(static_cast<std::size_t>(seqlen) * E);
        backend_->linear_f32(norm_buf.data(), lw.gate_w.data(), seqlen, E, D, router_logits.data(), stream);

        std::vector<float> route_w(static_cast<std::size_t>(seqlen) * K_act);
        std::vector<int32_t> route_idx(static_cast<std::size_t>(seqlen) * K_act);
        backend_->moe_gate_topk(router_logits.data(),
                                lw.gate_bias.empty() ? nullptr : lw.gate_bias.data(),
                                seqlen, E, K_act, cfg_.route_scale,
                                route_w.data(), route_idx.data(), stream);
        const auto tg1 = clk::now();
        ms_gate += std::chrono::duration<double, std::milli>(tg1 - ta2).count();

        if (mode == ExecMode::Cheap && seqlen == 1 && l + 1 < cfg_.n_layers && cache_ != nullptr) {
            const auto& next_lw = layers_[static_cast<std::size_t>(l + 1)];
            if (!next_lw.gate_w.empty() &&
                static_cast<int>(next_lw.gate_w.size()) == E * D &&
                K_act > 0 && K_act <= E) {
                const float* x = norm_buf.data();
                const float* gw = next_lw.gate_w.data();
                const float* gb = next_lw.gate_bias.empty() ? nullptr : next_lw.gate_bias.data();
                std::vector<float> next_scores(static_cast<std::size_t>(E));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (E >= 64)
#endif
                for (int e = 0; e < E; ++e) {
                    const float* w_row = gw + static_cast<std::size_t>(e) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += x[d] * w_row[d];
                    }
                    const float sp = (dot > 20.0f) ? dot : std::log1pf(std::exp(dot));
                    next_scores[static_cast<std::size_t>(e)] =
                        std::sqrt(std::max(sp, 0.0f)) + (gb ? gb[e] : 0.0f);
                }
                std::vector<int> order(static_cast<std::size_t>(E));
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + K_act, order.end(),
                                  [&](int a, int b) {
                                      const float sa = next_scores[static_cast<std::size_t>(a)];
                                      const float sb = next_scores[static_cast<std::size_t>(b)];
                                      if (sa != sb) return sa > sb;
                                      return a < b;
                                  });
                std::vector<uint16_t> next_eids;
                next_eids.reserve(static_cast<std::size_t>(K_act));
                for (int k = 0; k < K_act; ++k) {
                    next_eids.push_back(static_cast<uint16_t>(order[static_cast<std::size_t>(k)]));
                }
                cache_->prefetch_async(static_cast<uint16_t>(l + 1), std::move(next_eids));
            }
        }

        std::fill(sub_out.begin(), sub_out.end(), 0.0f);

        // Group (token, rank) assignments by expert ID so each unique expert is fetched and
        // dispatched ONCE per layer during prefill (M_e tokens batched together) instead of
        // redundantly per token!
        struct TokAssign { int tok; int rank; float rw; };
        std::map<int, std::vector<TokAssign>> exp_groups;
        for (int t = 0; t < seqlen; ++t) {
            for (int k = 0; k < K_act; ++k) {
                const int eid = route_idx[static_cast<std::size_t>(t) * K_act + k];
                const float rw = route_w[static_cast<std::size_t>(t) * K_act + k];
                if (mode == ExecMode::Cheap && rw < expert_skip_threshold_) {
                    continue;
                }
                exp_groups[eid].push_back(TokAssign{t, k, rw});
            }
        }

        bool shared_done = false;
        std::vector<float> shared_out;
        if (mode == ExecMode::Cheap && cache_ != nullptr && !exp_groups.empty()) {
            // Overlap NVMe io_uring prefetch of routed experts with GPU shared_experts!
            std::vector<uint16_t> prefetch_eids;
            prefetch_eids.reserve(exp_groups.size());
            for (const auto& kv : exp_groups) {
                prefetch_eids.push_back(static_cast<uint16_t>(kv.first));
            }
            const auto tio0 = clk::now();
            const bool need_prefetch = !cache_->all_resident(static_cast<uint16_t>(l), prefetch_eids);
            std::future<void> pref_fut;
            if (need_prefetch) {
                pref_fut = std::async(std::launch::async, [this, l, &prefetch_eids]() {
                    cache_->prefetch_batch(static_cast<uint16_t>(l), prefetch_eids);
                });
            }

            // Run fused GPU-resident shared_experts concurrently while NVMe reads are in flight!
            if (!lw.shared_w1.w_q.empty() && !lw.shared_w2.w_q.empty() && !lw.shared_w3.w_q.empty()) {
                const auto ts0 = clk::now();
                shared_out.resize(static_cast<std::size_t>(seqlen) * D);
                backend_->shared_expert_fp8_swiglu(norm_buf.data(), seqlen, D, FF,
                                                   lw.shared_w1.w_q.data(), lw.shared_w1.w_s.data(),
                                                   lw.shared_w2.w_q.data(), lw.shared_w2.w_s.data(),
                                                   lw.shared_w3.w_q.data(), lw.shared_w3.w_s.data(),
                                                   cfg_.swiglu_limit, shared_out.data(), stream);
                shared_done = true;
                ms_shared += std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
            }

            if (need_prefetch) {
                pref_fut.get();
            }
            const auto tio1 = clk::now();
            ms_io += std::chrono::duration<double, std::milli>(tio1 - tio0).count();

            // Acquire all experts and dispatch them as one batched GPU call (1 sync per layer).
            struct HeldTask {
                const storage::ExpertEntry* entry = nullptr;
                std::vector<float> x;
                std::vector<float> rw;
                std::vector<int> toks;
            };
            std::vector<HeldTask> held;
            held.reserve(exp_groups.size());
            std::vector<gpu::ComputeBackend::B2ExpertTask> tasks;
            tasks.reserve(exp_groups.size());

            for (const auto& kv : exp_groups) {
                const int eid = kv.first;
                const auto& grp = kv.second;
                const int M_e = static_cast<int>(grp.size());
                int min_rank = K_act;
                for (int i = 0; i < M_e; ++i) {
                    if (grp[static_cast<std::size_t>(i)].rank < min_rank) {
                        min_rank = grp[static_cast<std::size_t>(i)].rank;
                    }
                }
                auto acq = cache_->acquire(static_cast<uint16_t>(l),
                                           static_cast<uint16_t>(eid),
                                           min_rank, /*allow_substitute=*/false);
                if (acq.entry && acq.entry->data && acq.entry->is_b2) {
                    HeldTask ht;
                    ht.entry = acq.entry;
                    ht.x.resize(static_cast<std::size_t>(M_e) * D);
                    ht.rw.resize(static_cast<std::size_t>(M_e));
                    ht.toks.resize(static_cast<std::size_t>(M_e));
                    for (int i = 0; i < M_e; ++i) {
                        std::memcpy(ht.x.data() + static_cast<std::size_t>(i) * D,
                                    norm_buf.data() + static_cast<std::size_t>(grp[static_cast<std::size_t>(i)].tok) * D,
                                    static_cast<std::size_t>(D) * sizeof(float));
                        ht.rw[static_cast<std::size_t>(i)] = grp[static_cast<std::size_t>(i)].rw;
                        ht.toks[static_cast<std::size_t>(i)] = grp[static_cast<std::size_t>(i)].tok;
                    }
                    held.push_back(std::move(ht));
                } else if (acq.entry) {
                    cache_->release(acq.entry);
                }
            }
            for (const auto& ht : held) {
                const uint8_t* base = ht.entry->data;
                gpu::ComputeBackend::B2ExpertTask tk;
                tk.b2_w1 = base;
                tk.b2_w2 = base + b2_w1_bytes_;
                tk.b2_w3 = base + b2_w1_bytes_ + b2_w2_bytes_;
                tk.x = ht.x.data();
                tk.route_w = ht.rw.data();
                tk.tok_ids = ht.toks.data();
                tk.M_e = static_cast<int>(ht.toks.size());
                tasks.push_back(tk);
            }
            if (!tasks.empty()) {
                backend_->expert_b2_swiglu_batch(tasks.data(), static_cast<int>(tasks.size()),
                                                 seqlen, D, FF, cfg_.swiglu_limit,
                                                 sub_out.data(), stream);
            }
            for (const auto& ht : held) {
                cache_->release(ht.entry);
            }
        } else if (mode == ExecMode::Exact && cache_ != nullptr && plane_store_ != nullptr && !exp_groups.empty()) {
            // Fast zero-page-fault parallel AVX2 restore + batched GPU exact FP4 SwiGLU:
            // Reuse pre-allocated host buffers across all 40 layers (eliminates mmap/munmap page-fault storms!),
            // overlap shared_experts with 16-core AVX2 restore, and run 1 batched GPU call per layer!
            struct ExactTask {
                int eid = 0;
                const std::vector<TokAssign>* grp = nullptr;
                const storage::ExpertEntry* entry = nullptr;
                bool ok = false;
            };
            std::vector<ExactTask> etasks;
            etasks.reserve(exp_groups.size());
            std::vector<uint16_t> prefetch_eids;
            prefetch_eids.reserve(exp_groups.size());
            for (const auto& kv : exp_groups) {
                ExactTask et;
                et.eid = kv.first;
                et.grp = &kv.second;
                prefetch_eids.push_back(static_cast<uint16_t>(et.eid));
                etasks.push_back(std::move(et));
            }
            if (exact_pool.size() < etasks.size()) {
                exact_pool.resize(etasks.size());
            }

            const uint32_t uD = static_cast<uint32_t>(D);
            const uint32_t uFF = static_cast<uint32_t>(FF);
            auto restore_fut = std::async(std::launch::async, [&, l, uD, uFF]() {
                if (!cache_->all_resident(static_cast<uint16_t>(l), prefetch_eids)) {
                    cache_->prefetch_batch(static_cast<uint16_t>(l), prefetch_eids);
                }
                for (auto& et : etasks) {
                    int min_rank = K_act;
                    for (const auto& ta : *et.grp) {
                        if (ta.rank < min_rank) min_rank = ta.rank;
                    }
                    auto acq = cache_->acquire(static_cast<uint16_t>(l),
                                               static_cast<uint16_t>(et.eid),
                                               min_rank, /*allow_substitute=*/false);
                    et.entry = acq.entry;
                }
                const int n_et = static_cast<int>(etasks.size());
                struct ValidLoc {
                    int ti = -1;
                    PlaneIndexLoc loc{};
                    std::size_t total = 0;
                };
                std::vector<ValidLoc> valid_locs;
                valid_locs.reserve(static_cast<std::size_t>(n_et));
                std::vector<storage::ReadOp> ops;
                ops.reserve(static_cast<std::size_t>(n_et));

                for (int ti = 0; ti < n_et; ++ti) {
                    const auto& et = etasks[static_cast<std::size_t>(ti)];
                    if (!et.entry || !et.entry->data || !et.entry->is_b2) continue;
                    const uint32_t key = storage::make_key(static_cast<uint16_t>(l), static_cast<uint16_t>(et.eid));
                    auto pit = plane_store_->index.find(key);
                    if (pit == plane_store_->index.end()) continue;
                    const auto& loc = pit->second;
                    const std::size_t total = static_cast<std::size_t>(loc.w1_bytes + loc.w2_bytes + loc.w3_bytes);
                    auto& slot = exact_pool[static_cast<std::size_t>(ti)];
                    if (slot.pl_buf.size() < total) slot.pl_buf.resize(total);
                    valid_locs.push_back(ValidLoc{ti, loc, total});
                    ops.push_back(storage::ReadOp{loc.fd, loc.offset, slot.pl_buf.data(), total, -1});
                }

                std::vector<uint8_t> read_ok(static_cast<std::size_t>(n_et), 0);
                if (!ops.empty()) {
                    const bool batch_ok = (plane_store_->reader != nullptr &&
                                           plane_store_->reader->read_batch(ops));
                    if (batch_ok) {
                        for (const auto& vl : valid_locs) {
                            read_ok[static_cast<std::size_t>(vl.ti)] = 1;
                        }
                    } else {
                        for (const auto& vl : valid_locs) {
                            auto& slot = exact_pool[static_cast<std::size_t>(vl.ti)];
                            if (pl_disk::pread_all(vl.loc.fd, slot.pl_buf.data(), vl.total,
                                                   static_cast<off_t>(vl.loc.offset))) {
                                read_ok[static_cast<std::size_t>(vl.ti)] = 1;
                            }
                        }
                    }
                }

                const int n_valid = static_cast<int>(valid_locs.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_valid > 1)
#endif
                for (int vi = 0; vi < n_valid; ++vi) {
                    const auto& vl = valid_locs[static_cast<std::size_t>(vi)];
                    if (!read_ok[static_cast<std::size_t>(vl.ti)]) continue;
                    auto& et = etasks[static_cast<std::size_t>(vl.ti)];
                    auto& slot = exact_pool[static_cast<std::size_t>(vl.ti)];
                    const auto& loc = vl.loc;
                    const std::size_t w1c_b = static_cast<std::size_t>(uFF) * (uD / 2);
                    const std::size_t w1s_b = static_cast<std::size_t>(uFF) * (uD / 32);
                    const std::size_t w2c_b = static_cast<std::size_t>(uD) * (uFF / 2);
                    const std::size_t w2s_b = static_cast<std::size_t>(uD) * (uFF / 32);
                    if (slot.c1.size() != w1c_b) slot.c1.resize(w1c_b);
                    if (slot.s1.size() != w1s_b) slot.s1.resize(w1s_b);
                    if (slot.c2.size() != w2c_b) slot.c2.resize(w2c_b);
                    if (slot.s2.size() != w2s_b) slot.s2.resize(w2s_b);
                    if (slot.c3.size() != w1c_b) slot.c3.resize(w1c_b);
                    if (slot.s3.size() != w1s_b) slot.s3.resize(w1s_b);
                    const uint8_t* b2_rec = et.entry->data;
                    const uint8_t* b2secs[3] = {b2_rec, b2_rec + b2_w1_bytes_, b2_rec + b2_w1_bytes_ + b2_w2_bytes_};
                    const uint8_t* plsecs[3] = {slot.pl_buf.data(), slot.pl_buf.data() + loc.w1_bytes,
                                                slot.pl_buf.data() + loc.w1_bytes + loc.w2_bytes};
                    const uint32_t Ns[3] = {uFF, uD, uFF};
                    const uint32_t Ks[3] = {uD, uFF, uD};
                    uint8_t* codes[3] = {slot.c1.data(), slot.c2.data(), slot.c3.data()};
                    uint8_t* scales[3] = {slot.s1.data(), slot.s2.data(), slot.s3.data()};
                    et.ok = (hv41pl::restore_expert(b2secs, plsecs, Ns, Ks, codes, scales, 1, false,
                                                    &plane_store_->cb, plane_store_->tables.get()) == 0);
                }
            });

            if (!lw.shared_w1.w_q.empty() && !lw.shared_w2.w_q.empty() && !lw.shared_w3.w_q.empty()) {
                const auto ts0 = clk::now();
                shared_out.resize(static_cast<std::size_t>(seqlen) * D);
                backend_->shared_expert_fp8_swiglu(norm_buf.data(), seqlen, D, FF,
                                                   lw.shared_w1.w_q.data(), lw.shared_w1.w_s.data(),
                                                   lw.shared_w2.w_q.data(), lw.shared_w2.w_s.data(),
                                                   lw.shared_w3.w_q.data(), lw.shared_w3.w_s.data(),
                                                   cfg_.swiglu_limit, shared_out.data(), stream);
                shared_done = true;
                ms_shared += std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
            }

            restore_fut.get();

            std::vector<gpu::ComputeBackend::Fp4ExpertTask> fp4_tasks;
            fp4_tasks.reserve(etasks.size());
            for (std::size_t ti = 0; ti < etasks.size(); ++ti) {
                const auto& et = etasks[ti];
                if (!et.ok) continue;
                auto& slot = exact_pool[ti];
                const auto& grp = *et.grp;
                const int M_e = static_cast<int>(grp.size());
                slot.x.resize(static_cast<std::size_t>(M_e) * D);
                slot.rw.resize(static_cast<std::size_t>(M_e));
                slot.toks.resize(static_cast<std::size_t>(M_e));
                for (int i = 0; i < M_e; ++i) {
                    std::memcpy(slot.x.data() + static_cast<std::size_t>(i) * D,
                                norm_buf.data() + static_cast<std::size_t>(grp[static_cast<std::size_t>(i)].tok) * D,
                                static_cast<std::size_t>(D) * sizeof(float));
                    slot.rw[static_cast<std::size_t>(i)] = grp[static_cast<std::size_t>(i)].rw;
                    slot.toks[static_cast<std::size_t>(i)] = grp[static_cast<std::size_t>(i)].tok;
                }
                gpu::ComputeBackend::Fp4ExpertTask tk;
                tk.w1_c = slot.c1.data(); tk.w1_s = slot.s1.data();
                tk.w2_c = slot.c2.data(); tk.w2_s = slot.s2.data();
                tk.w3_c = slot.c3.data(); tk.w3_s = slot.s3.data();
                tk.x = slot.x.data();
                tk.route_w = slot.rw.data();
                tk.tok_ids = slot.toks.data();
                tk.M_e = M_e;
                fp4_tasks.push_back(tk);
            }

            bool gpu_done = false;
            if (!fp4_tasks.empty()) {
                gpu_done = backend_->expert_fp4_swiglu_batch(
                    fp4_tasks.data(), static_cast<int>(fp4_tasks.size()),
                    seqlen, D, FF, cfg_.swiglu_limit, sub_out.data(), stream);
            }
            if (!gpu_done && !fp4_tasks.empty()) {
                std::vector<float> batch_out;
                for (const auto& tk : fp4_tasks) {
                    batch_out.resize(static_cast<std::size_t>(tk.M_e) * D);
                    backend_->expert_fp4_swiglu(tk.x, tk.M_e, D, FF,
                                                tk.w1_c, tk.w1_s, tk.w2_c, tk.w2_s, tk.w3_c, tk.w3_s,
                                                tk.route_w, cfg_.swiglu_limit, batch_out.data(), stream);
                    for (int i = 0; i < tk.M_e; ++i) {
                        float* ot = sub_out.data() + static_cast<std::size_t>(tk.tok_ids[i]) * D;
                        const float* bi = batch_out.data() + static_cast<std::size_t>(i) * D;
                        for (int d = 0; d < D; ++d) ot[d] += bi[d];
                    }
                }
            }
            for (const auto& et : etasks) {
                if (et.entry) cache_->release(et.entry);
            }
        } else {
        std::vector<uint8_t> rc1, rs1, rc2, rs2, rc3, rs3;
        std::vector<float> batch_x;
        std::vector<float> batch_rw;
        std::vector<float> batch_out;
        for (const auto& kv : exp_groups) {
            const int eid = kv.first;
            const auto& grp = kv.second;
            const int M_e = static_cast<int>(grp.size());
            batch_x.resize(static_cast<std::size_t>(M_e) * D);
            batch_rw.resize(static_cast<std::size_t>(M_e));
            batch_out.resize(static_cast<std::size_t>(M_e) * D);
            int min_rank = K_act;
            for (int i = 0; i < M_e; ++i) {
                std::memcpy(batch_x.data() + static_cast<std::size_t>(i) * D,
                            norm_buf.data() + static_cast<std::size_t>(grp[static_cast<std::size_t>(i)].tok) * D,
                            static_cast<std::size_t>(D) * sizeof(float));
                batch_rw[static_cast<std::size_t>(i)] = grp[static_cast<std::size_t>(i)].rw;
                if (grp[static_cast<std::size_t>(i)].rank < min_rank) {
                    min_rank = grp[static_cast<std::size_t>(i)].rank;
                }
            }

            bool ran = false;
            if (eid < static_cast<int>(lw.routed_b2.size())) {
                const auto& be = lw.routed_b2[static_cast<std::size_t>(eid)];
                if (mode == ExecMode::Cheap && be.attached) {
                    backend_->expert_b2_swiglu(batch_x.data(), M_e, D, FF,
                                               be.w1.data(), be.w2.data(), be.w3.data(),
                                               batch_rw.data(), cfg_.swiglu_limit, batch_out.data(), stream);
                    ran = true;
                }
            }

            if (!ran && cache_ != nullptr) {
                auto acq = cache_->acquire(static_cast<uint16_t>(l),
                                           static_cast<uint16_t>(eid),
                                           min_rank, mode == ExecMode::Cheap);
                if (acq.entry && acq.entry->data) {
                    const uint8_t* base = acq.entry->data;
                    if (mode == ExecMode::Cheap && acq.entry->is_b2) {
                        backend_->expert_b2_swiglu(batch_x.data(), M_e, D, FF,
                                                   base,
                                                   base + b2_w1_bytes_,
                                                   base + b2_w1_bytes_ + b2_w2_bytes_,
                                                   batch_rw.data(), cfg_.swiglu_limit, batch_out.data(), stream);
                        ran = true;
                    } else if (mode == ExecMode::Exact && acq.entry->is_b2 && plane_store_ &&
                               restore_fp4_from_plane(l, eid, base, rc1, rs1, rc2, rs2, rc3, rs3)) {
                        backend_->expert_fp4_swiglu(batch_x.data(), M_e, D, FF,
                                                    rc1.data(), rs1.data(),
                                                    rc2.data(), rs2.data(),
                                                    rc3.data(), rs3.data(),
                                                    batch_rw.data(), cfg_.swiglu_limit, batch_out.data(), stream);
                        ran = true;
                    }
                    cache_->release(acq.entry);
                }
            }

            if (!ran && eid < static_cast<int>(lw.routed_fp4.size()) &&
                !lw.routed_fp4[static_cast<std::size_t>(eid)].empty()) {
                const auto& fe = lw.routed_fp4[static_cast<std::size_t>(eid)];
                backend_->expert_fp4_swiglu(batch_x.data(), M_e, D, FF,
                                            fe.w1_c.data(), fe.w1_s.data(),
                                            fe.w2_c.data(), fe.w2_s.data(),
                                            fe.w3_c.data(), fe.w3_s.data(),
                                            batch_rw.data(), cfg_.swiglu_limit, batch_out.data(), stream);
                ran = true;
            }

            if (!ran) {
                const uint8_t *w1_c = nullptr, *w1_s = nullptr;
                const uint8_t *w2_c = nullptr, *w2_s = nullptr;
                const uint8_t *w3_c = nullptr, *w3_s = nullptr;
                if (resolve_fp4_expert_from_index(l, eid, w1_c, w1_s, w2_c, w2_s, w3_c, w3_s)) {
                    backend_->expert_fp4_swiglu(batch_x.data(), M_e, D, FF,
                                                w1_c, w1_s, w2_c, w2_s, w3_c, w3_s,
                                                batch_rw.data(), cfg_.swiglu_limit, batch_out.data(), stream);
                    ran = true;
                }
            }

            if (ran) {
                for (int i = 0; i < M_e; ++i) {
                    float* ot = sub_out.data() + static_cast<std::size_t>(grp[static_cast<std::size_t>(i)].tok) * D;
                    const float* bi = batch_out.data() + static_cast<std::size_t>(i) * D;
                    for (int d = 0; d < D; ++d) {
                        ot[d] += bi[d];
                    }
                }
            }
        }
        }

        const auto te1 = clk::now();
        ms_exp += std::chrono::duration<double, std::milli>(te1 - tg1).count();
        if (shared_done) {
            for (std::size_t i = 0; i < sub_out.size(); ++i) {
                sub_out[i] += shared_out[i];
            }
        } else if (!lw.shared_w1.w_q.empty() && !lw.shared_w2.w_q.empty() && !lw.shared_w3.w_q.empty()) {
            std::vector<float> so(static_cast<std::size_t>(seqlen) * D);
            backend_->shared_expert_fp8_swiglu(norm_buf.data(), seqlen, D, FF,
                                               lw.shared_w1.w_q.data(), lw.shared_w1.w_s.data(),
                                               lw.shared_w2.w_q.data(), lw.shared_w2.w_s.data(),
                                               lw.shared_w3.w_q.data(), lw.shared_w3.w_s.data(),
                                               cfg_.swiglu_limit, so.data(), stream);
            for (std::size_t i = 0; i < sub_out.size(); ++i) {
                sub_out[i] += so[i];
            }
            const auto ts1 = clk::now();
            ms_shared += std::chrono::duration<double, std::milli>(ts1 - te1).count();
        } else {
            std::vector<float> sg(static_cast<std::size_t>(seqlen) * FF);
            std::vector<float> su(static_cast<std::size_t>(seqlen) * FF);
            std::vector<float> sh(static_cast<std::size_t>(seqlen) * FF);
            std::vector<float> so(static_cast<std::size_t>(seqlen) * D);
            run_linear(lw.shared_w1, norm_buf.data(), seqlen, sg.data(), stream);
            run_linear(lw.shared_w3, norm_buf.data(), seqlen, su.data(), stream);
            for (std::size_t i = 0; i < sh.size(); ++i) {
                sh[i] = swiglu_scalar(sg[i], su[i], cfg_.swiglu_limit);
            }
            run_linear(lw.shared_w2, sh.data(), seqlen, so.data(), stream);
            for (std::size_t i = 0; i < sub_out.size(); ++i) {
                sub_out[i] += so[i];
            }
            const auto ts1 = clk::now();
            ms_shared += std::chrono::duration<double, std::milli>(ts1 - te1).count();
        }

        if (cfg_.v41_1214_exact) {
            apply_hc_post_1214(comb_out.data(), post_out.data(), sub_out.data(), h.data());
            cur_pre_mix = pre_out;
        } else {
            apply_hc_post(comb_out.data(), post_out.data(), sub_out.data(), h.data(), seqlen, hc, D);
        }
        if (do_prof && (l == 0 || l == 1 || l == 10 || l == 39)) {
            std::fprintf(stderr, "[profile] L=%d/%d seq=%d mode=%s cum_ms=%.1f (eng=%.1f hc=%.1f attn=%.1f gate=%.1f exp=%.1f sh=%.1f)\n",
                         l, cfg_.n_layers, seqlen, mode == ExecMode::Cheap ? "cheap" : "exact",
                         std::chrono::duration<double, std::milli>(clk::now() - t_fwd0).count(),
                         ms_engram, ms_hc, ms_attn, ms_gate, ms_exp, ms_shared);
        }
    }

    const auto th0 = clk::now();
    std::vector<float> h_final(static_cast<std::size_t>(seqlen) * D, 0.0f);
    if (cfg_.v41_1214_exact) {
        collapse_hc(h.data(), cur_pre_mix.data(), h_final);
    } else {
        const float inv_hc = 1.0f / static_cast<float>(hc);
        for (int t = 0; t < seqlen; ++t) {
            float* dst = h_final.data() + static_cast<std::size_t>(t) * D;
            for (int m = 0; m < hc; ++m) {
                const float* hm = h.data() + (static_cast<std::size_t>(t) * hc + m) * D;
                for (int d = 0; d < D; ++d) {
                    dst[d] += hm[d] * inv_hc;
                }
            }
        }
    }
    backend_->rmsnorm(h_final.data(), norm_weight_.data(), seqlen, D, cfg_.norm_eps, norm_buf.data(), stream);
    out_logits.resize(static_cast<std::size_t>(seqlen) * cfg_.vocab_size);
    if (cfg_.v41_1214_exact && seqlen > 8) {
        // Prefill only needs the last token's logits (saves ~1s on long prompts).
        const std::size_t last_t = static_cast<std::size_t>(seqlen - 1);
        run_linear(head_weight_,
                   norm_buf.data() + last_t * D,
                   1,
                   out_logits.data() + last_t * cfg_.vocab_size,
                   stream);
    } else {
        run_linear(head_weight_, norm_buf.data(), seqlen, out_logits.data(), stream);
    }
    ms_head = std::chrono::duration<double, std::milli>(clk::now() - th0).count();
    if (do_prof) {
        std::fprintf(stderr, "[profile] DONE seq=%d pos=%d mode=%s total_ms=%.1f (eng=%.1f hc=%.1f attn=%.1f gate=%.1f exp=%.1f[io=%.1f] sh=%.1f head=%.1f)\n",
                     seqlen, start_pos, mode == ExecMode::Cheap ? "cheap" : "exact",
                     std::chrono::duration<double, std::milli>(clk::now() - t_fwd0).count(),
                     ms_engram, ms_hc, ms_attn, ms_gate, ms_exp, ms_io, ms_shared, ms_head);
    }

    state.seq_pos = start_pos + seqlen;
}

void DeepSeekV41Model::seed_draft_kv(ForwardState& state,
                                     const float* main_hidden,
                                     int seqlen,
                                     int start_pos,
                                     gpu::StreamKind stream) {
    if (!cfg_.v41_1214_exact || main_hidden == nullptr || seqlen <= 0 || mtp_layers_.empty()) {
        return;
    }
    const auto& dw0 = mtp_layers_[0];
    if (dw0.main_proj.empty()) return;
    if (state.dspark_window_kv.empty()) {
        state.init(cfg_);
    }

    const int D = cfg_.hidden_size;
    const int HD = cfg_.head_dim;
    const int RD = cfg_.qk_rope_head_dim;
    const int half_rd = RD / 2;
    const int S_win = cfg_.window_size;

    std::vector<float> main_x(static_cast<std::size_t>(seqlen) * D);
    run_linear(dw0.main_proj, main_hidden, seqlen, main_x.data(), stream);
    if (!dw0.main_norm.empty()) {
        backend_->rmsnorm(main_x.data(), dw0.main_norm.data(), seqlen, D, cfg_.norm_eps, main_x.data(), stream);
    }

    std::vector<float> kv(static_cast<std::size_t>(seqlen) * HD);
    std::vector<uint8_t> kq(static_cast<std::size_t>(seqlen) * HD);
    std::vector<float> ks(static_cast<std::size_t>(seqlen) * (HD / 32));

    for (std::size_t j = 0; j < mtp_layers_.size(); ++j) {
        const auto& mj = mtp_layers_[j];
        auto& dkv = state.dspark_window_kv[j];
        run_linear(mj.wkv, main_x.data(), seqlen, kv.data(), stream);
        if (!mj.kv_norm.empty()) {
            backend_->rmsnorm(kv.data(), mj.kv_norm.data(), seqlen, HD, cfg_.norm_eps, kv.data(), stream);
        }
        apply_rope_interleaved_tail(kv.data(),
                                    rope_cos_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                                    rope_sin_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                                    seqlen, 1, RD, HD, false);
        backend_->act_quant_fp8(kv.data(), seqlen, HD, kq.data(), ks.data());
        for (int t = 0; t < seqlen; ++t) {
            const int slot = (start_pos + t) % S_win;
            float* dst = dkv.data() + static_cast<std::size_t>(slot) * HD;
            const uint8_t* qr = kq.data() + static_cast<std::size_t>(t) * HD;
            const float* sr = ks.data() + static_cast<std::size_t>(t) * (HD / 32);
            for (int b = 0; b < HD / 32; ++b) {
                const float sc = sr[b];
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = hv41rq::E4M3_TABLE[qr[b * 32 + i]] * sc;
            }
        }
    }
    state.dspark_pos = start_pos + seqlen;
}

void DeepSeekV41Model::forward_draft(ForwardState& state,
                                     int32_t anchor_token,
                                     const float* main_hidden,
                                     int start_pos,
                                     ExecMode mode,
                                     gpu::StreamKind stream,
                                     std::vector<int32_t>& out_tokens,
                                     std::vector<float>& out_conf) {
    (void)mode;
    if (state.dspark_window_kv.empty()) {
        state.init(cfg_);
    }
    const auto& dw0 = mtp_layers_[0];
    const auto& dw_last = mtp_layers_.back();

    // Exact DeepSeek-V4.1-Flash-1214 3-stage DSpark/MTP speculative draft head.
    if (cfg_.v41_1214_exact && !dw0.main_proj.empty() && !dw_last.markov_embed.empty() &&
        !dw_last.markov_head.empty() && main_hidden != nullptr) {
        const int D = cfg_.hidden_size;
        const int FF = cfg_.moe_intermediate_size;
        const int hc = cfg_.hc_mult;
        const int H = cfg_.n_heads;
        const int HD = cfg_.head_dim;
        const int RD = cfg_.qk_rope_head_dim;
        const int half_rd = RD / 2;
        const int B_blk = cfg_.dspark_block_size;
        const int S_win = cfg_.window_size;
        const int n_mtp = static_cast<int>(mtp_layers_.size());
        const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(HD));

        if (start_pos + 1 + B_blk >= cfg_.max_seq_len) {
            out_tokens.clear();
            out_conf.clear();
            return;
        }

        // 1. Project main_hidden [1, 3*D] -> main_x [1, D]
        std::vector<float> main_x(static_cast<std::size_t>(D));
        run_linear(dw0.main_proj, main_hidden, 1, main_x.data(), stream);
        if (!dw0.main_norm.empty()) {
            backend_->rmsnorm(main_x.data(), dw0.main_norm.data(), 1, D, cfg_.norm_eps, main_x.data(), stream);
        }

        // 2. Build draft embeddings [B_blk, hc, D] = [anchor_token, noise, ..., noise]
        std::vector<float> h(static_cast<std::size_t>(B_blk) * hc * D);
        for (int b = 0; b < B_blk; ++b) {
            const int32_t tok = (b == 0) ? anchor_token : cfg_.dspark_noise_token_id;
            const float* emb = embed_weight_.data() + static_cast<std::size_t>(tok) * D;
            for (int m = 0; m < hc; ++m) {
                std::memcpy(h.data() + (static_cast<std::size_t>(b) * hc + m) * D,
                            emb, static_cast<std::size_t>(D) * sizeof(float));
            }
        }

        std::vector<float> cur_pre_mix(static_cast<std::size_t>(B_blk) * hc, 0.0f);
        for (int b = 0; b < B_blk; ++b) cur_pre_mix[static_cast<std::size_t>(b) * hc] = 1.0f;

        auto collapse_hc = [&](const float* h_ptr, const float* pm_ptr, std::vector<float>& out_d) {
            out_d.assign(static_cast<std::size_t>(B_blk) * D, 0.0f);
            for (int t = 0; t < B_blk; ++t) {
                float* dst = out_d.data() + static_cast<std::size_t>(t) * D;
                for (int m = 0; m < hc; ++m) {
                    const float w = pm_ptr[static_cast<std::size_t>(t) * hc + m];
                    const float* hm = h_ptr + (static_cast<std::size_t>(t) * hc + m) * D;
                    for (int d = 0; d < D; ++d) dst[d] += w * hm[d];
                }
            }
        };
        auto apply_hc_post_1214 = [&](const float* comb, const float* post, const float* sub, float* h_ptr) {
            std::vector<float> h_new(static_cast<std::size_t>(hc) * D);
            for (int t = 0; t < B_blk; ++t) {
                const float* ct = comb + static_cast<std::size_t>(t) * hc * hc;
                const float* pt = post + static_cast<std::size_t>(t) * hc;
                const float* st = sub + static_cast<std::size_t>(t) * D;
                float* ht = h_ptr + static_cast<std::size_t>(t) * hc * D;
                for (int out_m = 0; out_m < hc; ++out_m) {
                    float* dst = h_new.data() + static_cast<std::size_t>(out_m) * D;
                    const float pm = pt[out_m];
                    for (int d = 0; d < D; ++d) dst[d] = pm * st[d];
                    for (int in_k = 0; in_k < hc; ++in_k) {
                        const float c_in_out = ct[in_k * hc + out_m];
                        const float* hk = ht + static_cast<std::size_t>(in_k) * D;
                        for (int d = 0; d < D; ++d) dst[d] += c_in_out * hk[d];
                    }
                }
                std::memcpy(ht, h_new.data(), static_cast<std::size_t>(hc) * D * sizeof(float));
            }
        };

        auto quant_dequant_kv = [&](float* kv_ptr, int rows) {
            std::vector<uint8_t> kq(static_cast<std::size_t>(rows) * HD);
            std::vector<float> ks(static_cast<std::size_t>(rows) * (HD / 32));
            backend_->act_quant_fp8(kv_ptr, rows, HD, kq.data(), ks.data());
            for (int r = 0; r < rows; ++r) {
                float* dst = kv_ptr + static_cast<std::size_t>(r) * HD;
                const uint8_t* qr = kq.data() + static_cast<std::size_t>(r) * HD;
                const float* sr = ks.data() + static_cast<std::size_t>(r) * (HD / 32);
                for (int b = 0; b < HD / 32; ++b) {
                    const float sc = sr[b];
                    for (int i = 0; i < 32; ++i) dst[b * 32 + i] = hv41rq::E4M3_TABLE[qr[b * 32 + i]] * sc;
                }
            }
        };

        std::vector<float> pre_out, post_out, comb_out, h_in;
        std::vector<float> norm_buf(static_cast<std::size_t>(B_blk) * D);
        std::vector<float> q_a(static_cast<std::size_t>(B_blk) * cfg_.q_lora_rank);
        std::vector<float> q(static_cast<std::size_t>(B_blk) * H * HD);
        std::vector<float> kv_new(static_cast<std::size_t>(B_blk) * HD);
        std::vector<float> main_kv(static_cast<std::size_t>(HD));
        std::vector<float> attn_out(static_cast<std::size_t>(B_blk) * H * HD);
        std::vector<float> sub_out(static_cast<std::size_t>(B_blk) * D);

        for (int j = 0; j < n_mtp; ++j) {
            const auto& mj = mtp_layers_[static_cast<std::size_t>(j)];
            auto& dkv = state.dspark_window_kv[static_cast<std::size_t>(j)];

            // Write main_kv for start_pos into ring buffer.
            run_linear(mj.wkv, main_x.data(), 1, main_kv.data(), stream);
            if (!mj.kv_norm.empty()) {
                backend_->rmsnorm(main_kv.data(), mj.kv_norm.data(), 1, HD, cfg_.norm_eps, main_kv.data(), stream);
            }
            apply_rope_interleaved_tail(main_kv.data(),
                                        rope_cos_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                                        rope_sin_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                                        1, 1, RD, HD, false);
            quant_dequant_kv(main_kv.data(), 1);
            std::memcpy(dkv.data() + static_cast<std::size_t>(start_pos % S_win) * HD,
                        main_kv.data(), static_cast<std::size_t>(HD) * sizeof(float));

            // Attention sublayer
            run_hc_pre(mj.attn_hc_mix, mj.attn_hc_scale, mj.attn_hc_base,
                       h.data(), B_blk, pre_out, post_out, comb_out, h_in, stream);
            collapse_hc(h.data(), cur_pre_mix.data(), h_in);
            backend_->rmsnorm(h_in.data(), mj.attn_norm.data(), B_blk, D, cfg_.norm_eps, norm_buf.data(), stream);

            run_linear(mj.wq_a, norm_buf.data(), B_blk, q_a.data(), stream);
            backend_->rmsnorm(q_a.data(), mj.q_norm.data(), B_blk, cfg_.q_lora_rank, cfg_.norm_eps, q_a.data(), stream);
            run_linear(mj.wq_b, q_a.data(), B_blk, q.data(), stream);
            run_linear(mj.wkv, norm_buf.data(), B_blk, kv_new.data(), stream);
            if (!mj.kv_norm.empty()) {
                backend_->rmsnorm(kv_new.data(), mj.kv_norm.data(), B_blk, HD, cfg_.norm_eps, kv_new.data(), stream);
            }

            const std::size_t draft_rope_off = static_cast<std::size_t>(start_pos + 1) * half_rd;
            apply_rope_interleaved_tail(q.data(), rope_cos_.data() + draft_rope_off,
                                        rope_sin_.data() + draft_rope_off, B_blk, H, RD, HD, false);
            apply_rope_interleaved_tail(kv_new.data(), rope_cos_.data() + draft_rope_off,
                                        rope_sin_.data() + draft_rope_off, B_blk, 1, RD, HD, false);
            quant_dequant_kv(kv_new.data(), B_blk);

            const int S_tot = S_win + B_blk;
            std::vector<float> kv_cat(static_cast<std::size_t>(S_tot) * HD);
            std::memcpy(kv_cat.data(), dkv.data(), static_cast<std::size_t>(S_win) * HD * sizeof(float));
            std::memcpy(kv_cat.data() + static_cast<std::size_t>(S_win) * HD,
                        kv_new.data(), static_cast<std::size_t>(B_blk) * HD * sizeof(float));

            const int w_cnt = std::min(S_win, start_pos + 1);
            const int topk = w_cnt + B_blk;
            std::vector<int32_t> topk_idxs(static_cast<std::size_t>(B_blk) * topk, -1);
            for (int b = 0; b < B_blk; ++b) {
                int32_t* row = topk_idxs.data() + static_cast<std::size_t>(b) * topk;
                for (int i = 0; i < w_cnt; ++i) row[i] = i;
                for (int i = 0; i < B_blk; ++i) row[w_cnt + i] = S_win + i;
            }

            backend_->sparse_attn(q.data(), kv_cat.data(),
                                  mj.attn_sink.empty() ? nullptr : mj.attn_sink.data(),
                                  topk_idxs.data(), 1, B_blk, H, HD, S_tot, topk,
                                  softmax_scale, attn_out.data(), stream);
            apply_rope_interleaved_tail(attn_out.data(), rope_cos_.data() + draft_rope_off,
                                        rope_sin_.data() + draft_rope_off, B_blk, H, RD, HD, true);

            if (!mj.wo_a.w_q.empty() && !mj.wo_b.w_q.empty()) {
                const int G = std::max(1, cfg_.o_groups);
                const int in_g = (cfg_.n_heads / G) * cfg_.head_dim;
                const int out_g = mj.wo_a.N / G;
                backend_->attn_out_proj_fp8(
                    attn_out.data(), B_blk, G, out_g, in_g, D,
                    mj.wo_a.w_q.data(), mj.wo_a.w_s.data(),
                    mj.wo_b.w_q.data(), mj.wo_b.w_s.data(),
                    sub_out.data(), stream);
            } else {
                std::vector<float> o_lora(static_cast<std::size_t>(B_blk) * static_cast<std::size_t>(mj.wo_a.N));
                run_grouped_wo_a(mj.wo_a, attn_out.data(), B_blk, o_lora.data(), stream);
                run_linear(mj.wo_b, o_lora.data(), B_blk, sub_out.data(), stream);
            }

            std::vector<float> attn_pre_saved = pre_out;
            apply_hc_post_1214(comb_out.data(), post_out.data(), sub_out.data(), h.data());

            // FFN sublayer
            run_hc_pre(mj.ffn_hc_mix, mj.ffn_hc_scale, mj.ffn_hc_base,
                       h.data(), B_blk, pre_out, post_out, comb_out, h_in, stream);
            collapse_hc(h.data(), attn_pre_saved.data(), h_in);
            backend_->rmsnorm(h_in.data(), mj.ffn_norm.data(), B_blk, D, cfg_.norm_eps, norm_buf.data(), stream);

            const int E = cfg_.dspark_n_routed_experts;
            const int K_act = cfg_.dspark_n_activated_experts;
            std::vector<float> rlogits(static_cast<std::size_t>(B_blk) * E);
            backend_->linear_f32(norm_buf.data(), mj.gate_w.data(), B_blk, E, D, rlogits.data(), stream);
            std::vector<float> rw(static_cast<std::size_t>(B_blk) * K_act);
            std::vector<int32_t> ridx(static_cast<std::size_t>(B_blk) * K_act);
            backend_->moe_gate_topk(rlogits.data(), mj.gate_bias.empty() ? nullptr : mj.gate_bias.data(),
                                    B_blk, E, K_act, cfg_.route_scale, rw.data(), ridx.data(), stream);

            std::fill(sub_out.begin(), sub_out.end(), 0.0f);
            if (has_mtp_b2_ && cache_ != nullptr && b2_w1_bytes_ > 0) {
                const uint16_t mtp_layer_key = static_cast<uint16_t>(1000 + j);
                struct MtpAssign { int tok; float rw; int rank; };
                std::map<int, std::vector<MtpAssign>> groups;
                std::vector<uint16_t> prefetch_eids;
                for (int b = 0; b < B_blk; ++b) {
                    for (int k = 0; k < K_act; ++k) {
                        const int eid = ridx[static_cast<std::size_t>(b) * K_act + k];
                        auto& gvec = groups[eid];
                        if (gvec.empty()) {
                            prefetch_eids.push_back(static_cast<uint16_t>(eid));
                        }
                        gvec.push_back(MtpAssign{b, rw[static_cast<std::size_t>(b) * K_act + k], k});
                    }
                }
                std::future<void> prefetch_fut = std::async(std::launch::async, [&]() {
                    cache_->prefetch_batch(mtp_layer_key, prefetch_eids);
                });

                std::vector<float> so(static_cast<std::size_t>(B_blk) * D);
                if (!mj.shared_w1.w_q.empty() && !mj.shared_w2.w_q.empty() && !mj.shared_w3.w_q.empty()) {
                    backend_->shared_expert_fp8_swiglu(
                        norm_buf.data(), B_blk, D, FF,
                        mj.shared_w1.w_q.data(), mj.shared_w1.w_s.data(),
                        mj.shared_w2.w_q.data(), mj.shared_w2.w_s.data(),
                        mj.shared_w3.w_q.data(), mj.shared_w3.w_s.data(),
                        cfg_.swiglu_limit, so.data(), stream);
                } else {
                    std::vector<float> sg(static_cast<std::size_t>(B_blk) * FF);
                    std::vector<float> su(static_cast<std::size_t>(B_blk) * FF);
                    std::vector<float> sh(static_cast<std::size_t>(B_blk) * FF);
                    run_linear(mj.shared_w1, norm_buf.data(), B_blk, sg.data(), stream);
                    run_linear(mj.shared_w3, norm_buf.data(), B_blk, su.data(), stream);
                    for (std::size_t i = 0; i < sh.size(); ++i) sh[i] = swiglu_scalar(sg[i], su[i], cfg_.swiglu_limit);
                    run_linear(mj.shared_w2, sh.data(), B_blk, so.data(), stream);
                }

                prefetch_fut.get();

                struct HeldMtpTask {
                    const storage::ExpertEntry* entry = nullptr;
                    std::vector<float> x;
                    std::vector<float> rw;
                    std::vector<int> toks;
                };
                std::vector<HeldMtpTask> held;
                held.reserve(groups.size());
                std::vector<gpu::ComputeBackend::B2ExpertTask> tasks;
                tasks.reserve(groups.size());

                for (const auto& kv : groups) {
                    const int eid = kv.first;
                    const auto& grp = kv.second;
                    const int M_e = static_cast<int>(grp.size());
                    int min_rank = K_act;
                    for (int i = 0; i < M_e; ++i) {
                        if (grp[static_cast<std::size_t>(i)].rank < min_rank) {
                            min_rank = grp[static_cast<std::size_t>(i)].rank;
                        }
                    }
                    auto acq = cache_->acquire(mtp_layer_key, static_cast<uint16_t>(eid),
                                               min_rank, /*allow_substitute=*/false);
                    if (acq.entry && acq.entry->data && acq.entry->is_b2) {
                        HeldMtpTask ht;
                        ht.entry = acq.entry;
                        ht.x.resize(static_cast<std::size_t>(M_e) * D);
                        ht.rw.resize(static_cast<std::size_t>(M_e));
                        ht.toks.resize(static_cast<std::size_t>(M_e));
                        for (int i = 0; i < M_e; ++i) {
                            std::memcpy(ht.x.data() + static_cast<std::size_t>(i) * D,
                                        norm_buf.data() + static_cast<std::size_t>(grp[static_cast<std::size_t>(i)].tok) * D,
                                        static_cast<std::size_t>(D) * sizeof(float));
                            ht.rw[static_cast<std::size_t>(i)] = grp[static_cast<std::size_t>(i)].rw;
                            ht.toks[static_cast<std::size_t>(i)] = grp[static_cast<std::size_t>(i)].tok;
                        }
                        held.push_back(std::move(ht));
                    } else if (acq.entry) {
                        cache_->release(acq.entry);
                    }
                }
                for (const auto& ht : held) {
                    const uint8_t* base = ht.entry->data;
                    gpu::ComputeBackend::B2ExpertTask tk;
                    tk.b2_w1 = base;
                    tk.b2_w2 = base + b2_w1_bytes_;
                    tk.b2_w3 = base + b2_w1_bytes_ + b2_w2_bytes_;
                    tk.x = ht.x.data();
                    tk.route_w = ht.rw.data();
                    tk.tok_ids = ht.toks.data();
                    tk.M_e = static_cast<int>(ht.toks.size());
                    tasks.push_back(tk);
                }
                if (!tasks.empty()) {
                    backend_->expert_b2_swiglu_batch(tasks.data(), static_cast<int>(tasks.size()),
                                                     B_blk, D, FF, cfg_.swiglu_limit,
                                                     sub_out.data(), stream);
                }
                for (const auto& ht : held) {
                    cache_->release(ht.entry);
                }
                for (std::size_t i = 0; i < sub_out.size(); ++i) sub_out[i] += so[i];
            } else {
                if (st_index_) {
                    struct MtpAssign { int tok; float rw; };
                    std::map<int, std::vector<MtpAssign>> groups;
                    for (int b = 0; b < B_blk; ++b) {
                        for (int k = 0; k < K_act; ++k) {
                            groups[ridx[static_cast<std::size_t>(b) * K_act + k]].push_back(
                                MtpAssign{b, rw[static_cast<std::size_t>(b) * K_act + k]});
                        }
                    }
                    std::vector<float> bx, brw, bout;
                    for (const auto& kv : groups) {
                        const std::string ep = "mtp." + std::to_string(j) + ".ffn.experts." + std::to_string(kv.first);
                        auto tc1 = st_index_->get_tensor(ep + ".w1.weight");
                        auto ts1 = st_index_->get_tensor(ep + ".w1.scale");
                        auto tc2 = st_index_->get_tensor(ep + ".w2.weight");
                        auto ts2 = st_index_->get_tensor(ep + ".w2.scale");
                        auto tc3 = st_index_->get_tensor(ep + ".w3.weight");
                        auto ts3 = st_index_->get_tensor(ep + ".w3.scale");
                        if (!tc1.valid() || !ts1.valid() || !tc2.valid() || !ts2.valid() || !tc3.valid() || !ts3.valid()) continue;
                        const int M_e = static_cast<int>(kv.second.size());
                        bx.resize(static_cast<std::size_t>(M_e) * D);
                        brw.resize(static_cast<std::size_t>(M_e));
                        bout.resize(static_cast<std::size_t>(M_e) * D);
                        for (int i = 0; i < M_e; ++i) {
                            std::memcpy(bx.data() + static_cast<std::size_t>(i) * D,
                                        norm_buf.data() + static_cast<std::size_t>(kv.second[i].tok) * D,
                                        static_cast<std::size_t>(D) * sizeof(float));
                            brw[static_cast<std::size_t>(i)] = kv.second[i].rw;
                        }
                        backend_->expert_fp4_swiglu(bx.data(), M_e, D, FF,
                                                    tc1.ptr, ts1.ptr, tc2.ptr, ts2.ptr, tc3.ptr, ts3.ptr,
                                                    brw.data(), cfg_.swiglu_limit, bout.data(), stream);
                        for (int i = 0; i < M_e; ++i) {
                            float* ot = sub_out.data() + static_cast<std::size_t>(kv.second[i].tok) * D;
                            const float* bi = bout.data() + static_cast<std::size_t>(i) * D;
                            for (int d = 0; d < D; ++d) ot[d] += bi[d];
                        }
                    }
                }
                {
                    std::vector<float> so(static_cast<std::size_t>(B_blk) * D);
                    if (!mj.shared_w1.w_q.empty() && !mj.shared_w2.w_q.empty() && !mj.shared_w3.w_q.empty()) {
                        backend_->shared_expert_fp8_swiglu(
                            norm_buf.data(), B_blk, D, FF,
                            mj.shared_w1.w_q.data(), mj.shared_w1.w_s.data(),
                            mj.shared_w2.w_q.data(), mj.shared_w2.w_s.data(),
                            mj.shared_w3.w_q.data(), mj.shared_w3.w_s.data(),
                            cfg_.swiglu_limit, so.data(), stream);
                    } else {
                        std::vector<float> sg(static_cast<std::size_t>(B_blk) * FF);
                        std::vector<float> su(static_cast<std::size_t>(B_blk) * FF);
                        std::vector<float> sh(static_cast<std::size_t>(B_blk) * FF);
                        run_linear(mj.shared_w1, norm_buf.data(), B_blk, sg.data(), stream);
                        run_linear(mj.shared_w3, norm_buf.data(), B_blk, su.data(), stream);
                        for (std::size_t i = 0; i < sh.size(); ++i) sh[i] = swiglu_scalar(sg[i], su[i], cfg_.swiglu_limit);
                        run_linear(mj.shared_w2, sh.data(), B_blk, so.data(), stream);
                    }
                    for (std::size_t i = 0; i < sub_out.size(); ++i) sub_out[i] += so[i];
                }
            }
            apply_hc_post_1214(comb_out.data(), post_out.data(), sub_out.data(), h.data());
            cur_pre_mix = pre_out;
        }

        // 3. Final head + sequential Markov refinement + confidence score
        std::vector<float> x_fin;
        collapse_hc(h.data(), cur_pre_mix.data(), x_fin);
        backend_->rmsnorm(x_fin.data(), dw_last.norm.data(), B_blk, D, cfg_.norm_eps, norm_buf.data(), stream);
        const int V = cfg_.vocab_size;
        const int R = cfg_.dspark_markov_rank;
        std::vector<float> logits(static_cast<std::size_t>(B_blk) * V);
        run_linear(head_weight_, norm_buf.data(), B_blk, logits.data(), stream);

        out_tokens.resize(static_cast<std::size_t>(B_blk));
        out_conf.resize(static_cast<std::size_t>(B_blk));
        std::vector<float> bias(static_cast<std::size_t>(V));
        int32_t prev_tok = anchor_token;
        for (int i = 0; i < B_blk; ++i) {
            const float* memb = dw_last.markov_embed.data() + static_cast<std::size_t>(prev_tok) * R;
            backend_->linear_f32(memb, dw_last.markov_head.data(), 1, V, R, bias.data(), stream);
            float* lg = logits.data() + static_cast<std::size_t>(i) * V;
            int best_id = 0;
            float best_val = lg[0] + bias[0];
            for (int v = 1; v < V; ++v) {
                const float val = lg[v] + bias[v];
                if (val > best_val) {
                    best_val = val;
                    best_id = v;
                }
            }
            out_tokens[static_cast<std::size_t>(i)] = best_id;
            float conf = 0.5f;
            if (static_cast<int>(dw_last.conf_proj.size()) == D + R) {
                const float* xi = x_fin.data() + static_cast<std::size_t>(i) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(xi[d]) * dw_last.conf_proj[static_cast<std::size_t>(d)];
                for (int r = 0; r < R; ++r) dot += static_cast<double>(memb[r]) * dw_last.conf_proj[static_cast<std::size_t>(D + r)];
                conf = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
            }
            out_conf[static_cast<std::size_t>(i)] = conf;
            prev_tok = best_id;
        }
        state.dspark_pos = start_pos + 1;
        return;
    }

    const auto& dw = mtp_layers_[0];
    if (dw.routed_fp4.empty() || dw.markov_u.empty() || dw.markov_v.empty() || dw.conf_w.empty()) {
        out_tokens.clear();
        out_conf.clear();
        return;
    }
    const int D = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate_size;
    const int H = cfg_.n_heads;
    const int HD = cfg_.head_dim;
    const int RD = cfg_.qk_rope_head_dim;
    const int half_rd = RD / 2;
    const int B_blk = cfg_.dspark_block_size;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    auto& dkv = state.dspark_window_kv[0];

    const int n_tgt = std::max(1, static_cast<int>(cfg_.dspark_target_layer_ids.size()));

    auto project_anchor = [&](int32_t tok, const float* mh, std::vector<float>& out) {
        out.resize(static_cast<std::size_t>(D));
        const float* emb = embed_weight_.data() + static_cast<std::size_t>(tok) * D;
        if (mh && !dw.hidden_proj.empty()) {
            matmul_f32_nt(mh, dw.hidden_proj.data(), 1, D, n_tgt * D, out.data());
            for (int d = 0; d < D; ++d) out[static_cast<std::size_t>(d)] += emb[d];
        } else {
            std::memcpy(out.data(), emb, static_cast<std::size_t>(D) * sizeof(float));
        }
    };

    if (start_pos == 0) {
        std::vector<float> x(static_cast<std::size_t>(D));
        project_anchor(anchor_token, main_hidden, x);
        std::vector<float> xn(static_cast<std::size_t>(D));
        backend_->rmsnorm(x.data(), dw.attn_norm.data(), 1, D, cfg_.norm_eps, xn.data(), stream);
        std::vector<float> kv(static_cast<std::size_t>(HD));
        run_linear(dw.wkv, xn.data(), 1, kv.data(), stream);
        backend_->yarn_rope(kv.data(), rope_cos_.data(), rope_sin_.data(), 1, 1, 1, RD, HD, false, stream);
        std::memcpy(dkv.data(), kv.data(), static_cast<std::size_t>(HD) * sizeof(float));
        state.dspark_pos = 1;
        out_tokens.clear();
        out_conf.clear();
        return;
    }

    std::vector<float> h(static_cast<std::size_t>(B_blk) * D);
    {
        std::vector<float> x0;
        project_anchor(anchor_token, main_hidden, x0);
        std::memcpy(h.data(), x0.data(), static_cast<std::size_t>(D) * sizeof(float));
        for (int b = 1; b < B_blk; ++b) {
            const float* noise_emb = embed_weight_.data() +
                                     static_cast<std::size_t>(cfg_.dspark_noise_token_id) * D;
            std::memcpy(h.data() + static_cast<std::size_t>(b) * D, noise_emb,
                        static_cast<std::size_t>(D) * sizeof(float));
        }
    }

    std::vector<float> xn(static_cast<std::size_t>(B_blk) * D);
    backend_->rmsnorm(h.data(), dw.attn_norm.data(), B_blk, D, cfg_.norm_eps, xn.data(), stream);

    std::vector<float> q_a(static_cast<std::size_t>(B_blk) * cfg_.q_lora_rank);
    std::vector<float> q(static_cast<std::size_t>(B_blk) * H * HD);
    std::vector<float> kv_new(static_cast<std::size_t>(B_blk) * HD);
    run_linear(dw.wq_a, xn.data(), B_blk, q_a.data(), stream);
    backend_->rmsnorm(q_a.data(), dw.q_norm.data(), B_blk, cfg_.q_lora_rank, cfg_.norm_eps, q_a.data(), stream);
    run_linear(dw.wq_b, q_a.data(), B_blk, q.data(), stream);
    run_linear(dw.wkv, xn.data(), B_blk, kv_new.data(), stream);

    backend_->yarn_rope(q.data(),
                        rope_cos_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        rope_sin_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        1, B_blk, H, RD, HD, false, stream);
    backend_->yarn_rope(kv_new.data(),
                        rope_cos_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        rope_sin_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        1, B_blk, 1, RD, HD, false, stream);

    for (int b = 0; b < B_blk; ++b) {
        const int slot = (start_pos + b) % cfg_.window_size;
        std::memcpy(dkv.data() + static_cast<std::size_t>(slot) * HD,
                    kv_new.data() + static_cast<std::size_t>(b) * HD,
                    static_cast<std::size_t>(HD) * sizeof(float));
    }

    const int S_win = cfg_.window_size;
    std::vector<int32_t> topk_idxs(static_cast<std::size_t>(B_blk) * S_win, -1);
    for (int b = 0; b < B_blk; ++b) {
        const int cur_pos = start_pos + b;
        const int first_valid = std::max(0, cur_pos - S_win + 1);
        const int count = cur_pos - first_valid + 1;
        for (int j = 0; j < count; ++j) {
            topk_idxs[static_cast<std::size_t>(b) * S_win + j] = (cur_pos - j) % S_win;
        }
    }

    std::vector<float> attn_out(static_cast<std::size_t>(B_blk) * H * HD);
    backend_->sparse_attn(q.data(), dkv.data(), nullptr, topk_idxs.data(),
                          1, B_blk, H, HD, S_win, S_win, softmax_scale, attn_out.data(), stream);
    backend_->yarn_rope(attn_out.data(),
                        rope_cos_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        rope_sin_.data() + static_cast<std::size_t>(start_pos) * half_rd,
                        1, B_blk, H, RD, HD, true, stream);

    std::vector<float> o_lora(static_cast<std::size_t>(B_blk) * std::max(1, dw.wo_a.N));
    std::vector<float> sub_out(static_cast<std::size_t>(B_blk) * D);
    run_grouped_wo_a(dw.wo_a, attn_out.data(), B_blk, o_lora.data(), stream);
    run_linear(dw.wo_b, o_lora.data(), B_blk, sub_out.data(), stream);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += sub_out[i];

    backend_->rmsnorm(h.data(), dw.ffn_norm.data(), B_blk, D, cfg_.norm_eps, xn.data(), stream);
    const int E = cfg_.dspark_n_routed_experts;
    const int K_act = cfg_.dspark_n_activated_experts;
    std::vector<float> logits(static_cast<std::size_t>(B_blk) * E);
    matmul_f32_nt(xn.data(), dw.gate_w.data(), B_blk, E, D, logits.data());
    std::vector<float> rw(static_cast<std::size_t>(B_blk) * K_act);
    std::vector<int32_t> ridx(static_cast<std::size_t>(B_blk) * K_act);
    backend_->moe_gate_topk(logits.data(), dw.gate_bias.empty() ? nullptr : dw.gate_bias.data(),
                            B_blk, E, K_act, cfg_.route_scale, rw.data(), ridx.data(), stream);

    std::fill(sub_out.begin(), sub_out.end(), 0.0f);
    std::vector<float> exp_out(static_cast<std::size_t>(D));
    for (int b = 0; b < B_blk; ++b) {
        const float* xb = xn.data() + static_cast<std::size_t>(b) * D;
        float* ob = sub_out.data() + static_cast<std::size_t>(b) * D;
        for (int k = 0; k < K_act; ++k) {
            const int eid = ridx[static_cast<std::size_t>(b) * K_act + k];
            const float w = rw[static_cast<std::size_t>(b) * K_act + k];
            const auto& fe = dw.routed_fp4[static_cast<std::size_t>(eid)];
            backend_->expert_fp4_swiglu(xb, 1, D, FF,
                                        fe.w1_c.data(), fe.w1_s.data(),
                                        fe.w2_c.data(), fe.w2_s.data(),
                                        fe.w3_c.data(), fe.w3_s.data(),
                                        &w, cfg_.swiglu_limit, exp_out.data(), stream);
            for (int d = 0; d < D; ++d) ob[d] += exp_out[static_cast<std::size_t>(d)];
        }
    }
    {
        std::vector<float> sg(static_cast<std::size_t>(B_blk) * FF);
        std::vector<float> su(static_cast<std::size_t>(B_blk) * FF);
        std::vector<float> sh(static_cast<std::size_t>(B_blk) * FF);
        std::vector<float> so(static_cast<std::size_t>(B_blk) * D);
        run_linear(dw.shared_w1, xn.data(), B_blk, sg.data(), stream);
        run_linear(dw.shared_w3, xn.data(), B_blk, su.data(), stream);
        for (std::size_t i = 0; i < sh.size(); ++i) sh[i] = swiglu_scalar(sg[i], su[i], cfg_.swiglu_limit);
        run_linear(dw.shared_w2, sh.data(), B_blk, so.data(), stream);
        for (std::size_t i = 0; i < sub_out.size(); ++i) sub_out[i] += so[i];
    }
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += sub_out[i];

    std::vector<float> u_out(static_cast<std::size_t>(B_blk) * cfg_.dspark_markov_rank);
    std::vector<float> v_logits(static_cast<std::size_t>(B_blk) * cfg_.vocab_size);
    matmul_f32_nt(h.data(), dw.markov_u.data(), B_blk, cfg_.dspark_markov_rank, D, u_out.data());
    matmul_f32_nt(u_out.data(), dw.markov_v.data(), B_blk, cfg_.vocab_size, cfg_.dspark_markov_rank, v_logits.data());

    out_tokens.resize(static_cast<std::size_t>(B_blk));
    out_conf.resize(static_cast<std::size_t>(B_blk));
    for (int b = 0; b < B_blk; ++b) {
        const float* lg = v_logits.data() + static_cast<std::size_t>(b) * cfg_.vocab_size;
        int best_id = 0;
        float best_val = lg[0];
        for (int v = 1; v < cfg_.vocab_size; ++v) {
            if (lg[v] > best_val) {
                best_val = lg[v];
                best_id = v;
            }
        }
        out_tokens[static_cast<std::size_t>(b)] = best_id;

        const float* hb = h.data() + static_cast<std::size_t>(b) * D;
        double dot = static_cast<double>(dw.conf_b);
        for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(hb[d]) * static_cast<double>(dw.conf_w[static_cast<std::size_t>(d)]);
        }
        out_conf[static_cast<std::size_t>(b)] = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
    }

    state.dspark_pos = start_pos + B_blk;
}

}  // namespace promethevs::model
