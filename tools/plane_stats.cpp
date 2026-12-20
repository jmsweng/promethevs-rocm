// plane_stats.cpp -- Learn a 15x15x7 margin-indexed offset codebook (HV41CB02)
// compatible with hv41pl::Codebook from FP4 experts + paired b2v1 records.
//
// Usage: plane_stats --model-dir <dirs> --b2-pack <pack> --b2-index <idx> --out <cb>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "formats/b2_format.hpp"
#include "formats/plane_format.hpp"
#include "formats/safetensors.hpp"

namespace {

struct B2PackHeader {
    char     magic[8];
    uint32_t version;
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

struct B2IndexHeader {
    char     magic[8];
    uint32_t version;
    uint32_t count;
};

struct B2IndexEntry {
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
    hv41pl::Codebook cb;            // exact 15x15x7 int8_t top7[a][b][7]
};

bool pread_all(int fd, void* buf, size_t len, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t r = ::pread(fd, p + got, len - got, offset + static_cast<off_t>(got));
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_all(int fd, const void* buf, size_t len, off_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < len) {
        ssize_t w = ::pwrite(fd, p + written, len - written, offset + static_cast<off_t>(written));
        if (w <= 0) return false;
        written += static_cast<size_t>(w);
    }
    return true;
}

promethevs::fmt::TensorView find_weight_tensor(const promethevs::fmt::SafetensorsIndex& st,
                                               uint32_t layer, uint32_t exp, uint32_t m,
                                               std::string& tried_name) {
    static const char* kNames1214[3] = {"w1", "w2", "w3"};
    static const char* kNamesLegacy[3] = {"gate_proj", "down_proj", "up_proj"};

    tried_name = "layers." + std::to_string(layer) +
                 ".ffn.experts." + std::to_string(exp) + "." + kNames1214[m] + ".weight";
    auto tv = st.get_tensor(tried_name);
    if (tv.valid()) return tv;

    std::string legacy = "model.layers." + std::to_string(layer) +
                         ".mlp.experts." + std::to_string(exp) + "." + kNamesLegacy[m] + ".weight";
    return st.get_tensor(legacy);
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --model-dir <dirs> --b2-pack <pack> --out <codebook> [options]\n"
        "\n"
        "Options:\n"
        "  --model-dir <dirs>     Semicolon-separated safetensors directories\n"
        "  --b2-pack <path>       Input HV41B2PK pack file\n"
        "  --b2-index <path>      Input HV41B2IX index file (default: <b2-pack>.idx)\n"
        "  --out <path>           Output HV41CB02 15x15x7 codebook file\n"
        "  --samples <N>          Max number of expert records to sample (default: 64)\n"
        "  --help                 Show this help message\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string b2_pack_path;
    std::string b2_idx_path;
    std::string out_path;
    uint32_t max_samples = 64;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model-dir" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (arg == "--b2-pack" && i + 1 < argc) {
            b2_pack_path = argv[++i];
        } else if (arg == "--b2-index" && i + 1 < argc) {
            b2_idx_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--samples" && i + 1 < argc) {
            max_samples = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_dir.empty() || b2_pack_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "Error: --model-dir, --b2-pack, and --out are required.\n");
        print_usage(argv[0]);
        return 1;
    }
    if (b2_idx_path.empty()) b2_idx_path = b2_pack_path + ".idx";

    promethevs::fmt::SafetensorsIndex st;
    std::string err;
    if (!st.open(model_dir, "model.safetensors.index.json", &err)) {
        std::fprintf(stderr, "SafetensorsIndex error: %s\n", err.c_str());
        return 1;
    }

    int b2_fd = ::open(b2_pack_path.c_str(), O_RDONLY);
    if (b2_fd < 0) {
        std::perror("open b2_pack");
        return 1;
    }
    B2PackHeader hdr{};
    if (!pread_all(b2_fd, &hdr, sizeof(hdr), 0) || std::memcmp(hdr.magic, "HV41B2PK", 8) != 0) {
        std::fprintf(stderr, "Invalid HV41B2PK header in %s\n", b2_pack_path.c_str());
        ::close(b2_fd);
        return 1;
    }

    int idx_fd = ::open(b2_idx_path.c_str(), O_RDONLY);
    if (idx_fd < 0) {
        std::perror("open b2_index");
        ::close(b2_fd);
        return 1;
    }
    B2IndexHeader ix_hdr{};
    if (!pread_all(idx_fd, &ix_hdr, sizeof(ix_hdr), 0) ||
        std::memcmp(ix_hdr.magic, "HV41B2IX", 8) != 0) {
        std::fprintf(stderr, "Invalid HV41B2IX header in %s\n", b2_idx_path.c_str());
        ::close(idx_fd);
        ::close(b2_fd);
        return 1;
    }
    std::vector<B2IndexEntry> entries(ix_hdr.count);
    if (ix_hdr.count > 0 &&
        !pread_all(idx_fd, entries.data(), entries.size() * sizeof(B2IndexEntry), sizeof(ix_hdr))) {
        std::fprintf(stderr, "Failed to read b2 index entries\n");
        ::close(idx_fd);
        ::close(b2_fd);
        return 1;
    }
    ::close(idx_fd);

    const uint32_t nsamples = std::min<uint32_t>(max_samples, static_cast<uint32_t>(entries.size()));
    const size_t stride = (nsamples > 0 && entries.size() > nsamples)
                              ? (entries.size() / nsamples)
                              : 1;

    void* raw_rec = nullptr;
    if (::posix_memalign(&raw_rec, 4096, hdr.expert_record_bytes) != 0) {
        std::fprintf(stderr, "posix_memalign failed\n");
        ::close(b2_fd);
        return 1;
    }
    uint8_t* rec_buf = static_cast<uint8_t*>(raw_rec);

    // counts[a][b][delta + 14] for margins a,b in [0..14] and delta in [-14..+14].
    static uint64_t counts[15][15][29] = {};
    std::memset(counts, 0, sizeof(counts));

    const uint32_t D = hdr.hidden_size;
    const uint32_t FF = hdr.intermediate_size;
    const uint32_t proj_N[3] = {FF, D, FF};
    const uint32_t proj_K[3] = {D, FF, D};
    const uint64_t proj_bytes[3] = {
        hdr.w1_section_bytes, hdr.w2_section_bytes, hdr.w3_section_bytes
    };

    uint32_t used = 0;
    for (size_t idx = 0; idx < entries.size() && used < nsamples; idx += stride, ++used) {
        const auto& e = entries[idx];
        if (!pread_all(b2_fd, rec_buf, hdr.expert_record_bytes, static_cast<off_t>(e.offset))) {
            std::fprintf(stderr, "pread failed at layer=%u expert=%u\n", e.layer, e.expert);
            std::free(rec_buf);
            ::close(b2_fd);
            return 1;
        }

        size_t sec_off = 0;
        for (uint32_t m = 0; m < 3; ++m) {
            std::string tried_name;
            auto orig = find_weight_tensor(st, e.layer, e.expert, m, tried_name);
            if (!orig.valid()) {
                std::fprintf(stderr, "Missing tensor: %s (and legacy alias)\n", tried_name.c_str());
                std::free(rec_buf);
                ::close(b2_fd);
                return 1;
            }
            const uint32_t N = proj_N[m];
            const uint32_t K = proj_K[m];
            const uint32_t ngroups = N / 8;
            const uint32_t ncb = K / 32;
            const size_t kh = K / 2;
            const uint8_t* b2sec = rec_buf + sec_off;
            const uint8_t* b2meta_base = b2sec + hv41b2::code_bytes(N, K);

#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                uint64_t local_counts[15][15][29] = {};
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                for (long g = 0; g < static_cast<long>(ngroups); ++g) {
                    for (uint32_t cb_idx = 0; cb_idx < ncb; ++cb_idx) {
                        const uint32_t t = static_cast<uint32_t>(g) * ncb + cb_idx;
                        const uint8_t* b2_ctile = b2sec + static_cast<size_t>(t) * hv41b2::CODES_PER_TILE;
                        const uint8_t* b2_mtile = b2meta_base + static_cast<size_t>(t) * hv41b2::META_PER_TILE;

                        uint32_t ranks[8];
                        hv41b2::unpack_ranks(b2_mtile, ranks);
                        for (uint32_t r = 0; r < 8; ++r) {
                            const uint32_t rk = ranks[r];
                            if (rk >= hv41b2::NSUB) continue;
                            const uint16_t* gi = hv41b2::g_subsets.gi[rk];

                            uint8_t levels[32];
                            hv41b2::unpack_levels(b2_ctile + r * 8, levels);

                            const uint32_t row = static_cast<uint32_t>(g) * 8 + r;
                            const uint8_t* srow = orig.ptr + static_cast<size_t>(row) * kh +
                                                  static_cast<size_t>(cb_idx) * 16;

                            for (int i = 0; i < 16; ++i) {
                                const uint8_t byte = srow[i];
                                const int g_targets[2] = {
                                    hv41rq::CGIDX[byte & 0xFu],
                                    hv41rq::CGIDX[byte >> 4]
                                };
                                for (int s = 0; s < 2; ++s) {
                                    const int lv = levels[2 * i + s];
                                    const int c_g = static_cast<int>(gi[lv]);
                                    const int lo = (lv == 0) ? 0 : static_cast<int>(gi[lv - 1]) + 1;
                                    const int hi = (lv == 3) ? 14 : static_cast<int>(gi[lv + 1]) - 1;
                                    const int a = c_g - lo;
                                    const int b = hi - c_g;
                                    const int delta = g_targets[s] - c_g;
                                    if (a >= 0 && a < 15 && b >= 0 && b < 15 &&
                                        delta >= -a && delta <= b) {
                                        ++local_counts[a][b][delta + 14];
                                    }
                                }
                            }
                        }
                    }
                }
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    for (int a = 0; a < 15; ++a)
                        for (int b = 0; b < 15; ++b)
                            for (int d = 0; d < 29; ++d)
                                counts[a][b][d] += local_counts[a][b][d];
                }
            }
            sec_off += proj_bytes[m];
        }

        if ((used + 1) % 8 == 0) {
            st.release_shards();
        }
    }

    st.release_shards();
    std::free(rec_buf);
    ::close(b2_fd);

    CodebookDisk disk{};
    std::memcpy(disk.magic, "HV41CB02", 8);
    disk.version = 2;
    disk.samples_used = used;

    for (int a = 0; a < 15; ++a) {
        for (int b = 0; b < 15; ++b) {
            std::array<std::pair<uint64_t, int8_t>, 29> cands{};
            int n = 0;
            for (int d = -a; d <= b; ++d) {
                cands[n++] = {counts[a][b][d + 14], static_cast<int8_t>(d)};
            }
            std::sort(cands.begin(), cands.begin() + n,
                      [](const auto& x, const auto& y) {
                          if (x.first != y.first) return x.first > y.first;
                          const int ax = std::abs(static_cast<int>(x.second));
                          const int ay = std::abs(static_cast<int>(y.second));
                          if (ax != ay) return ax < ay;
                          return x.second > y.second;
                      });
            int k = 0;
            for (; k < n && k < 7; ++k) {
                disk.cb.top7[a][b][k] = cands[k].second;
            }
            for (; k < 7; ++k) {
                disk.cb.top7[a][b][k] = 99;
            }
        }
    }

    int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        std::perror("open out_path");
        return 1;
    }
    bool ok = pwrite_all(out_fd, &disk, sizeof(disk), 0);
    ::close(out_fd);
    if (!ok) {
        std::perror("pwrite codebook");
        return 1;
    }

    std::printf("Learned HV41CB02 15x15x7 codebook from %u expert samples -> %s\n",
                used, out_path.c_str());
    return 0;
}
