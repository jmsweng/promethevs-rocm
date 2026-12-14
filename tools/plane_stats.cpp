// plane_stats.cpp -- Learn a 15x15x7 offset codebook from FP4 experts + b2 records.
//
// Usage: plane_stats --model-dir <dirs> --b2-pack <pack> --b2-index <idx> --out <cb>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "formats/b2_format.hpp"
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

struct CodebookFile {
    char     magic[8];          // "HV41CB01"
    uint32_t version;           // 1
    uint32_t samples_used;
    uint64_t counts[15][15][7]; // [prev_rq_gi][curr_rq_gi][delta + 3] for delta in [-3..+3]
    int8_t   top3[15][15][3];   // top 3 offsets in [-3..+3] (0 if none)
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

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --model-dir <dirs> --b2-pack <pack> --out <codebook> [options]\n"
        "\n"
        "Options:\n"
        "  --model-dir <dirs>     Semicolon-separated safetensors directories\n"
        "  --b2-pack <path>       Input HV41B2PK pack file\n"
        "  --b2-index <path>      Input HV41B2IX index file (default: <b2-pack>.idx)\n"
        "  --out <path>           Output 15x15x7 codebook file\n"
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

    CodebookFile cb{};
    std::memcpy(cb.magic, "HV41CB01", 8);
    cb.version = 1;

    const char* proj_names[3] = {"gate_proj", "down_proj", "up_proj"};
    const uint32_t D = hdr.hidden_size;
    const uint32_t FF = hdr.intermediate_size;
    const uint32_t proj_N[3] = {FF, D, FF};
    const uint32_t proj_K[3] = {D, FF, D};
    const uint64_t proj_bytes[3] = {
        hdr.w1_section_bytes, hdr.w2_section_bytes, hdr.w3_section_bytes
    };

    std::vector<uint8_t> rq_codes;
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
            std::string tname = "model.layers." + std::to_string(e.layer) +
                                ".mlp.experts." + std::to_string(e.expert) + "." +
                                proj_names[m] + ".weight";
            auto orig = st.get_tensor(tname);
            if (!orig.valid()) {
                std::fprintf(stderr, "Missing tensor: %s\n", tname.c_str());
                std::free(rec_buf);
                ::close(b2_fd);
                return 1;
            }
            const size_t nbytes = static_cast<size_t>(proj_N[m]) * (proj_K[m] / 2);
            rq_codes.resize(nbytes);
            if (hv41b2::decode_matrix(rec_buf + sec_off, proj_bytes[m], proj_N[m], proj_K[m],
                                      rq_codes.data(), nullptr) != 0) {
                std::fprintf(stderr, "decode_matrix failed at layer=%u expert=%u m=%u\n",
                             e.layer, e.expert, m);
                std::free(rec_buf);
                ::close(b2_fd);
                return 1;
            }

            const uint32_t rows = proj_N[m];
            const size_t kh = proj_K[m] / 2;

            #pragma omp parallel
            {
                uint64_t local_counts[15][15][7] = {};
                #pragma omp for schedule(static) nowait
                for (long r = 0; r < static_cast<long>(rows); ++r) {
                    const uint8_t* o_row = orig.ptr + static_cast<size_t>(r) * kh;
                    const uint8_t* q_row = rq_codes.data() + static_cast<size_t>(r) * kh;
                    int prev_gi = 7;  // start each row with zero grid context
                    for (size_t c = 0; c < kh; ++c) {
                        const uint8_t ob = o_row[c];
                        const uint8_t qb = q_row[c];
                        const int o0 = hv41rq::CGIDX[ob & 0xFu];
                        const int q0 = hv41rq::CGIDX[qb & 0xFu];
                        const int d0 = o0 - q0;
                        if (d0 >= -3 && d0 <= 3) {
                            ++local_counts[prev_gi][q0][d0 + 3];
                        }
                        prev_gi = q0;

                        const int o1 = hv41rq::CGIDX[ob >> 4];
                        const int q1 = hv41rq::CGIDX[qb >> 4];
                        const int d1 = o1 - q1;
                        if (d1 >= -3 && d1 <= 3) {
                            ++local_counts[prev_gi][q1][d1 + 3];
                        }
                        prev_gi = q1;
                    }
                }
                #pragma omp critical
                {
                    for (int a = 0; a < 15; ++a)
                        for (int b = 0; b < 15; ++b)
                            for (int d = 0; d < 7; ++d)
                                cb.counts[a][b][d] += local_counts[a][b][d];
                }
            }
            sec_off += proj_bytes[m];
        }
    }

    cb.samples_used = used;
    std::free(rec_buf);
    ::close(b2_fd);

    // Derive top-3 non-zero offsets for each (prev_rq_gi, curr_rq_gi) pair.
    for (int a = 0; a < 15; ++a) {
        for (int b = 0; b < 15; ++b) {
            std::array<std::pair<uint64_t, int8_t>, 6> cands{};
            int n = 0;
            for (int d = -3; d <= 3; ++d) {
                if (d == 0) continue;
                cands[n++] = {cb.counts[a][b][d + 3], static_cast<int8_t>(d)};
            }
            std::sort(cands.begin(), cands.end(),
                      [](const auto& x, const auto& y) { return x.first > y.first; });
            for (int k = 0; k < 3; ++k) {
                cb.top3[a][b][k] = (cands[k].first > 0) ? cands[k].second : 0;
            }
        }
    }

    int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        std::perror("open out_path");
        return 1;
    }
    bool ok = pwrite_all(out_fd, &cb, sizeof(cb), 0);
    ::close(out_fd);
    if (!ok) {
        std::perror("pwrite codebook");
        return 1;
    }

    std::printf("Learned 15x15x7 codebook from %u expert samples -> %s\n", used, out_path.c_str());
    return 0;
}
