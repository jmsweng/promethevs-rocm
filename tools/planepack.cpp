// planepack.cpp -- Pack HV41PLPK correction planes from safetensors + HV41B2PK.
//
// Usage: planepack --model-dir <dirs> --b2-pack <pack> --out <plane_pack> [options]

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "formats/b2_format.hpp"
#include "formats/plane_format.hpp"
#include "formats/safetensors.hpp"

namespace {

struct alignas(4096) PlanePackHeader {
    char     magic[8];            // "HV41PLPK"
    uint32_t version;             // 1
    uint32_t first_moe_layer;
    uint32_t num_moe_layers;
    uint32_t num_experts;
    uint32_t hidden_size;         // D
    uint32_t intermediate_size;   // FF
    uint64_t total_records;
    uint8_t  reserved[4096 - 40];
};
static_assert(sizeof(PlanePackHeader) == 4096, "PlanePackHeader must be 4096 bytes");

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

void* alloc_aligned_4k(size_t bytes) {
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, 4096, bytes) != 0) return nullptr;
    std::memset(ptr, 0, bytes);
    return ptr;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --model-dir <dirs> --b2-pack <pack> --out <plane_pack> [options]\n"
        "\n"
        "Options:\n"
        "  --model-dir <dirs>     Semicolon-separated safetensors directories\n"
        "  --b2-pack <path>       Input HV41B2PK pack file\n"
        "  --b2-index <path>      Input HV41B2IX index file (default: <b2-pack>.idx)\n"
        "  --codebook <path>      Optional 15x15x7 codebook file from plane_stats\n"
        "  --out <path>           Output HV41PLPK pack file\n"
        "  --index <path>         Output index file (default: <out>.idx)\n"
        "  --verify               Verify bit-exact restoration via hv41pl::restore_matrix\n"
        "  --help                 Show this help message\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string b2_pack_path;
    std::string b2_idx_path;
    std::string cb_path;
    std::string out_path;
    std::string idx_path;
    bool verify = false;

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
        } else if (arg == "--codebook" && i + 1 < argc) {
            cb_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--index" && i + 1 < argc) {
            idx_path = argv[++i];
        } else if (arg == "--verify") {
            verify = true;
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
    if (idx_path.empty()) idx_path = out_path + ".idx";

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
    B2PackHeader b2_hdr{};
    if (!pread_all(b2_fd, &b2_hdr, sizeof(b2_hdr), 0) ||
        std::memcmp(b2_hdr.magic, "HV41B2PK", 8) != 0) {
        std::fprintf(stderr, "Invalid HV41B2PK header\n");
        ::close(b2_fd);
        return 1;
    }

    int b2_ix_fd = ::open(b2_idx_path.c_str(), O_RDONLY);
    if (b2_ix_fd < 0) {
        std::perror("open b2_index");
        ::close(b2_fd);
        return 1;
    }
    B2IndexHeader b2_ix_hdr{};
    if (!pread_all(b2_ix_fd, &b2_ix_hdr, sizeof(b2_ix_hdr), 0) ||
        std::memcmp(b2_ix_hdr.magic, "HV41B2IX", 8) != 0) {
        std::fprintf(stderr, "Invalid HV41B2IX header\n");
        ::close(b2_ix_fd);
        ::close(b2_fd);
        return 1;
    }
    std::vector<B2IndexEntry> b2_entries(b2_ix_hdr.count);
    if (b2_ix_hdr.count > 0 &&
        !pread_all(b2_ix_fd, b2_entries.data(),
                   b2_entries.size() * sizeof(B2IndexEntry), sizeof(b2_ix_hdr))) {
        std::fprintf(stderr, "Failed to read HV41B2IX entries\n");
        ::close(b2_ix_fd);
        ::close(b2_fd);
        return 1;
    }
    ::close(b2_ix_fd);

    hv41pl::Codebook cb{};
    if (!cb_path.empty()) {
        int cb_fd = ::open(cb_path.c_str(), O_RDONLY);
        if (cb_fd < 0) {
            std::perror("open codebook");
            ::close(b2_fd);
            return 1;
        }
        // Load codebook bytes if compatible, or fall back gracefully.
        struct stat st_cb{};
        if (::fstat(cb_fd, &st_cb) == 0 && static_cast<size_t>(st_cb.st_size) >= sizeof(cb)) {
            pread_all(cb_fd, &cb, sizeof(cb), 0);
        }
        ::close(cb_fd);
    }

    int out_fd = ::open(out_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        std::perror("open out_path");
        ::close(b2_fd);
        return 1;
    }

    PlanePackHeader* hdr = static_cast<PlanePackHeader*>(alloc_aligned_4k(sizeof(PlanePackHeader)));
    uint8_t* b2_rec = static_cast<uint8_t*>(alloc_aligned_4k(b2_hdr.expert_record_bytes));
    if (!hdr || !b2_rec) {
        std::fprintf(stderr, "posix_memalign failed\n");
        ::close(out_fd);
        ::close(b2_fd);
        return 1;
    }

    std::memcpy(hdr->magic, "HV41PLPK", 8);
    hdr->version = 1;
    hdr->first_moe_layer = b2_hdr.first_moe_layer;
    hdr->num_moe_layers = b2_hdr.num_moe_layers;
    hdr->num_experts = b2_hdr.num_experts;
    hdr->hidden_size = b2_hdr.hidden_size;
    hdr->intermediate_size = b2_hdr.intermediate_size;
    hdr->total_records = b2_entries.size();

    if (!pwrite_all(out_fd, hdr, sizeof(PlanePackHeader), 0)) {
        std::perror("pwrite PlanePackHeader");
        std::free(hdr);
        std::free(b2_rec);
        ::close(out_fd);
        ::close(b2_fd);
        return 1;
    }

    const char* proj_names[3] = {"gate_proj", "down_proj", "up_proj"};
    const uint32_t D = b2_hdr.hidden_size;
    const uint32_t FF = b2_hdr.intermediate_size;
    const uint32_t proj_N[3] = {FF, D, FF};
    const uint32_t proj_K[3] = {D, FF, D};
    const uint64_t proj_b2_bytes[3] = {
        b2_hdr.w1_section_bytes, b2_hdr.w2_section_bytes, b2_hdr.w3_section_bytes
    };

    std::vector<PlaneIndexEntry> pl_entries;
    pl_entries.reserve(b2_entries.size());
    off_t cur_off = sizeof(PlanePackHeader);

    std::vector<uint8_t> rq_codes;
    std::vector<uint8_t> pl_sec;
    std::vector<uint8_t> restored_codes;

    for (const auto& e : b2_entries) {
        if (!pread_all(b2_fd, b2_rec, b2_hdr.expert_record_bytes, static_cast<off_t>(e.offset))) {
            std::fprintf(stderr, "pread b2 failed at layer=%u expert=%u\n", e.layer, e.expert);
            std::free(hdr);
            std::free(b2_rec);
            ::close(out_fd);
            ::close(b2_fd);
            return 1;
        }

        PlaneIndexEntry pe{};
        pe.layer = e.layer;
        pe.expert = e.expert;
        pe.offset = static_cast<uint64_t>(cur_off);

        size_t b2_off = 0;
        uint64_t sec_sizes[3] = {0, 0, 0};

        for (uint32_t m = 0; m < 3; ++m) {
            std::string tname = "model.layers." + std::to_string(e.layer) +
                                ".mlp.experts." + std::to_string(e.expert) + "." +
                                proj_names[m] + ".weight";
            auto orig = st.get_tensor(tname);
            if (!orig.valid()) {
                std::fprintf(stderr, "Missing tensor: %s\n", tname.c_str());
                std::free(hdr);
                std::free(b2_rec);
                ::close(out_fd);
                ::close(b2_fd);
                return 1;
            }

            const uint32_t N = proj_N[m];
            const uint32_t K = proj_K[m];
            const size_t code_bytes = static_cast<size_t>(N) * (K / 2);

            rq_codes.resize(code_bytes);
            if (hv41b2::decode_matrix(b2_rec + b2_off, proj_b2_bytes[m], N, K,
                                      rq_codes.data(), nullptr) != 0) {
                std::fprintf(stderr, "decode_matrix failed at layer=%u expert=%u m=%u\n",
                             e.layer, e.expert, m);
                std::free(hdr);
                std::free(b2_rec);
                ::close(out_fd);
                ::close(b2_fd);
                return 1;
            }

            std::string sname = "model.layers." + std::to_string(e.layer) +
                                ".mlp.experts." + std::to_string(e.expert) + "." +
                                proj_names[m] + ".scale";
            auto orig_s = st.get_tensor(sname);
            std::vector<uint8_t> fallback_scales;
            const uint8_t* scales_ptr = nullptr;
            if (orig_s.valid()) {
                scales_ptr = orig_s.ptr;
            } else {
                fallback_scales.assign(static_cast<size_t>(N) * (K / 32), 127);
                scales_ptr = fallback_scales.data();
            }

            pl_sec.clear();
            if (hv41pl::encode_section(orig.ptr, scales_ptr, b2_rec + b2_off,
                                       N, K, true, e.layer, e.expert, m,
                                       pl_sec, cb) != 0) {
                std::fprintf(stderr, "hv41pl::encode_section failed at layer=%u expert=%u m=%u\n",
                             e.layer, e.expert, m);
                std::free(hdr);
                std::free(b2_rec);
                ::close(out_fd);
                ::close(b2_fd);
                return 1;
            }

            if (verify) {
                restored_codes.resize(code_bytes);
                std::vector<uint8_t> restored_scales(static_cast<size_t>(N) * (K / 32));
                if (hv41pl::restore_matrix(b2_rec + b2_off, pl_sec.data(),
                                           N, K, restored_codes.data(),
                                           restored_scales.data(), 0, true, &cb) != 0 ||
                    std::memcmp(restored_codes.data(), orig.ptr, code_bytes) != 0) {
                    std::fprintf(stderr, "Bit-exact restore verification failed at layer=%u expert=%u m=%u\n",
                                 e.layer, e.expert, m);
                    std::free(hdr);
                    std::free(b2_rec);
                    ::close(out_fd);
                    ::close(b2_fd);
                    return 1;
                }
            }

            if (!pwrite_all(out_fd, pl_sec.data(), pl_sec.size(), cur_off)) {
                std::perror("pwrite plane section");
                std::free(hdr);
                std::free(b2_rec);
                ::close(out_fd);
                ::close(b2_fd);
                return 1;
            }
            sec_sizes[m] = pl_sec.size();
            cur_off += static_cast<off_t>(pl_sec.size());
            b2_off += proj_b2_bytes[m];
        }

        pe.w1_bytes = sec_sizes[0];
        pe.w2_bytes = sec_sizes[1];
        pe.w3_bytes = sec_sizes[2];
        pl_entries.push_back(pe);
    }

    int idx_fd = ::open(idx_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (idx_fd < 0) {
        std::perror("open idx_path");
        std::free(hdr);
        std::free(b2_rec);
        ::close(out_fd);
        ::close(b2_fd);
        return 1;
    }
    PlaneIndexHeader ix_hdr{};
    std::memcpy(ix_hdr.magic, "HV41PLIX", 8);
    ix_hdr.version = 1;
    ix_hdr.count = static_cast<uint32_t>(pl_entries.size());
    bool ix_ok = pwrite_all(idx_fd, &ix_hdr, sizeof(ix_hdr), 0) &&
                 pwrite_all(idx_fd, pl_entries.data(),
                            pl_entries.size() * sizeof(PlaneIndexEntry), sizeof(ix_hdr));
    ::close(idx_fd);
    std::free(hdr);
    std::free(b2_rec);
    ::close(out_fd);
    ::close(b2_fd);

    if (!ix_ok) {
        std::perror("pwrite plane index");
        return 1;
    }

    std::printf("Packed %zu correction-plane records -> %s (%s)\n",
                pl_entries.size(), out_path.c_str(), idx_path.c_str());
    return 0;
}
