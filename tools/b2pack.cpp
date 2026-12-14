// b2pack.cpp -- Pack routed MoE FP4 experts from safetensors into HV41B2PK + index.
//
// Usage: b2pack --model-dir <dirs> --out <pack_file> [options]

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "formats/b2_format.hpp"
#include "formats/safetensors.hpp"

namespace {

struct alignas(4096) B2PackHeader {
    char     magic[8];            // "HV41B2PK"
    uint32_t version;             // 1
    uint32_t first_moe_layer;
    uint32_t num_moe_layers;
    uint32_t num_experts;
    uint32_t hidden_size;         // D
    uint32_t intermediate_size;   // FF
    uint64_t w1_section_bytes;
    uint64_t w2_section_bytes;
    uint64_t w3_section_bytes;
    uint64_t expert_record_bytes;
    uint64_t total_records;
    uint8_t  reserved[4096 - 72];
};
static_assert(sizeof(B2PackHeader) == 4096, "B2PackHeader must be 4096 bytes");

struct B2IndexHeader {
    char     magic[8];  // "HV41B2IX"
    uint32_t version;   // 1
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

void* alloc_aligned_4k(size_t bytes) {
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, 4096, bytes) != 0) return nullptr;
    std::memset(ptr, 0, bytes);
    return ptr;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --model-dir <dirs> --out <pack_file> [options]\n"
        "\n"
        "Options:\n"
        "  --model-dir <dirs>     Semicolon-separated safetensors directories\n"
        "  --out <path>           Output HV41B2PK pack file\n"
        "  --index <path>         Output index file (default: <out>.idx)\n"
        "  --first-layer <N>      First MoE layer index (default: 0)\n"
        "  --layers <N>           Number of MoE layers (default: 1)\n"
        "  --experts <N>          Number of experts per layer (default: 256)\n"
        "  --hidden <D>           Hidden dimension D (default: 5120)\n"
        "  --intermediate <FF>    Intermediate dimension FF (default: 2304)\n"
        "  --verify               Read back and verify every written section\n"
        "  --help                 Show this help message\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string out_path;
    std::string idx_path;
    uint32_t first_layer = 0;
    uint32_t num_layers = 1;
    uint32_t num_experts = 256;
    uint32_t D = 5120;
    uint32_t FF = 2304;
    bool verify = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model-dir" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--index" && i + 1 < argc) {
            idx_path = argv[++i];
        } else if (arg == "--first-layer" && i + 1 < argc) {
            first_layer = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--layers" && i + 1 < argc) {
            num_layers = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--experts" && i + 1 < argc) {
            num_experts = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--hidden" && i + 1 < argc) {
            D = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--intermediate" && i + 1 < argc) {
            FF = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--verify") {
            verify = true;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_dir.empty() || out_path.empty()) {
        std::fprintf(stderr, "Error: --model-dir and --out are required.\n");
        print_usage(argv[0]);
        return 1;
    }
    if (D % 32 != 0 || FF % 32 != 0 || D % 8 != 0 || FF % 8 != 0) {
        std::fprintf(stderr, "Error: D (%u) and FF (%u) must be multiples of 32.\n", D, FF);
        return 1;
    }
    if (idx_path.empty()) idx_path = out_path + ".idx";

    promethevs::fmt::SafetensorsIndex st;
    std::string err;
    if (!st.open(model_dir, "model.safetensors.index.json", &err)) {
        std::fprintf(stderr, "SafetensorsIndex error: %s\n", err.c_str());
        return 1;
    }

    const size_t w1_bytes = hv41b2::section_bytes(FF, D);
    const size_t w2_bytes = hv41b2::section_bytes(D, FF);
    const size_t w3_bytes = hv41b2::section_bytes(FF, D);
    const size_t rec_bytes = w1_bytes + w2_bytes + w3_bytes;

    int out_fd = ::open(out_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        std::perror("open out_path");
        return 1;
    }

    B2PackHeader* hdr = static_cast<B2PackHeader*>(alloc_aligned_4k(sizeof(B2PackHeader)));
    uint8_t* rec_buf = static_cast<uint8_t*>(alloc_aligned_4k(rec_bytes));
    if (!hdr || !rec_buf) {
        std::fprintf(stderr, "posix_memalign failed\n");
        ::close(out_fd);
        return 1;
    }

    std::memcpy(hdr->magic, "HV41B2PK", 8);
    hdr->version = 1;
    hdr->first_moe_layer = first_layer;
    hdr->num_moe_layers = num_layers;
    hdr->num_experts = num_experts;
    hdr->hidden_size = D;
    hdr->intermediate_size = FF;
    hdr->w1_section_bytes = w1_bytes;
    hdr->w2_section_bytes = w2_bytes;
    hdr->w3_section_bytes = w3_bytes;
    hdr->expert_record_bytes = rec_bytes;
    hdr->total_records = static_cast<uint64_t>(num_layers) * num_experts;

    if (!pwrite_all(out_fd, hdr, sizeof(B2PackHeader), 0)) {
        std::perror("pwrite header");
        std::free(hdr);
        std::free(rec_buf);
        ::close(out_fd);
        return 1;
    }

    std::vector<B2IndexEntry> entries;
    entries.reserve(static_cast<size_t>(hdr->total_records));

    uint64_t total_blocks = 0;
    uint64_t total_changed = 0;
    off_t cur_off = sizeof(B2PackHeader);

    const char* proj_names[3] = {"gate_proj", "down_proj", "up_proj"};
    const uint32_t proj_N[3] = {FF, D, FF};
    const uint32_t proj_K[3] = {D, FF, D};
    const size_t proj_bytes[3] = {w1_bytes, w2_bytes, w3_bytes};

    for (uint32_t li = 0; li < num_layers; ++li) {
        const uint32_t layer = first_layer + li;
        for (uint32_t exp = 0; exp < num_experts; ++exp) {
            size_t sec_off = 0;
            for (uint32_t m = 0; m < 3; ++m) {
                std::string base = "model.layers." + std::to_string(layer) +
                                   ".mlp.experts." + std::to_string(exp) + "." + proj_names[m];
                auto w_view = st.get_tensor(base + ".weight");
                if (!w_view.valid()) {
                    std::fprintf(stderr, "Missing tensor: %s.weight\n", base.c_str());
                    std::free(hdr);
                    std::free(rec_buf);
                    ::close(out_fd);
                    return 1;
                }
                const size_t expected_code_bytes =
                    static_cast<size_t>(proj_N[m]) * (proj_K[m] / 2);
                if (w_view.nbytes != expected_code_bytes) {
                    std::fprintf(stderr, "Size mismatch for %s.weight: got %zu, expected %zu\n",
                                 base.c_str(), w_view.nbytes, expected_code_bytes);
                    std::free(hdr);
                    std::free(rec_buf);
                    ::close(out_fd);
                    return 1;
                }

                auto s_view = st.get_tensor(base + ".weight_scale_inv");
                if (!s_view.valid()) s_view = st.get_tensor(base + ".weight_scale");
                const uint8_t* scales_ptr = nullptr;
                const size_t expected_scale_bytes =
                    static_cast<size_t>(proj_N[m]) * (proj_K[m] / 32);
                if (s_view.valid() && s_view.nbytes == expected_scale_bytes) {
                    scales_ptr = s_view.ptr;
                }

                hv41b2::EncodeStats stats;
                if (hv41b2::encode_matrix(w_view.ptr, scales_ptr, proj_N[m], proj_K[m],
                                          layer, exp, m, rec_buf + sec_off, &stats) != 0) {
                    std::fprintf(stderr, "encode_matrix failed at layer=%u expert=%u m=%u\n",
                                 layer, exp, m);
                    std::free(hdr);
                    std::free(rec_buf);
                    ::close(out_fd);
                    return 1;
                }
                total_blocks += stats.blocks;
                total_changed += stats.blocks_changed;
                sec_off += proj_bytes[m];
            }

            if (!pwrite_all(out_fd, rec_buf, rec_bytes, cur_off)) {
                std::perror("pwrite expert record");
                std::free(hdr);
                std::free(rec_buf);
                ::close(out_fd);
                return 1;
            }

            entries.push_back(B2IndexEntry{
                layer, exp, static_cast<uint64_t>(cur_off),
                w1_bytes, w2_bytes, w3_bytes
            });
            cur_off += static_cast<off_t>(rec_bytes);
        }
    }

    if (verify) {
        uint8_t* ver_buf = static_cast<uint8_t*>(alloc_aligned_4k(rec_bytes));
        std::vector<uint8_t> dec_codes;
        std::vector<uint8_t> dec_scales;
        for (const auto& e : entries) {
            if (!pread_all(out_fd, ver_buf, rec_bytes, static_cast<off_t>(e.offset))) {
                std::fprintf(stderr, "Verify pread failed at layer=%u expert=%u\n",
                             e.layer, e.expert);
                std::free(ver_buf);
                std::free(hdr);
                std::free(rec_buf);
                ::close(out_fd);
                return 1;
            }
            size_t sec_off = 0;
            for (uint32_t m = 0; m < 3; ++m) {
                if (!hv41b2::trailer_ok(ver_buf + sec_off, proj_bytes[m], proj_N[m], proj_K[m])) {
                    std::fprintf(stderr, "Verify trailer_ok failed at layer=%u expert=%u m=%u\n",
                                 e.layer, e.expert, m);
                    std::free(ver_buf);
                    std::free(hdr);
                    std::free(rec_buf);
                    ::close(out_fd);
                    return 1;
                }
                dec_codes.resize(static_cast<size_t>(proj_N[m]) * (proj_K[m] / 2));
                dec_scales.resize(static_cast<size_t>(proj_N[m]) * (proj_K[m] / 32));
                if (hv41b2::decode_matrix(ver_buf + sec_off, proj_bytes[m], proj_N[m], proj_K[m],
                                          dec_codes.data(), dec_scales.data()) != 0) {
                    std::fprintf(stderr, "Verify decode_matrix failed at layer=%u expert=%u m=%u\n",
                                 e.layer, e.expert, m);
                    std::free(ver_buf);
                    std::free(hdr);
                    std::free(rec_buf);
                    ::close(out_fd);
                    return 1;
                }
                sec_off += proj_bytes[m];
            }
        }
        std::free(ver_buf);
        std::printf("Verified %zu expert records successfully.\n", entries.size());
    }

    // Write index file.
    int idx_fd = ::open(idx_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (idx_fd < 0) {
        std::perror("open idx_path");
        std::free(hdr);
        std::free(rec_buf);
        ::close(out_fd);
        return 1;
    }
    B2IndexHeader ix_hdr;
    std::memcpy(ix_hdr.magic, "HV41B2IX", 8);
    ix_hdr.version = 1;
    ix_hdr.count = static_cast<uint32_t>(entries.size());
    bool ix_ok = pwrite_all(idx_fd, &ix_hdr, sizeof(ix_hdr), 0) &&
                 pwrite_all(idx_fd, entries.data(), entries.size() * sizeof(B2IndexEntry),
                            sizeof(ix_hdr));
    ::close(idx_fd);
    std::free(hdr);
    std::free(rec_buf);
    ::close(out_fd);

    if (!ix_ok) {
        std::perror("pwrite index");
        return 1;
    }

    std::printf("Packed %zu experts (%llu blocks, %llu changed) -> %s (%s)\n",
                entries.size(),
                static_cast<unsigned long long>(total_blocks),
                static_cast<unsigned long long>(total_changed),
                out_path.c_str(), idx_path.c_str());
    return 0;
}
