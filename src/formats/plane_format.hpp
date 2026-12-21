// plane_format.hpp -- plv1 correction plane binary format and AVX2 restore
// (namespace hv41pl).
//
// Pairs with a b2v1 section (hv41b2) to losslessly restore the original FP4
// E2M1 codes (and E8M0 scales) for an N x K weight matrix.
//
// Section layout (all offsets relative to section start):
//   [0 .. 256)              SecHdr (256 bytes, magic "HV41PLS1", version 1)
//   [field_off .. table_off)  Field stream: ntiles * 64 bytes in exact b2
//                             [even|odd] 2-bit-per-weight layout (f in 0..3).
//   [table_off .. patch_off)  Chunk table: (N/8 + 1) uint32_t offsets relative
//                             to patch_off, padded to 64 bytes.
//   [patch_off .. +patch_bytes) LSB-first patch stream per row-group:
//                             escape 4-bit nibbles (f == 3) in ascending mask
//                             bit order, then (if zero_sign) 1-bit sign of
//                             zero in ascending mask bit order (1 -> -0 nibble 8).
//   [.. section_bytes)      >=16 bytes zero slack, padded to 4096 bytes.
//
// Header-only, C++20, requires AVX2 (<immintrin.h>) and b2_format.hpp.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "b2_format.hpp"

namespace hv41pl {

// ---------------------------------------------------------------------------
// Format constants.
// ---------------------------------------------------------------------------
inline constexpr uint32_t VERSION = 1;
inline constexpr std::size_t HEADER = 256;
inline constexpr std::size_t SECTION_ALIGN = 4096;
inline constexpr std::size_t PATCH_SLACK = 16;

inline constexpr char SEC_MAGIC[8] = {'H', 'V', '4', '1', 'P', 'L', 'S', '1'};
inline constexpr char PACK_MAGIC[8] = {'H', 'V', '4', '1', 'P', 'L', 'P', 'K'};

// ---------------------------------------------------------------------------
// 256-byte section header.
// ---------------------------------------------------------------------------
struct SecHdr {
    char     magic[8];          // 0:   "HV41PLS1"
    uint32_t version;           // 8:   1
    uint32_t layer;             // 12
    uint32_t expert;            // 16
    uint32_t matrix;            // 20:  0=w1, 1=w2, 2=w3
    uint32_t N;                 // 24
    uint32_t K;                 // 28
    uint32_t zero_sign;         // 32:  1 = preserve -0 (nibble 8), 0 = canonical
    uint32_t _pad;              // 36
    uint64_t ntiles;            // 40
    uint64_t field_off;         // 48
    uint64_t table_off;         // 56
    uint64_t patch_off;         // 64
    uint64_t patch_bytes;       // 72
    uint64_t section_bytes;     // 80
    uint64_t payload_hash;      // 88:  hash64 of [HEADER .. section_bytes)
    uint64_t b2_payload_hash;   // 96:  hash64 of paired b2v1 payload
    uint64_t src_codes_hash;    // 104: hash64 of original FP4 codes
    uint64_t src_scales_hash;   // 112: hash64 of original E8M0 scales
    uint64_t codebook_hash;     // 120: hash64 of Codebook
    uint64_t esc_weights;       // 128: count of escaped weights (f == 3)
    uint64_t zero_weights;      // 136: count of -0 weights (when zero_sign=1)
    char     note[112];         // 144
};
static_assert(sizeof(SecHdr) == HEADER, "plv1 SecHdr must be exactly 256 bytes");

// ---------------------------------------------------------------------------
// Codebook: top-7 grid offsets for each (a, b) margin pair (0..14 x 0..14).
// Unused entries hold sentinel 99.
// ---------------------------------------------------------------------------
struct Codebook {
    int8_t top7[15][15][7];
};

constexpr Codebook make_default_codebook() {
    Codebook cb{};
    constexpr int8_t order[13] = {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6};
    for (int a = 0; a < 15; ++a) {
        for (int b = 0; b < 15; ++b) {
            int k = 0;
            for (int i = 0; i < 13 && k < 7; ++i) {
                const int8_t off = order[i];
                if (off >= -a && off <= b) {
                    cb.top7[a][b][k++] = off;
                }
            }
            while (k < 7) {
                cb.top7[a][b][k++] = 99;
            }
        }
    }
    return cb;
}

inline constexpr Codebook DEFAULT_CODEBOOK = make_default_codebook();

inline const Codebook& default_codebook() {
    return DEFAULT_CODEBOOK;
}

inline uint64_t codebook_hash(const Codebook& cb) {
    return hv41b2::hash64(&cb, sizeof(Codebook));
}

// ---------------------------------------------------------------------------
// AVX2 16-byte-per-rank lookup tables.
// lut[rk][f * 4 + c] = GCODE[clamp(gi[c] + off, 0, 14)] for f in 0..2,
// lut[rk][12 + c]    = 15 (escape placeholder for f == 3).
// ---------------------------------------------------------------------------
struct Tables {
    alignas(64) uint8_t lut[hv41b2::NSUB_PAD][16];

    explicit Tables(const Codebook& cb = default_codebook()) {
        std::memset(lut, 0, sizeof(lut));
        for (std::size_t rk = 0; rk < hv41b2::NSUB; ++rk) {
            const uint16_t* gi = hv41b2::g_subsets.gi[rk];
            for (int c = 0; c < 4; ++c) {
                const int g = static_cast<int>(gi[c]);
                const int lo = (c == 0) ? 0 : static_cast<int>(gi[c - 1]) + 1;
                const int hi = (c == 3) ? 14 : static_cast<int>(gi[c + 1]) - 1;
                const int a = g - lo;
                const int b = hi - g;
                for (int f = 0; f < 3; ++f) {
                    const int8_t off = cb.top7[a][b][f];
                    const int tg = (off == 99) ? g : std::clamp(g + static_cast<int>(off), 0, 14);
                    lut[rk][f * 4 + c] = hv41rq::GCODE[static_cast<std::size_t>(tg)];
                }
                lut[rk][12 + c] = 15;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// LSB-first bitstream writer for patch encoding.
// ---------------------------------------------------------------------------
namespace detail {

struct BitWriter {
    std::vector<uint8_t> buf;
    std::size_t bitpos = 0;

    void write_bits(uint32_t val, int nbits) {
        const std::size_t need_bytes = (bitpos + static_cast<std::size_t>(nbits) + 7) >> 3;
        if (buf.size() < need_bytes) buf.resize(need_bytes, 0);
        for (int i = 0; i < nbits; ++i) {
            if (val & (1u << i)) {
                const std::size_t p = bitpos + static_cast<std::size_t>(i);
                buf[p >> 3] |= static_cast<uint8_t>(1u << (p & 7));
            }
        }
        bitpos += static_cast<std::size_t>(nbits);
    }

    std::size_t byte_size() const { return (bitpos + 7) >> 3; }
};

inline uint8_t read_4bits(const uint8_t* pbase, std::size_t& bitpos) {
    uint64_t w;
    std::memcpy(&w, pbase + (bitpos >> 3), 8);
    const uint8_t nib = static_cast<uint8_t>((w >> (bitpos & 7)) & 0xFu);
    bitpos += 4;
    return nib;
}

inline uint8_t read_1bit(const uint8_t* pbase, std::size_t& bitpos) {
    uint64_t w;
    std::memcpy(&w, pbase + (bitpos >> 3), 8);
    const uint8_t b = static_cast<uint8_t>((w >> (bitpos & 7)) & 1u);
    bitpos += 1;
    return b;
}

inline int clamp_threads(int nthreads) {
#ifdef _OPENMP
    return (nthreads > 0) ? nthreads : omp_get_max_threads();
#else
    (void)nthreads;
    return 1;
#endif
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Encode a plv1 correction plane section from original FP4 codes/scales and
// an already-encoded paired b2v1 section.
// Returns 0 on success, 1 on invalid dimensions or b2sec header mismatch.
// ---------------------------------------------------------------------------
inline int encode_section(
    const uint8_t* src_codes, const uint8_t* src_scales,
    const uint8_t* b2sec, uint32_t N, uint32_t K, bool zero_sign,
    uint32_t layer, uint32_t expert, uint32_t matrix,
    std::vector<uint8_t>& out,
    const Codebook& cb = default_codebook(), int nthreads = 0) {
    if (N % 8 != 0 || K % 32 != 0) return 1;

    const uint32_t ntiles = hv41b2::ntiles_of(N, K);
    const std::size_t b2_bytes = hv41b2::section_bytes(N, K);
    hv41b2::Trailer b2tr;
    std::memcpy(&b2tr, b2sec + b2_bytes - hv41b2::TRAILER_BYTES, hv41b2::TRAILER_BYTES);
    if (std::memcmp(b2tr.magic, hv41b2::MAGIC, 8) != 0 ||
        b2tr.version != hv41b2::VERSION ||
        b2tr.N != N || b2tr.K != K || b2tr.ntiles != ntiles) {
        return 1;
    }

    const uint32_t ngroups = N / 8;
    const uint32_t ncb = K / 32;
    const std::size_t kh = K / 2;
    const std::size_t kb = K / 32;

    const std::size_t field_off = HEADER;
    const std::size_t field_bytes = static_cast<std::size_t>(ntiles) * hv41b2::CODES_PER_TILE;
    const std::size_t table_off = field_off + field_bytes;
    const std::size_t table_bytes = ((static_cast<std::size_t>(ngroups) + 1) * 4 + 63) & ~std::size_t(63);
    const std::size_t patch_off = table_off + table_bytes;

    std::vector<uint8_t> field_stream(field_bytes, 0);
    std::vector<detail::BitWriter> group_patches(ngroups);
    std::vector<uint64_t> group_esc(ngroups, 0);
    std::vector<uint64_t> group_zero(ngroups, 0);

    const int nt = detail::clamp_threads(nthreads);
    (void)nt;
    int err = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) reduction(| : err)
#endif
    for (long g = 0; g < static_cast<long>(ngroups); ++g) {
        detail::BitWriter& bw = group_patches[static_cast<std::size_t>(g)];
        uint64_t esc_cnt = 0;
        uint64_t zero_cnt = 0;

        // Pass 1: compute field codes and emit 4-bit escape nibbles.
        for (uint32_t cb_idx = 0; cb_idx < ncb; ++cb_idx) {
            const uint32_t t = static_cast<uint32_t>(g) * ncb + cb_idx;
            const uint8_t* b2_ctile = b2sec + static_cast<std::size_t>(t) * hv41b2::CODES_PER_TILE;
            const uint8_t* b2_mtile = b2sec + hv41b2::code_bytes(N, K) + static_cast<std::size_t>(t) * hv41b2::META_PER_TILE;
            uint8_t* f_tile = field_stream.data() + static_cast<std::size_t>(t) * hv41b2::CODES_PER_TILE;

            uint32_t ranks[8];
            hv41b2::unpack_ranks(b2_mtile, ranks);
            for (uint32_t r = 0; r < 8; ++r) {
                if (ranks[r] >= hv41b2::NSUB) {
                    err |= 1;
                }
            }
            if (err) continue;

            for (uint32_t rp = 0; rp < 8; rp += 2) {
                uint8_t ev_src[32];
                uint8_t od_src[32];
                uint8_t ev_f[32];
                uint8_t od_f[32];

                for (int lane = 0; lane < 2; ++lane) {
                    const uint32_t r = rp + static_cast<uint32_t>(lane);
                    const uint32_t row = static_cast<uint32_t>(g) * 8 + r;
                    const uint32_t rk = ranks[r];
                    const uint16_t* gi = hv41b2::g_subsets.gi[rk];

                    uint8_t levels[32];
                    hv41b2::unpack_levels(b2_ctile + r * 8, levels);

                    const uint8_t* srow = src_codes + static_cast<std::size_t>(row) * kh
                                                    + static_cast<std::size_t>(cb_idx) * 16;
                    uint8_t fields[32];

                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = srow[i];
                        const uint8_t nib_ev = byte & 0xFu;
                        const uint8_t nib_od = byte >> 4;
                        ev_src[lane * 16 + i] = nib_ev;
                        od_src[lane * 16 + i] = nib_od;

                        const int g_ev = hv41rq::CGIDX[nib_ev];
                        const int g_od = hv41rq::CGIDX[nib_od];

                        const auto pick_f = [&](int lv, int g_target) -> uint8_t {
                            const int c_g = static_cast<int>(gi[lv]);
                            const int lo = (lv == 0) ? 0 : static_cast<int>(gi[lv - 1]) + 1;
                            const int hi = (lv == 3) ? 14 : static_cast<int>(gi[lv + 1]) - 1;
                            const int a = c_g - lo;
                            const int b = hi - c_g;
                            for (int f = 0; f < 3; ++f) {
                                const int8_t off = cb.top7[a][b][f];
                                if (off == 99) continue;
                                if (c_g + static_cast<int>(off) == g_target) {
                                    return static_cast<uint8_t>(f);
                                }
                            }
                            return 3;
                        };

                        const uint8_t fe = pick_f(levels[2 * i], g_ev);
                        const uint8_t fo = pick_f(levels[2 * i + 1], g_od);
                        fields[2 * i] = fe;
                        fields[2 * i + 1] = fo;
                        ev_f[lane * 16 + i] = fe;
                        od_f[lane * 16 + i] = fo;
                    }
                    hv41b2::pack_levels(fields, f_tile + r * 8);
                }

                // Emit escapes in ascending mask bit j (0..31): ev then od.
                for (int j = 0; j < 32; ++j) {
                    if (ev_f[j] == 3) {
                        const int g_target = hv41rq::CGIDX[ev_src[j]];
                        bw.write_bits(hv41rq::GCODE[static_cast<std::size_t>(g_target)], 4);
                        ++esc_cnt;
                    }
                }
                for (int j = 0; j < 32; ++j) {
                    if (od_f[j] == 3) {
                        const int g_target = hv41rq::CGIDX[od_src[j]];
                        bw.write_bits(hv41rq::GCODE[static_cast<std::size_t>(g_target)], 4);
                        ++esc_cnt;
                    }
                }
            }
        }

        // Pass 2: emit 1-bit zero_sign flags in ascending mask bit order.
        if (zero_sign && !err) {
            for (uint32_t cb_idx = 0; cb_idx < ncb; ++cb_idx) {
                for (uint32_t rp = 0; rp < 8; rp += 2) {
                    uint8_t ev_src[32];
                    uint8_t od_src[32];
                    for (int lane = 0; lane < 2; ++lane) {
                        const uint32_t row = static_cast<uint32_t>(g) * 8 + rp + static_cast<uint32_t>(lane);
                        const uint8_t* srow = src_codes + static_cast<std::size_t>(row) * kh
                                                        + static_cast<std::size_t>(cb_idx) * 16;
                        for (int i = 0; i < 16; ++i) {
                            ev_src[lane * 16 + i] = srow[i] & 0xFu;
                            od_src[lane * 16 + i] = srow[i] >> 4;
                        }
                    }
                    for (int j = 0; j < 32; ++j) {
                        if (ev_src[j] == 0 || ev_src[j] == 8) {
                            const uint32_t bit = (ev_src[j] == 8) ? 1u : 0u;
                            bw.write_bits(bit, 1);
                            zero_cnt += bit;
                        }
                    }
                    for (int j = 0; j < 32; ++j) {
                        if (od_src[j] == 0 || od_src[j] == 8) {
                            const uint32_t bit = (od_src[j] == 8) ? 1u : 0u;
                            bw.write_bits(bit, 1);
                            zero_cnt += bit;
                        }
                    }
                }
            }
        }

        group_esc[static_cast<std::size_t>(g)] = esc_cnt;
        group_zero[static_cast<std::size_t>(g)] = zero_cnt;
    }

    if (err) return 1;

    std::vector<uint32_t> chunk_table(static_cast<std::size_t>(ngroups) + 1, 0);
    std::size_t patch_bytes = 0;
    uint64_t total_esc = 0;
    uint64_t total_zero = 0;
    for (uint32_t g = 0; g < ngroups; ++g) {
        chunk_table[g] = static_cast<uint32_t>(patch_bytes);
        patch_bytes += group_patches[g].byte_size();
        total_esc += group_esc[g];
        total_zero += group_zero[g];
    }
    chunk_table[ngroups] = static_cast<uint32_t>(patch_bytes);

    const std::size_t sec_bytes = hv41b2::roundup(patch_off + patch_bytes + PATCH_SLACK, SECTION_ALIGN);
    out.assign(sec_bytes, 0);

    std::memcpy(out.data() + field_off, field_stream.data(), field_bytes);
    std::memcpy(out.data() + table_off, chunk_table.data(), (static_cast<std::size_t>(ngroups) + 1) * 4);
    for (uint32_t g = 0; g < ngroups; ++g) {
        const std::size_t sz = group_patches[g].byte_size();
        if (sz > 0) {
            std::memcpy(out.data() + patch_off + chunk_table[g], group_patches[g].buf.data(), sz);
        }
    }

    SecHdr hdr{};
    std::memcpy(hdr.magic, SEC_MAGIC, 8);
    hdr.version = VERSION;
    hdr.layer = layer;
    hdr.expert = expert;
    hdr.matrix = matrix;
    hdr.N = N;
    hdr.K = K;
    hdr.zero_sign = zero_sign ? 1u : 0u;
    hdr._pad = 0;
    hdr.ntiles = ntiles;
    hdr.field_off = field_off;
    hdr.table_off = table_off;
    hdr.patch_off = patch_off;
    hdr.patch_bytes = patch_bytes;
    hdr.section_bytes = sec_bytes;
    hdr.b2_payload_hash = hv41b2::hash64(b2sec, static_cast<std::size_t>(ntiles) * hv41b2::TILE_BYTES);
    hdr.src_codes_hash = hv41b2::hash64(src_codes, static_cast<std::size_t>(N) * kh);
    hdr.src_scales_hash = src_scales ? hv41b2::hash64(src_scales, static_cast<std::size_t>(N) * kb)
                                     : hv41b2::hash64(nullptr, 0);
    hdr.codebook_hash = codebook_hash(cb);
    hdr.esc_weights = total_esc;
    hdr.zero_weights = total_zero;
    hdr.payload_hash = hv41b2::hash64(out.data() + HEADER, sec_bytes - HEADER);

    std::memcpy(out.data(), &hdr, sizeof(SecHdr));
    return 0;
}

// ---------------------------------------------------------------------------
// AVX2 restore for row-groups [g0, g1).
// Returns 0 on success, 2 if any b2 rank >= 1365.
// ---------------------------------------------------------------------------
inline int restore_groups(
    const uint8_t* b2sec, const uint8_t* plsec,
    uint32_t N, uint32_t K, uint32_t g0, uint32_t g1,
    uint8_t* codes, uint8_t* scales, const Tables& tab) {
    (void)N;
    SecHdr hdr;
    std::memcpy(&hdr, plsec, sizeof(SecHdr));

    const uint32_t ncb = K / 32;
    const std::size_t kh = K / 2;
    const std::size_t kb = K / 32;

    const uint8_t* field_base = plsec + hdr.field_off;
    const uint32_t* table = reinterpret_cast<const uint32_t*>(plsec + hdr.table_off);
    const uint8_t* patch_base = plsec + hdr.patch_off;

    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i cmp_11 = _mm256_set1_epi8(11);
    const __m256i v_zero = _mm256_setzero_si256();

    for (uint32_t g = g0; g < g1; ++g) {
        const uint8_t* pbase = patch_base + table[g];
        std::size_t bitpos = 0;

        // Pass 1: AVX2 LUT decode + 4-bit escape patching.
        for (uint32_t cb_idx = 0; cb_idx < ncb; ++cb_idx) {
            const uint32_t t = g * ncb + cb_idx;
            const uint8_t* b2_ctile = b2sec + static_cast<std::size_t>(t) * hv41b2::CODES_PER_TILE;
            const uint8_t* b2_mtile = b2sec + hv41b2::code_bytes(N, K) + static_cast<std::size_t>(t) * hv41b2::META_PER_TILE;
            const uint8_t* f_tile = field_base + static_cast<std::size_t>(t) * hv41b2::CODES_PER_TILE;

            uint32_t ranks[8];
            hv41b2::unpack_ranks(b2_mtile, ranks);
            for (uint32_t r = 0; r < 8; ++r) {
                if (ranks[r] >= hv41b2::NSUB) return 2;
                if (scales) {
                    const uint32_t row = g * 8 + r;
                    scales[static_cast<std::size_t>(row) * kb + cb_idx] =
                        b2_mtile[11 + r];
                }
            }

            for (uint32_t rp = 0; rp < 8; rp += 2) {
                uint64_t b0, b1, f0, f1;
                std::memcpy(&b0, b2_ctile + rp * 8, 8);
                std::memcpy(&b1, b2_ctile + (rp + 1) * 8, 8);
                std::memcpy(&f0, f_tile + rp * 8, 8);
                std::memcpy(&f1, f_tile + (rp + 1) * 8, 8);

                const __m128i b0_128 = _mm_cvtsi64_si128(static_cast<int64_t>(b0));
                const __m128i b1_128 = _mm_cvtsi64_si128(static_cast<int64_t>(b1));
                const __m256i b_pair = _mm256_set_m128i(
                    _mm_unpacklo_epi64(b1_128, b1_128),
                    _mm_unpacklo_epi64(b0_128, b0_128));

                const __m128i f0_128 = _mm_cvtsi64_si128(static_cast<int64_t>(f0));
                const __m128i f1_128 = _mm_cvtsi64_si128(static_cast<int64_t>(f1));
                const __m256i f_pair = _mm256_set_m128i(
                    _mm_unpacklo_epi64(f1_128, f1_128),
                    _mm_unpacklo_epi64(f0_128, f0_128));

                const __m256i b_ev = _mm256_blend_epi32(
                    _mm256_and_si256(b_pair, mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(b_pair, 2), mask_03),
                    0xCC);
                const __m256i b_od = _mm256_blend_epi32(
                    _mm256_and_si256(_mm256_srli_epi16(b_pair, 4), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(b_pair, 6), mask_03),
                    0xCC);

                const __m256i f_ev = _mm256_blend_epi32(
                    _mm256_and_si256(f_pair, mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(f_pair, 2), mask_03),
                    0xCC);
                const __m256i f_od = _mm256_blend_epi32(
                    _mm256_and_si256(_mm256_srli_epi16(f_pair, 4), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(f_pair, 6), mask_03),
                    0xCC);

                const __m256i ev_idx = _mm256_or_si256(b_ev, _mm256_slli_epi16(f_ev, 2));
                const __m256i od_idx = _mm256_or_si256(b_od, _mm256_slli_epi16(f_od, 2));

                const __m128i lut0 = _mm_load_si128(
                    reinterpret_cast<const __m128i*>(tab.lut[ranks[rp]]));
                const __m128i lut1 = _mm_load_si128(
                    reinterpret_cast<const __m128i*>(tab.lut[ranks[rp + 1]]));
                const __m256i lut_pair = _mm256_set_m128i(lut1, lut0);

                const __m256i ev_nib = _mm256_shuffle_epi8(lut_pair, ev_idx);
                const __m256i od_nib = _mm256_shuffle_epi8(lut_pair, od_idx);
                const __m256i packed = _mm256_or_si256(ev_nib, _mm256_slli_epi16(od_nib, 4));

                const uint32_t row0 = g * 8 + rp;
                const uint32_t row1 = row0 + 1;
                uint8_t* dst0 = codes + static_cast<std::size_t>(row0) * kh + static_cast<std::size_t>(cb_idx) * 16;
                uint8_t* dst1 = codes + static_cast<std::size_t>(row1) * kh + static_cast<std::size_t>(cb_idx) * 16;

                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0), _mm256_castsi256_si128(packed));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1), _mm256_extracti128_si256(packed, 1));

                uint32_t ev_esc = static_cast<uint32_t>(_mm256_movemask_epi8(
                    _mm256_cmpgt_epi8(ev_idx, cmp_11)));
                while (ev_esc) {
                    const int j = __builtin_ctz(ev_esc);
                    ev_esc &= ev_esc - 1;
                    const uint8_t nib = detail::read_4bits(pbase, bitpos);
                    uint8_t* p = (j < 16) ? (dst0 + j) : (dst1 + (j - 16));
                    *p = static_cast<uint8_t>((*p & 0xF0u) | nib);
                }

                uint32_t od_esc = static_cast<uint32_t>(_mm256_movemask_epi8(
                    _mm256_cmpgt_epi8(od_idx, cmp_11)));
                while (od_esc) {
                    const int j = __builtin_ctz(od_esc);
                    od_esc &= od_esc - 1;
                    const uint8_t nib = detail::read_4bits(pbase, bitpos);
                    uint8_t* p = (j < 16) ? (dst0 + j) : (dst1 + (j - 16));
                    *p = static_cast<uint8_t>((*p & 0x0Fu) | (nib << 4));
                }
            }
        }

        // Pass 2: 1-bit zero_sign restoration (turns +0 nibble 0 into -0 nibble 8).
        if (hdr.zero_sign) {
            for (uint32_t cb_idx = 0; cb_idx < ncb; ++cb_idx) {
                for (uint32_t rp = 0; rp < 8; rp += 2) {
                    const uint32_t row0 = g * 8 + rp;
                    const uint32_t row1 = row0 + 1;
                    uint8_t* dst0 = codes + static_cast<std::size_t>(row0) * kh + static_cast<std::size_t>(cb_idx) * 16;
                    uint8_t* dst1 = codes + static_cast<std::size_t>(row1) * kh + static_cast<std::size_t>(cb_idx) * 16;

                    const __m256i c = _mm256_set_m128i(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0)));
                    const __m256i ev_nib = _mm256_and_si256(c, mask_0f);
                    const __m256i od_nib = _mm256_and_si256(_mm256_srli_epi16(c, 4), mask_0f);

                    uint32_t ev_z = static_cast<uint32_t>(_mm256_movemask_epi8(
                        _mm256_cmpeq_epi8(ev_nib, v_zero)));
                    while (ev_z) {
                        const int j = __builtin_ctz(ev_z);
                        ev_z &= ev_z - 1;
                        if (detail::read_1bit(pbase, bitpos)) {
                            uint8_t* p = (j < 16) ? (dst0 + j) : (dst1 + (j - 16));
                            *p |= 0x08u;
                        }
                    }

                    uint32_t od_z = static_cast<uint32_t>(_mm256_movemask_epi8(
                        _mm256_cmpeq_epi8(od_nib, v_zero)));
                    while (od_z) {
                        const int j = __builtin_ctz(od_z);
                        od_z &= od_z - 1;
                        if (detail::read_1bit(pbase, bitpos)) {
                            uint8_t* p = (j < 16) ? (dst0 + j) : (dst1 + (j - 16));
                            *p |= 0x80u;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Restore a full N x K matrix from paired b2v1 and plv1 sections.
// Returns:
//   0 on success
//   1 on header, codebook, or b2/plv1 pairing mismatch
//   2 on invalid b2 rank >= 1365
// ---------------------------------------------------------------------------
inline int restore_matrix(
    const uint8_t* b2sec, const uint8_t* plsec,
    uint32_t N, uint32_t K, uint8_t* codes, uint8_t* scales,
    int nthreads = 0, bool check_pair = true, const Codebook* cb = nullptr,
    const Tables* prebuilt_tab = nullptr) {
    if (N % 8 != 0 || K % 32 != 0) return 1;

    SecHdr hdr;
    std::memcpy(&hdr, plsec, sizeof(SecHdr));
    if (std::memcmp(hdr.magic, SEC_MAGIC, 8) != 0) return 1;
    if (hdr.version != VERSION) return 1;
    if (hdr.N != N || hdr.K != K) return 1;

    const uint32_t ntiles = hv41b2::ntiles_of(N, K);
    const uint32_t ngroups = N / 8;
    if (hdr.ntiles != ntiles) return 1;
    if (hdr.field_off != HEADER) return 1;

    const std::size_t expected_table_off =
        HEADER + static_cast<std::size_t>(ntiles) * hv41b2::CODES_PER_TILE;
    const std::size_t expected_patch_off =
        expected_table_off + (((static_cast<std::size_t>(ngroups) + 1) * 4 + 63) & ~std::size_t(63));
    if (hdr.table_off != expected_table_off) return 1;
    if (hdr.patch_off != expected_patch_off) return 1;
    if (hdr.section_bytes < hdr.patch_off + hdr.patch_bytes + PATCH_SLACK) return 1;

    const Codebook& use_cb = cb ? *cb : default_codebook();
    if (hdr.codebook_hash != codebook_hash(use_cb)) return 1;

    if (check_pair) {
        const std::size_t b2_bytes = hv41b2::section_bytes(N, K);
        hv41b2::Trailer b2tr;
        std::memcpy(&b2tr, b2sec + b2_bytes - hv41b2::TRAILER_BYTES, hv41b2::TRAILER_BYTES);
        if (std::memcmp(b2tr.magic, hv41b2::MAGIC, 8) != 0 ||
            b2tr.version != hv41b2::VERSION ||
            b2tr.N != N || b2tr.K != K || b2tr.ntiles != ntiles) {
            return 1;
        }
        const uint64_t b2_ph = hv41b2::hash64(b2sec, static_cast<std::size_t>(ntiles) * hv41b2::TILE_BYTES);
        if (b2_ph != hdr.b2_payload_hash) return 1;
    }

    std::unique_ptr<Tables> owned_tab;
    const Tables* tab_ptr = prebuilt_tab;
    if (!tab_ptr) {
        owned_tab = std::make_unique<Tables>(use_cb);
        tab_ptr = owned_tab.get();
    }
    const Tables& tab = *tab_ptr;
    const int nt = detail::clamp_threads(nthreads);
    (void)nt;
    int rc = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(| : rc)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const uint32_t g0 = static_cast<uint32_t>((static_cast<uint64_t>(ngroups) * tid) / nthr);
        const uint32_t g1 = static_cast<uint32_t>((static_cast<uint64_t>(ngroups) * (tid + 1)) / nthr);
        if (g0 < g1) {
            rc |= restore_groups(b2sec, plsec, N, K, g0, g1, codes, scales, tab);
        }
    }
#else
    (void)nt;
    rc = restore_groups(b2sec, plsec, N, K, 0, ngroups, codes, scales, tab);
#endif
    return rc ? 2 : 0;
}

// ---------------------------------------------------------------------------
// Restore all 3 matrices (w1, w2, w3) of a MoE expert.
// Returns 0 on success, or the first non-zero error code from restore_matrix.
// ---------------------------------------------------------------------------
inline int restore_expert(
    const uint8_t* const b2secs[3], const uint8_t* const plsecs[3],
    const uint32_t Ns[3], const uint32_t Ks[3],
    uint8_t* const codes[3], uint8_t* const scales[3],
    int nthreads = 0, bool check_pair = true, const Codebook* cb = nullptr,
    const Tables* prebuilt_tab = nullptr) {
    for (int m = 0; m < 3; ++m) {
        const int rc = restore_matrix(
            b2secs[m], plsecs[m], Ns[m], Ks[m],
            codes[m], scales ? scales[m] : nullptr,
            nthreads, check_pair, cb, prebuilt_tab);
        if (rc != 0) return rc;
    }
    return 0;
}

}  // namespace hv41pl
