// b2_format.hpp -- exact b2v1 binary format (namespace hv41b2).
//
// b2v1 stores FP4 weights requantized to 4-level blocks:
//   * Tile = 8 rows x 1 block (32 weights).
//   * Codes stream: 64 bytes/tile (8 bytes/row). In byte k (0..7) of row r:
//       bits 0-1 = level of element 2k        (first half,  even element)
//       bits 2-3 = level of element 2(k+8)    (second half, even element)
//       bits 4-5 = level of element 2k+1      (first half,  odd element)
//       bits 6-7 = level of element 2(k+8)+1  (second half, odd element)
//     where a "level" is a 2-bit index into the row's 4-element FP4 grid
//     subset (value = GV[subset[level]]).
//   * Meta stream: 19 bytes/tile. Bytes 0-10 hold 8 x 11-bit ranks (row r at
//     bits 11r..11r+10, little-endian bit order); bytes 11-18 hold the 8
//     E8M0 scales (one per row block).
//   * Section layout: [codes stream][meta stream][zero padding][256-byte
//     trailer], total size roundup(ntiles * 83 + 256, 4096).
//   * NSUB = 1365 = C(15,4) lexicographic four-subsets (a<b<c<d in 0..14),
//     padded to 2048 entries; ranks >= 1365 map to all-zero rows.
//
// Header-only, C++20. Requires requant_dp.hpp / e2m1_e4m3.hpp.
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "requant_dp.hpp"

namespace hv41b2 {

// ---------------------------------------------------------------------------
// Format constants.
// ---------------------------------------------------------------------------
inline constexpr std::size_t NSUB = 1365;      // C(15,4)
inline constexpr std::size_t NSUB_PAD = 2048;  // padded table size
inline constexpr std::size_t TILE_ROWS = 8;
inline constexpr std::size_t TILE_K = 32;
inline constexpr std::size_t CODES_PER_TILE = 64;
inline constexpr std::size_t META_PER_TILE = 19;
inline constexpr std::size_t TILE_BYTES = CODES_PER_TILE + META_PER_TILE;  // 83
inline constexpr std::size_t TRAILER_BYTES = 256;
inline constexpr std::size_t SECTION_ALIGN = 4096;

inline constexpr char MAGIC[8] = {'H', 'V', '4', '1', 'B', '2', 'S', '1'};
inline constexpr uint32_t VERSION = 1;

inline constexpr std::size_t roundup(std::size_t x, std::size_t m) {
    return (x + m - 1) / m * m;
}

inline constexpr uint32_t ntiles_of(uint32_t N, uint32_t K) {
    return (N / 8) * (K / 32);
}

inline constexpr std::size_t code_bytes(uint32_t N, uint32_t K) {
    return static_cast<std::size_t>(ntiles_of(N, K)) * CODES_PER_TILE;
}

inline constexpr std::size_t meta_bytes(uint32_t N, uint32_t K) {
    return static_cast<std::size_t>(ntiles_of(N, K)) * META_PER_TILE;
}

// Section size for an N x K matrix (N multiple of 8, K multiple of 32).
// E.g. N=2304, K=5120 (or N=5120, K=2304): ntiles=46080, 3825664 bytes.
inline constexpr std::size_t section_bytes(uint32_t N, uint32_t K) {
    const std::size_t ntiles = static_cast<std::size_t>(ntiles_of(N, K));
    return roundup(ntiles * TILE_BYTES + TRAILER_BYTES, SECTION_ALIGN);
}

// ---------------------------------------------------------------------------
// hash64: multiply-xor 64-bit hash (FNV-1a style, golden-ratio offset basis).
// ---------------------------------------------------------------------------
inline uint64_t hash64(const void* p, std::size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

// canon: turn every -0 nibble (8) into +0 (nibble 0), low and high nibbles.
inline void canon(uint8_t* codes, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        uint8_t b = codes[i];
        if ((b & 0xFu) == 8u) b &= 0xF0u;
        if ((b >> 4) == 8u) b &= 0x0Fu;
        codes[i] = b;
    }
}

// ---------------------------------------------------------------------------
// Lexicographic four-subset tables: gi[2048][4] grid indices, gv[2048][4]
// grid values. Ranks >= 1365 map to all-zero rows.
// ---------------------------------------------------------------------------
struct SubsetTables {
    uint16_t gi[NSUB_PAD][4];
    int16_t gv[NSUB_PAD][4];

    SubsetTables() {
        for (auto& row : gi) {
            row[0] = row[1] = row[2] = row[3] = 0;
        }
        for (auto& row : gv) {
            row[0] = row[1] = row[2] = row[3] = 0;
        }
        uint32_t r = 0;
        for (int a = 0; a <= 11; ++a)
            for (int b = a + 1; b <= 12; ++b)
                for (int c = b + 1; c <= 13; ++c)
                    for (int d = c + 1; d <= 14; ++d) {
                        gi[r][0] = static_cast<uint16_t>(a);
                        gi[r][1] = static_cast<uint16_t>(b);
                        gi[r][2] = static_cast<uint16_t>(c);
                        gi[r][3] = static_cast<uint16_t>(d);
                        gv[r][0] = static_cast<int16_t>(hv41rq::GV[static_cast<std::size_t>(a)]);
                        gv[r][1] = static_cast<int16_t>(hv41rq::GV[static_cast<std::size_t>(b)]);
                        gv[r][2] = static_cast<int16_t>(hv41rq::GV[static_cast<std::size_t>(c)]);
                        gv[r][3] = static_cast<int16_t>(hv41rq::GV[static_cast<std::size_t>(d)]);
                        ++r;
                    }
        assert(r == NSUB);
    }
};

alignas(64) inline const SubsetTables g_subsets{};

// Binomial C(n,k) for small n (used by rank/unrank).
constexpr uint32_t binom(int n, int k) {
    if (k < 0 || k > n) return 0;
    if (k == 0 || k == n) return 1;
    uint32_t r = 1;
    for (int i = 1; i <= k; ++i) r = r * static_cast<uint32_t>(n - k + i) / static_cast<uint32_t>(i);
    return r;
}

// Lexicographic rank of subset a<b<c<d of {0..14}.
// rank = sum_i sum_{x in (w_{i-1}, w_i)} C(14-x, 3-i), evaluated by the
// hockey-stick identity in closed form.
inline uint32_t rank_of(int a, int b, int c, int d) {
    uint64_t r = binom(15, 4) - binom(15 - a, 4);
    if (b > a + 1) r += binom(14 - a, 3) - binom(15 - b, 3);
    if (c > b + 1) r += binom(14 - b, 2) - binom(15 - c, 2);
    r += static_cast<uint64_t>(d - c - 1);
    return static_cast<uint32_t>(r);
}

// Inverse of rank_of: subset a<b<c<d of {0..14} for rank in [0, 1365).
inline void unrank(uint32_t rank, int out[4]) {
    uint32_t rem = rank;
    int a = 0;
    while (a < 11 && (binom(15, 4) - binom(15 - (a + 1), 4)) <= rem) ++a;
    rem -= binom(15, 4) - binom(15 - a, 4);
    int b = a + 1;
    while (b < 12 && (binom(14 - a, 3) - binom(15 - (b + 1), 3)) <= rem) ++b;
    rem -= binom(14 - a, 3) - binom(15 - b, 3);
    int c = b + 1;
    while (c < 13 && (binom(14 - b, 2) - binom(15 - (c + 1), 2)) <= rem) ++c;
    rem -= binom(14 - b, 2) - binom(15 - c, 2);
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = c + 1 + static_cast<int>(rem);
}

// ---------------------------------------------------------------------------
// Bit-level tile layout helpers (exactly per spec above).
// ---------------------------------------------------------------------------

// Pack 32 levels (each 0..3) into the 8-byte code stream of one row tile.
inline void pack_levels(const uint8_t levels[32], uint8_t out[8]) {
    for (int k = 0; k < 8; ++k) {
        out[k] = static_cast<uint8_t>((levels[2 * k] & 3u)
                                      | ((levels[2 * (k + 8)] & 3u) << 2)
                                      | ((levels[2 * k + 1] & 3u) << 4)
                                      | ((levels[2 * (k + 8) + 1] & 3u) << 6));
    }
}

// Inverse of pack_levels.
inline void unpack_levels(const uint8_t in[8], uint8_t levels[32]) {
    for (int k = 0; k < 8; ++k) {
        levels[2 * k]           = static_cast<uint8_t>(in[k] & 3u);
        levels[2 * (k + 8)]     = static_cast<uint8_t>((in[k] >> 2) & 3u);
        levels[2 * k + 1]       = static_cast<uint8_t>((in[k] >> 4) & 3u);
        levels[2 * (k + 8) + 1] = static_cast<uint8_t>((in[k] >> 6) & 3u);
    }
}

// Pack 8 ranks (each 0..2047, valid: 0..1364) into 11 bytes: row r occupies
// bits 11r..11r+10 of the little-endian bit stream.
inline void pack_ranks(const uint32_t ranks[8], uint8_t out[11]) {
    for (int i = 0; i < 11; ++i) out[i] = 0;
    for (int r = 0; r < 8; ++r) {
        const uint32_t v = ranks[r] & 0x7FFu;
        for (int bit = 0; bit < 11; ++bit) {
            if (v & (1u << bit)) {
                const int pos = 11 * r + bit;
                out[pos / 8] |= static_cast<uint8_t>(1u << (pos % 8));
            }
        }
    }
}

// Inverse of pack_ranks.
inline void unpack_ranks(const uint8_t in[11], uint32_t ranks[8]) {
    for (int r = 0; r < 8; ++r) {
        uint32_t v = 0;
        for (int bit = 0; bit < 11; ++bit) {
            const int pos = 11 * r + bit;
            if (in[pos / 8] & (1u << (pos % 8))) v |= 1u << bit;
        }
        ranks[r] = v;
    }
}

// ---------------------------------------------------------------------------
// 256-byte trailer.
// ---------------------------------------------------------------------------
struct Trailer {
    char     magic[8];          // 0:   "HV41B2S1"
    uint32_t version;           // 8:   1
    uint32_t layer;             // 12
    uint32_t expert;            // 16
    uint32_t matrix;            // 20:  0=w1, 1=w2, 2=w3
    uint32_t N;                 // 24
    uint32_t K;                 // 28
    uint32_t ntiles;            // 32
    uint32_t reserved0;         // 36
    uint64_t payload_hash;      // 40:  hash64 over ntiles*83 payload bytes
    uint64_t src_codes_hash;    // 48:  hash64 of input FP4 codes
    uint64_t src_scales_hash;   // 56:  hash64 of input E8M0 scales
    uint64_t rq_codes_hash;     // 64:  hash64 of requantized canonical codes
    uint64_t blocks;            // 72:  N * K/32
    uint64_t blocks_changed;    // 80
    char     note[112];         // 88
    uint8_t  reserved1[56];     // 200
};
static_assert(sizeof(Trailer) == 256, "b2v1 trailer must be exactly 256 bytes");

inline void trailer_of(Trailer& tr, uint32_t N, uint32_t K, uint32_t layer,
                       uint32_t expert, uint32_t matrix, uint64_t payload_hash,
                       uint64_t src_codes_hash, uint64_t src_scales_hash,
                       uint64_t rq_codes_hash, uint64_t blocks,
                       uint64_t blocks_changed) {
    std::memset(&tr, 0, sizeof(Trailer));
    std::memcpy(tr.magic, MAGIC, 8);
    tr.version = VERSION;
    tr.layer = layer;
    tr.expert = expert;
    tr.matrix = matrix;
    tr.N = N;
    tr.K = K;
    tr.ntiles = ntiles_of(N, K);
    tr.payload_hash = payload_hash;
    tr.src_codes_hash = src_codes_hash;
    tr.src_scales_hash = src_scales_hash;
    tr.rq_codes_hash = rq_codes_hash;
    tr.blocks = blocks;
    tr.blocks_changed = blocks_changed;
}

// Verify trailer header fields and payload hash. If expected != nullptr the
// full 256-byte trailer must match byte-for-byte.
inline bool trailer_ok(const uint8_t* sec, std::size_t sec_bytes, uint32_t N,
                       uint32_t K, const Trailer* expected = nullptr) {
    if (N % 8 != 0 || K % 32 != 0) return false;
    if (sec_bytes != section_bytes(N, K)) return false;
    Trailer tr;
    std::memcpy(&tr, sec + sec_bytes - TRAILER_BYTES, TRAILER_BYTES);
    if (std::memcmp(tr.magic, MAGIC, 8) != 0) return false;
    if (tr.version != VERSION) return false;
    if (tr.N != N || tr.K != K) return false;
    if (tr.ntiles != ntiles_of(N, K)) return false;
    const std::size_t payload = static_cast<std::size_t>(tr.ntiles) * TILE_BYTES;
    if (tr.payload_hash != hash64(sec, payload)) return false;
    if (expected && std::memcmp(&tr, expected, sizeof(Trailer)) != 0) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Matrix encode / decode.
// ---------------------------------------------------------------------------
struct EncodeStats {
    uint64_t blocks = 0;
    uint64_t blocks_changed = 0;
};

// Encode an N x K FP4 weight matrix (N multiple of 8, K multiple of 32).
//   codes: N x K/2 bytes, FP4 nibbles (low nibble = even element).
//   scales: N x K/32 E8M0 bytes per 32-weight block, or nullptr (stored as 127).
//   out: section_bytes(N,K) bytes.
// Returns 0 on success.
inline int encode_matrix(const uint8_t* codes, const uint8_t* scales,
                         uint32_t N, uint32_t K, uint32_t layer,
                         uint32_t expert, uint32_t matrix, uint8_t* out,
                         EncodeStats* stats = nullptr) {
    if (N % 8 != 0 || K % 32 != 0) return 1;
    const std::size_t kh = K / 2;       // code bytes per row
    const std::size_t kb = K / 32;      // scale bytes per row
    const uint32_t ncb = K / 32;        // column blocks per row
    const uint32_t nt = ntiles_of(N, K);

    std::vector<uint8_t> rq(static_cast<std::size_t>(N) * kh);  // requantized codes

    unsigned long long changed = 0;
#pragma omp parallel for schedule(static) reduction(+ : changed)
    for (long t = 0; t < static_cast<long>(nt); ++t) {
        const uint32_t rt = static_cast<uint32_t>(t) / ncb;
        const uint32_t cb = static_cast<uint32_t>(t) % ncb;
        uint8_t* ctile = out + static_cast<std::size_t>(t) * CODES_PER_TILE;
        uint8_t* mtile = out + static_cast<std::size_t>(nt) * CODES_PER_TILE + static_cast<std::size_t>(t) * META_PER_TILE;
        uint32_t ranks[8];
        for (uint32_t r = 0; r < 8; ++r) {
            const uint32_t row = rt * 8 + r;
            const uint8_t* src = codes + static_cast<std::size_t>(row) * kh
                                       + static_cast<std::size_t>(cb) * 16;
            uint8_t* dst = rq.data() + static_cast<std::size_t>(row) * kh
                                     + static_cast<std::size_t>(cb) * 16;
            int sub[4];
            hv41rq::dp_best_subset(src, sub, nullptr);
            ranks[r] = rank_of(sub[0], sub[1], sub[2], sub[3]);

            uint8_t levels[32];
            for (int i = 0; i < 16; ++i) {
                const int lo = hv41rq::CGIDX[src[i] & 0xFu];
                const int hi = hv41rq::CGIDX[src[i] >> 4];
                const int lv_lo = hv41rq::nearest_level(sub, lo);
                const int lv_hi = hv41rq::nearest_level(sub, hi);
                levels[2 * i] = static_cast<uint8_t>(lv_lo);
                levels[2 * i + 1] = static_cast<uint8_t>(lv_hi);
                dst[i] = static_cast<uint8_t>(hv41rq::GCODE[sub[lv_lo]]
                                              | (hv41rq::GCODE[sub[lv_hi]] << 4));
            }
            uint8_t csrc[16];
            std::memcpy(csrc, src, 16);
            canon(csrc, 16);
            for (int i = 0; i < 16; ++i)
                if (dst[i] != csrc[i]) {
                    ++changed;
                    break;
                }
            pack_levels(levels, ctile + r * 8);
            mtile[11 + r] =
                scales ? scales[static_cast<std::size_t>(row) * kb + cb]
                       : static_cast<uint8_t>(127);
        }
        pack_ranks(ranks, mtile);
    }

    const std::size_t payload = static_cast<std::size_t>(nt) * TILE_BYTES;
    const std::size_t sec = section_bytes(N, K);
    std::memset(out + payload, 0, sec - TRAILER_BYTES - payload);

    Trailer tr;
    trailer_of(tr, N, K, layer, expert, matrix, hash64(out, payload),
               hash64(codes, static_cast<std::size_t>(N) * kh),
               scales ? hash64(scales, static_cast<std::size_t>(N) * kb)
                      : hash64(nullptr, 0),
               hash64(rq.data(), static_cast<std::size_t>(N) * kh),
               static_cast<uint64_t>(N) * kb, changed);
    std::memcpy(out + sec - TRAILER_BYTES, &tr, TRAILER_BYTES);

    if (stats) {
        stats->blocks = static_cast<uint64_t>(N) * kb;
        stats->blocks_changed = changed;
    }
    return 0;
}

// Decode a b2v1 section back to requantized canonical FP4 codes (N x K/2,
// nibble = GCODE[subset[level]]) and per-block E8M0 scales (N x K/32).
// Returns 0 on success; non-zero if any rank >= 1365 or the section header
// (magic/version/N/K/ntiles/size) is inconsistent.
inline int decode_matrix(const uint8_t* sec, std::size_t sec_bytes, uint32_t N,
                         uint32_t K, uint8_t* codes_out, uint8_t* scales_out,
                         Trailer* tr_out = nullptr) {
    if (N % 8 != 0 || K % 32 != 0) return 2;
    if (sec_bytes != section_bytes(N, K)) return 3;
    Trailer tr;
    std::memcpy(&tr, sec + sec_bytes - TRAILER_BYTES, TRAILER_BYTES);
    if (std::memcmp(tr.magic, MAGIC, 8) != 0) return 4;
    if (tr.version != VERSION) return 5;
    if (tr.N != N || tr.K != K) return 6;
    if (tr.ntiles != ntiles_of(N, K)) return 7;
    if (tr_out) *tr_out = tr;

    const std::size_t kh = K / 2;
    const std::size_t kb = K / 32;
    const uint32_t ncb = K / 32;
    const uint32_t nt = ntiles_of(N, K);

    int err = 0;
#pragma omp parallel for schedule(static) reduction(| : err)
    for (long t = 0; t < static_cast<long>(nt); ++t) {
        const uint32_t rt = static_cast<uint32_t>(t) / ncb;
        const uint32_t cb = static_cast<uint32_t>(t) % ncb;
        const uint8_t* ctile = sec + static_cast<std::size_t>(t) * CODES_PER_TILE;
        const uint8_t* mtile = sec + static_cast<std::size_t>(nt) * CODES_PER_TILE + static_cast<std::size_t>(t) * META_PER_TILE;
        uint32_t ranks[8];
        unpack_ranks(mtile, ranks);
        for (uint32_t r = 0; r < 8; ++r) {
            if (ranks[r] >= NSUB) {
                err |= 1;
                continue;
            }
            const uint32_t row = rt * 8 + r;
            uint8_t levels[32];
            unpack_levels(ctile + r * 8, levels);
            uint8_t* dst = codes_out + static_cast<std::size_t>(row) * kh
                                     + static_cast<std::size_t>(cb) * 16;
            for (int i = 0; i < 16; ++i) {
                const int g_lo = g_subsets.gi[ranks[r]][levels[2 * i]];
                const int g_hi = g_subsets.gi[ranks[r]][levels[2 * i + 1]];
                dst[i] = static_cast<uint8_t>(hv41rq::GCODE[g_lo]
                                              | (hv41rq::GCODE[g_hi] << 4));
            }
            if (scales_out)
                scales_out[static_cast<std::size_t>(row) * kb + cb] =
                    mtile[11 + r];
        }
    }
    return err ? 8 : 0;
}

}  // namespace hv41b2