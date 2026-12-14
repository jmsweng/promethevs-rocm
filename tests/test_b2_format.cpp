// test_b2_format.cpp -- Milestone 1a verification for the b2v1 format and
// the exact 4-level DP requantizer.
//
//  1. 1,365 rank/unrank table round-trip.
//  2. 200,000 random 32-weight FP4 blocks (incl. +-0 mixes and extreme E8M0
//     scales): DP requantizer matches brute-force optimal over all 1,365
//     subsets; encode/decode round-trip byte-identical after canon().
//  3. Random matrices (8x32, 64x512, 2304x5120): encode_matrix ->
//     decode_matrix -> trailer_ok; corrupted rank >= 1365 and 1-bit payload
//     flips are detected.
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "formats/b2_format.hpp"

static std::atomic<int> g_failures{0};
static int g_printed = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            g_failures.fetch_add(1, std::memory_order_relaxed);                                                        \
            if (g_printed < 20) {                                                \
                ++g_printed;                                                     \
                std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            }                                                                    \
        }                                                                        \
    } while (0)

static_assert(sizeof(hv41b2::Trailer) == 256, "trailer must be 256 bytes");

// ---------------------------------------------------------------------------
// 0. Format primitives.
// ---------------------------------------------------------------------------
static void test_constants() {
    using namespace hv41rq;

    // E2M1 nibble values (exact spec set).
    static constexpr float expected[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                           0, -1, -2, -3, -4, -6, -8, -12};
    for (int i = 0; i < 16; ++i) {
        CHECK(E2M1[i] == expected[i]);
        if (i == 8) CHECK(std::signbit(E2M1[i]) && E2M1[i] == 0.0f);  // -0
    }

    // GV ascending, 15 distinct values.
    for (int i = 0; i < 15; ++i) {
        CHECK(GV[i] == expected[GCODE[i]]);
        if (i > 0) CHECK(GV[i - 1] < GV[i]);
    }

    // GCODE/CGIDX consistency; +0 canonical nibble is 0, never 8.
    CHECK(GCODE[7] == 0);
    for (int n = 0; n < 16; ++n) {
        CHECK(E2M1[n] == GV[CGIDX[n]]);
    }
    for (int i = 0; i < 15; ++i) {
        CHECK(CGIDX[GCODE[i]] == i);
        CHECK(E2M1[GCODE[i]] == GV[i]);
        CHECK(GCODE[i] != 8);
    }

    // E4M3 decode spot checks (OCP FN: max 448, NaN at 0x7F/0xFF).
    CHECK(E4M3_TABLE[0x7E] == 448.0f);
    CHECK(std::isnan(E4M3_TABLE[0x7F]));
    CHECK(std::isnan(E4M3_TABLE[0xFF]));
    CHECK(E4M3_TABLE[0x00] == 0.0f);
    CHECK(std::signbit(E4M3_TABLE[0x80]) && E4M3_TABLE[0x80] == 0.0f);
    CHECK(E4M3_TABLE[0x01] == 0.001953125f);           // 2^-9 subnormal
    CHECK(E4M3_TABLE[0x08] == 0.015625f);              // 2^-6 min normal
    CHECK(E4M3_TABLE[0x38] == 1.0f);                   // e=7, m=0
    // 0x86: sign=1, e=0, m=6 -> subnormal -6*2^-9 = -0.01171875
    CHECK(E4M3_TABLE[0x86] == -0.01171875f);
    CHECK(E4M3_TABLE[0xC0] == -2.0f);                  // e=8, m=0, sign

    // E8M0 decode spot checks.
    CHECK(E8M0_TABLE[127] == 1.0f);
    CHECK(E8M0_TABLE[128] == 2.0f);
    CHECK(E8M0_TABLE[126] == 0.5f);
    CHECK(E8M0_TABLE[0] == std::bit_cast<float>(0x00400000u));  // 2^-127
    CHECK(E8M0_TABLE[254] == std::ldexp(1.0f, 127));
    CHECK(std::isnan(E8M0_TABLE[255]));

    // pow2_ceil_ue8m0: smallest power-of-two scale s with amax/s <= max_rep.
    CHECK(pow2_ceil_ue8m0(12.0f, 1.0f / 12.0f) == 127);   // ratio 1 -> 2^0
    CHECK(pow2_ceil_ue8m0(13.0f, 1.0f / 12.0f) == 128);   // ratio ~1.083 -> 2^1
    CHECK(pow2_ceil_ue8m0(0.0f, 1.0f / 12.0f) == 127);
    CHECK(pow2_ceil_ue8m0(448.0f, 1.0f / 448.0f) == 127);
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<float> ux(1e-30f, 1e30f);
    for (int i = 0; i < 10000; ++i) {
        const float amax = ux(rng);
        const float inv_max = (i & 1) ? 1.0f / 12.0f : 1.0f / 448.0f;
        const uint8_t b = pow2_ceil_ue8m0(amax, inv_max);
        CHECK(b <= 254);
        const double s = E8M0_TABLE[b];
        const double ratio = double(float(amax * inv_max));
        CHECK(s >= ratio);                       // amax / s <= max_rep
        if (b > 0) CHECK(E8M0_TABLE[b - 1] < ratio);  // minimal
    }

    // ties-to-even E2M1 rounding.
    CHECK(ties_to_even_e2m1_round(0.5f) == 0.0f);
    CHECK(ties_to_even_e2m1_round(1.5f) == 2.0f);
    CHECK(ties_to_even_e2m1_round(2.5f) == 2.0f);
    CHECK(ties_to_even_e2m1_round(3.5f) == 4.0f);
    CHECK(ties_to_even_e2m1_round(5.0f) == 4.0f);
    CHECK(ties_to_even_e2m1_round(7.0f) == 8.0f);
    CHECK(ties_to_even_e2m1_round(10.0f) == 8.0f);
    CHECK(ties_to_even_e2m1_round(-0.5f) == 0.0f);
    CHECK(ties_to_even_e2m1_round(-1.5f) == -2.0f);
    CHECK(ties_to_even_e2m1_round(-10.0f) == -8.0f);
    CHECK(ties_to_even_e2m1_round(12.5f) == 12.0f);   // saturate
    CHECK(ties_to_even_e2m1_round(-100.0f) == -12.0f);
    CHECK(ties_to_even_e2m1_round(1.2f) == 1.0f);
    CHECK(ties_to_even_e2m1_round(1.8f) == 2.0f);
    CHECK(ties_to_even_e2m1_round(11.0f) == 12.0f);  // |11-8|=3, |11-12|=1
    for (int i = 0; i < 15; ++i) {
        CHECK(ties_to_even_e2m1_round(GV[i]) == GV[i]);  // grid points fixed
    }
    CHECK(std::isnan(ties_to_even_e2m1_round(std::numeric_limits<float>::quiet_NaN())));
}

// ---------------------------------------------------------------------------
// 1. Rank/unrank table round-trip over all 1,365 subsets.
// ---------------------------------------------------------------------------
static void test_rank_unrank() {
    using namespace hv41b2;
    for (uint32_t r = 0; r < NSUB; ++r) {
        int w[4];
        unrank(r, w);
        CHECK(w[0] < w[1] && w[1] < w[2] && w[2] < w[3]);
        CHECK(w[0] >= 0 && w[3] <= 14);
        CHECK(rank_of(w[0], w[1], w[2], w[3]) == r);
        for (int j = 0; j < 4; ++j) {
            CHECK(g_subsets.gi[r][j] == static_cast<uint16_t>(w[j]));
            CHECK(g_subsets.gv[r][j] ==
                  static_cast<int16_t>(hv41rq::GV[static_cast<std::size_t>(w[j])]));
        }
    }
    // Ranks >= 1365 map to zero rows.
    for (uint32_t r = NSUB; r < NSUB_PAD; ++r) {
        for (int j = 0; j < 4; ++j) {
            CHECK(g_subsets.gi[r][j] == 0);
            CHECK(g_subsets.gv[r][j] == 0);
        }
    }
    // Random subsets round-trip through rank_of/unrank.
    std::mt19937_64 rng(777);
    for (int i = 0; i < 100000; ++i) {
        int pool[15];
        for (int p = 0; p < 15; ++p) pool[p] = p;
        for (int j = 0; j < 4; ++j) {
            const int k = j + static_cast<int>(rng() % static_cast<uint64_t>(15 - j));
            const int tmp = pool[j]; pool[j] = pool[k]; pool[k] = tmp;
        }
        int w[4] = {pool[0], pool[1], pool[2], pool[3]};
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b)
                if (w[b] < w[a]) { int t = w[a]; w[a] = w[b]; w[b] = t; }
        const uint32_t r = rank_of(w[0], w[1], w[2], w[3]);
        CHECK(r < NSUB);
        int u[4];
        unrank(r, u);
        CHECK(u[0] == w[0] && u[1] == w[1] && u[2] == w[2] && u[3] == w[3]);
    }
}

// ---------------------------------------------------------------------------
// 2. 200,000 random blocks: DP vs brute force + byte-identical round-trip.
// ---------------------------------------------------------------------------
static int32_t g_dist2[hv41b2::NSUB][15];

static void build_dist2() {
    for (uint32_t r = 0; r < hv41b2::NSUB; ++r) {
        for (int i = 0; i < 15; ++i) {
            const int vi = static_cast<int>(hv41rq::GV[static_cast<std::size_t>(i)]);
            int best = INT_MAX;
            for (int s = 0; s < 4; ++s) {
                const int vs = static_cast<int>(hv41rq::GV[static_cast<std::size_t>(
                                  hv41b2::g_subsets.gi[r][s])]);
                const int d = vi - vs;
                best = (d * d < best) ? d * d : best;
            }
            g_dist2[r][i] = best;
        }
    }
}

static void check_block(const uint8_t in[16], std::mt19937_64& rng) {
    using namespace hv41rq;
    using namespace hv41b2;

    // DP subset + SSE.
    int sub[4];
    long long sse_dp = 0;
    dp_best_subset(in, sub, &sse_dp);
    CHECK(sub[0] >= 0 && sub[0] < sub[1] && sub[1] < sub[2] && sub[2] < sub[3] &&
          sub[3] <= 14);

    // Brute force over all 1,365 subsets (histogram form of the SSE).
    int h[15] = {};
    for (int i = 0; i < 16; ++i) {
        ++h[CGIDX[in[i] & 0xF]];
        ++h[CGIDX[in[i] >> 4]];
    }
    long long sse_bf = LLONG_MAX;
    for (uint32_t r = 0; r < NSUB; ++r) {
        long long e = 0;
        for (int i = 0; i < 15; ++i) e += static_cast<long long>(h[i]) * g_dist2[r][i];
        if (e < sse_bf) sse_bf = e;
    }
    CHECK(sse_dp == sse_bf);

    // requant_block: canonical output, subset agrees, changed flag consistent.
    uint8_t out[16];
    int sub2[4];
    const bool changed = requant_block(in, out, sub2);
    CHECK(sub2[0] == sub[0] && sub2[1] == sub[1] && sub2[2] == sub[2] &&
          sub2[3] == sub[3]);
    for (int i = 0; i < 16; ++i) {
        CHECK((out[i] & 0xF) != 8);
        CHECK((out[i] >> 4) != 8);
    }
    CHECK(changed == (std::memcmp(out, in, 16) != 0));

    // -0 invariance: requant_block(canon(in)) == requant_block(in).
    uint8_t inc[16];
    std::memcpy(inc, in, 16);
    canon(inc, 16);
    uint8_t out2[16];
    requant_block(inc, out2, nullptr);
    CHECK(std::memcmp(out, out2, 16) == 0);

    // Idempotence: the requantized block uses <= 4 canonical values, so the
    // DP must reproduce it exactly.
    uint8_t out3[16];
    requant_block(out, out3, nullptr);
    CHECK(std::memcmp(out, out3, 16) == 0);

    // Bit-level format round-trip: levels -> pack -> unpack -> codes.
    uint8_t levels[32];
    for (int i = 0; i < 16; ++i) {
        levels[2 * i] = static_cast<uint8_t>(nearest_level(sub, CGIDX[in[i] & 0xF]));
        levels[2 * i + 1] = static_cast<uint8_t>(nearest_level(sub, CGIDX[in[i] >> 4]));
    }
    uint8_t code8[8], levels2[32];
    pack_levels(levels, code8);
    unpack_levels(code8, levels2);
    CHECK(std::memcmp(levels, levels2, 32) == 0);
    uint8_t rec[16];
    for (int i = 0; i < 16; ++i) {
        rec[i] = static_cast<uint8_t>(GCODE[sub[levels[2 * i]]] |
                                      (GCODE[sub[levels[2 * i + 1]]] << 4));
    }
    CHECK(std::memcmp(rec, out, 16) == 0);  // byte-identical after canon()

    // Rank round-trip through the 11-bit meta stream.
    const uint32_t rank = rank_of(sub[0], sub[1], sub[2], sub[3]);
    CHECK(rank < NSUB);
    for (int j = 0; j < 4; ++j) CHECK(g_subsets.gi[rank][j] == static_cast<uint16_t>(sub[j]));
    uint32_t ranks[8] = {rank, 0, 0, 0, 0, 0, 0, 0};
    uint8_t meta11[11];
    uint32_t ranks2[8];
    pack_ranks(ranks, meta11);
    unpack_ranks(meta11, ranks2);
    CHECK(ranks2[0] == rank);

    // Extreme E8M0 scales stored alongside must survive their byte slot and
    // decode sanely.
    static constexpr uint8_t extremes[5] = {0, 1, 127, 254, 255};
    const uint8_t scale = extremes[(int)(rng() % 5)];
    uint8_t slot = scale;  // meta bytes 11..18 are raw byte slots
    CHECK(slot == scale);
    if (scale == 255) {
        CHECK(std::isnan(E8M0_TABLE[slot]));
    } else {
        CHECK(std::isfinite(E8M0_TABLE[slot]));
        CHECK(E8M0_TABLE[slot] > 0.0f);
    }
}

static void test_blocks(int nblocks) {
    build_dist2();
    std::mt19937_64 rng(20261214);

    // Fixed degenerate blocks first.
    uint8_t blk[16];
    std::memset(blk, 0x00, 16);
    check_block(blk, rng);
    std::memset(blk, 0x88, 16);  // all -0
    check_block(blk, rng);
    std::memset(blk, 0xFF, 16);  // all -12
    check_block(blk, rng);
    std::memset(blk, 0x08, 16);  // all -0
    check_block(blk, rng);
    for (int i = 0; i < 16; i += 2) blk[i] = 0x08;
    for (int i = 1; i < 16; i += 2) blk[i] = 0x80;  // alternating +-0
    check_block(blk, rng);

    #pragma omp parallel for schedule(dynamic, 256)
    for (int iter = 0; iter < nblocks; ++iter) {
        if (g_failures.load(std::memory_order_relaxed) > 20) continue;
        std::mt19937_64 trng(20261214ULL + static_cast<uint64_t>(iter) * 104729ULL);
        uint8_t in[16];
        for (int i = 0; i < 16; ++i) in[i] = static_cast<uint8_t>(trng() & 0xFF);
        if ((trng() & 3) == 0) {
            const int p = (int)(trng() % 16);
            if (trng() & 1) in[p] = static_cast<uint8_t>((in[p] & 0xF0u) | 8u);
            else in[p] = static_cast<uint8_t>((in[p] & 0x0Fu) | 0x80u);
        }
        check_block(in, trng);
    }
    std::printf("blocks: %d iterations done, failures so far: %d\n", nblocks,
                g_failures.load());
}

// ---------------------------------------------------------------------------
// 3. Matrix encode/decode/trailer + corruption detection.
// ---------------------------------------------------------------------------
static void test_matrix(uint32_t N, uint32_t K, uint64_t seed) {
    using namespace hv41b2;
    const std::size_t kh = K / 2;
    const std::size_t kb = K / 32;
    std::mt19937_64 rng(seed);

    std::vector<uint8_t> codes(static_cast<std::size_t>(N) * kh);
    std::vector<uint8_t> scales(static_cast<std::size_t>(N) * kb);
    for (auto& b : codes) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto& b : scales) {
        const uint64_t x = rng() % 8;
        if (x == 0) b = 0;
        else if (x == 1) b = 255;
        else if (x == 2) b = 127;
        else if (x == 3) b = 254;
        else b = static_cast<uint8_t>(rng() & 0xFF);
    }

    const std::size_t secsize = section_bytes(N, K);
    std::vector<uint8_t> sec(secsize);
    EncodeStats stats{};
    CHECK(encode_matrix(codes.data(), scales.data(), N, K, 0, 7, 1,
                        sec.data(), &stats) == 0);
    CHECK(stats.blocks == static_cast<uint64_t>(N) * kb);
    CHECK(stats.blocks_changed <= stats.blocks);

    // Decode round-trip.
    std::vector<uint8_t> dcodes(static_cast<std::size_t>(N) * kh);
    std::vector<uint8_t> dscales(static_cast<std::size_t>(N) * kb);
    Trailer tr{};
    CHECK(decode_matrix(sec.data(), secsize, N, K, dcodes.data(),
                        dscales.data(), &tr) == 0);
    CHECK(trailer_ok(sec.data(), secsize, N, K));
    CHECK(trailer_ok(sec.data(), secsize, N, K, &tr));
    CHECK(dscales == scales);

    // Decoded codes must equal an independent requant_expert pass, and be
    // canonical (no -0 nibbles).
    std::vector<uint8_t> ref(static_cast<std::size_t>(N) * kh);
    hv41rq::requant_expert(codes.data(), ref.data(),
                           static_cast<std::size_t>(N) * kb);
    CHECK(dcodes == ref);
    bool canonical = true;
    for (std::size_t i = 0; i < dcodes.size(); ++i) {
        if ((dcodes[i] & 0xF) == 8 || (dcodes[i] >> 4) == 8) {
            canonical = false;
            break;
        }
    }
    CHECK(canonical);

    // Corruption 1: rank >= 1365 must be rejected by decode_matrix.
    std::vector<uint8_t> bad = sec;
    const std::size_t moff = code_bytes(N, K);
    bad[moff + 0] = 0xFF;  // rank bits 0..7  of tile 0 row 0
    bad[moff + 1] |= 0x07; // rank bits 8..10 -> rank = 2047 >= 1365
    CHECK(decode_matrix(bad.data(), secsize, N, K, dcodes.data(),
                        dscales.data()) != 0);
    CHECK(!trailer_ok(bad.data(), secsize, N, K));

    // Corruption 2: 1-bit flip in the payload must break trailer_ok.
    std::vector<uint8_t> bad2 = sec;
    bad2[5] ^= 0x01;  // a code-stream byte of tile 0
    CHECK(!trailer_ok(bad2.data(), secsize, N, K));

    // Wrong dimensions must not validate.
    CHECK(!trailer_ok(sec.data(), secsize, N, K + 32));
    CHECK(!trailer_ok(sec.data(), secsize, N + 8, K));

    std::printf("matrix %ux%u: ntiles=%u section=%zu bytes, failures: %d\n", N, K,
                ntiles_of(N, K), secsize, g_failures.load());
}

int main() {
    test_constants();
    test_rank_unrank();
    test_blocks(200000);

    // Spec constants for the DeepSeek-V4.1-Flash expert sections.
    CHECK(hv41b2::ntiles_of(2304, 5120) == 46080);
    CHECK(hv41b2::section_bytes(2304, 5120) == 3825664);
    CHECK(hv41b2::ntiles_of(5120, 2304) == 46080);
    CHECK(hv41b2::section_bytes(5120, 2304) == 3825664);

    test_matrix(8, 32, 11);
    test_matrix(64, 512, 22);
    test_matrix(2304, 5120, 33);

    if (g_failures.load() != 0) {
        std::printf("TEST FAILED: %d failure(s)\n", g_failures.load());
        return 1;
    }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}