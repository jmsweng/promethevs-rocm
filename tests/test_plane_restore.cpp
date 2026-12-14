// test_plane_restore.cpp -- Milestone 1b verification for the plv1 correction
// plane format and AVX2 restore.
//
//  1. Byte-exact round-trip (zero_sign=true) on random FP4 matrices (8x32,
//     64x512, 2304x5120) with heavy +-0 mixes (nibbles 0 and 8).
//  2. Canonical mode (zero_sign=false): -0 becomes +0, all values match.
//  3. OpenMP multi-threaded restore_matrix and restore_expert (w1/w2/w3).
//  4. Custom Codebook round-trip and mismatch rejection.
//  5. Negative tests: wrong b2 pairing hash -> rc == 1; flipped field bit
//     changes output; invalid b2 rank >= 1365 -> non-zero (rc == 2).
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "formats/plane_format.hpp"

static std::atomic<int> g_failures{0};
static int g_printed = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            g_failures.fetch_add(1, std::memory_order_relaxed);             \
            if (g_printed < 20) {                                           \
                ++g_printed;                                                \
                std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            }                                                               \
        }                                                                   \
    } while (0)

static_assert(sizeof(hv41pl::SecHdr) == 256, "SecHdr must be 256 bytes");

static void gen_random_fp4(uint32_t N, uint32_t K, uint64_t seed,
                           std::vector<uint8_t>& codes,
                           std::vector<uint8_t>& scales) {
    std::mt19937_64 rng(seed);
    const std::size_t kh = K / 2;
    const std::size_t kb = K / 32;
    codes.resize(static_cast<std::size_t>(N) * kh);
    scales.resize(static_cast<std::size_t>(N) * kb);

    auto rand_nib = [&]() -> uint8_t {
        const uint64_t r = rng();
        const uint32_t sel = static_cast<uint32_t>(r & 7u);
        if (sel < 2u) return 0u;  // +0 (~25%)
        if (sel < 4u) return 8u;  // -0 (~25%)
        return static_cast<uint8_t>((r >> 3) & 0xFu);
    };

    for (std::size_t i = 0; i < codes.size(); ++i) {
        const uint8_t lo = rand_nib();
        const uint8_t hi = rand_nib();
        codes[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (std::size_t i = 0; i < scales.size(); ++i) {
        scales[i] = static_cast<uint8_t>((rng() % 255u));  // valid E8M0 [0..254]
    }
}

static void test_roundtrip(uint32_t N, uint32_t K, bool zero_sign, int nthreads, uint64_t seed) {
    std::vector<uint8_t> src_codes, src_scales;
    gen_random_fp4(N, K, seed, src_codes, src_scales);

    std::vector<uint8_t> b2sec(hv41b2::section_bytes(N, K));
    CHECK(hv41b2::encode_matrix(src_codes.data(), src_scales.data(), N, K,
                                0, 0, 0, b2sec.data()) == 0);

    std::vector<uint8_t> plsec;
    CHECK(hv41pl::encode_section(src_codes.data(), src_scales.data(), b2sec.data(),
                                 N, K, zero_sign, 0, 0, 0, plsec,
                                 hv41pl::default_codebook(), nthreads) == 0);

    hv41pl::SecHdr hdr{};
    std::memcpy(&hdr, plsec.data(), sizeof(hdr));
    CHECK(std::memcmp(hdr.magic, hv41pl::SEC_MAGIC, 8) == 0);
    CHECK(hdr.version == hv41pl::VERSION);
    CHECK(hdr.N == N && hdr.K == K);
    CHECK(hdr.section_bytes == plsec.size());
    CHECK(hdr.section_bytes % 4096 == 0);
    CHECK(hdr.section_bytes >= hdr.patch_off + hdr.patch_bytes + hv41pl::PATCH_SLACK);

    std::vector<uint8_t> out_codes(src_codes.size(), 0xAA);
    std::vector<uint8_t> out_scales(src_scales.size(), 0xAA);
    const int rc = hv41pl::restore_matrix(b2sec.data(), plsec.data(), N, K,
                                          out_codes.data(), out_scales.data(),
                                          nthreads, true, nullptr);
    CHECK(rc == 0);
    CHECK(out_scales == src_scales);

    if (zero_sign) {
        std::size_t mismatches = 0;
        bool saw_neg_zero = false;
        for (std::size_t i = 0; i < src_codes.size(); ++i) {
            if ((src_codes[i] & 0xFu) == 8u || (src_codes[i] >> 4) == 8u) {
                saw_neg_zero = true;
            }
            if (out_codes[i] != src_codes[i]) ++mismatches;
        }
        CHECK(saw_neg_zero);
        CHECK(mismatches == 0);
    } else {
        std::vector<uint8_t> expected = src_codes;
        hv41b2::canon(expected.data(), expected.size());
        CHECK(out_codes == expected);
        for (std::size_t i = 0; i < out_codes.size(); ++i) {
            CHECK((out_codes[i] & 0xFu) != 8u);
            CHECK((out_codes[i] >> 4) != 8u);
        }
    }

    std::printf("  roundtrip %ux%u zero_sign=%d threads=%d: OK (pl_bytes=%zu, esc=%llu, zero=%llu)\n",
                N, K, zero_sign ? 1 : 0, nthreads, plsec.size(),
                static_cast<unsigned long long>(hdr.esc_weights),
                static_cast<unsigned long long>(hdr.zero_weights));
}

static void test_expert_and_custom_cb() {
    const uint32_t Ns[3] = {64, 32, 64};
    const uint32_t Ks[3] = {128, 64, 128};

    hv41pl::Codebook custom_cb = hv41pl::default_codebook();
    // Reverse f=1 and f=2 where both are valid to verify custom codebook path.
    for (int a = 1; a < 15; ++a) {
        for (int b = 1; b < 15; ++b) {
            std::swap(custom_cb.top7[a][b][1], custom_cb.top7[a][b][2]);
        }
    }

    std::vector<uint8_t> src_c[3], src_s[3], b2[3], pl[3], out_c[3], out_s[3];
    for (int m = 0; m < 3; ++m) {
        gen_random_fp4(Ns[m], Ks[m], 9000ULL + m, src_c[m], src_s[m]);
        b2[m].resize(hv41b2::section_bytes(Ns[m], Ks[m]));
        CHECK(hv41b2::encode_matrix(src_c[m].data(), src_s[m].data(), Ns[m], Ks[m],
                                    1, 2, static_cast<uint32_t>(m), b2[m].data()) == 0);
        CHECK(hv41pl::encode_section(src_c[m].data(), src_s[m].data(), b2[m].data(),
                                     Ns[m], Ks[m], true, 1, 2, static_cast<uint32_t>(m),
                                     pl[m], custom_cb, 2) == 0);
        out_c[m].resize(src_c[m].size());
        out_s[m].resize(src_s[m].size());
    }

    const uint8_t* b2_ptrs[3] = {b2[0].data(), b2[1].data(), b2[2].data()};
    const uint8_t* pl_ptrs[3] = {pl[0].data(), pl[1].data(), pl[2].data()};
    uint8_t* oc_ptrs[3] = {out_c[0].data(), out_c[1].data(), out_c[2].data()};
    uint8_t* os_ptrs[3] = {out_s[0].data(), out_s[1].data(), out_s[2].data()};

    // Wrong codebook (default instead of custom) must fail with rc == 1.
    CHECK(hv41pl::restore_expert(b2_ptrs, pl_ptrs, Ns, Ks, oc_ptrs, os_ptrs, 2, true, nullptr) == 1);

    // Matching custom codebook succeeds byte-for-byte.
    CHECK(hv41pl::restore_expert(b2_ptrs, pl_ptrs, Ns, Ks, oc_ptrs, os_ptrs, 2, true, &custom_cb) == 0);
    for (int m = 0; m < 3; ++m) {
        CHECK(out_c[m] == src_c[m]);
        CHECK(out_s[m] == src_s[m]);
    }
    std::printf("  expert w1/w2/w3 + custom codebook: OK\n");
}

static void test_negative() {
    const uint32_t N = 64, K = 128;
    std::vector<uint8_t> src_c, src_s;
    gen_random_fp4(N, K, 424242ULL, src_c, src_s);

    std::vector<uint8_t> b2sec(hv41b2::section_bytes(N, K));
    CHECK(hv41b2::encode_matrix(src_c.data(), src_s.data(), N, K, 0, 0, 0, b2sec.data()) == 0);

    std::vector<uint8_t> plsec;
    CHECK(hv41pl::encode_section(src_c.data(), src_s.data(), b2sec.data(),
                                 N, K, true, 0, 0, 0, plsec) == 0);

    std::vector<uint8_t> out_c(src_c.size()), out_s(src_s.size());

    // 1. Wrong b2 pairing hash -> rc == 1.
    {
        std::vector<uint8_t> bad_b2 = b2sec;
        bad_b2[0] ^= 0x01u;
        const int rc = hv41pl::restore_matrix(bad_b2.data(), plsec.data(), N, K,
                                              out_c.data(), out_s.data(), 1, true);
        CHECK(rc == 1);
    }

    // 2. Flipped field bit changes output.
    {
        std::vector<uint8_t> bad_pl = plsec;
        hv41pl::SecHdr hdr{};
        std::memcpy(&hdr, bad_pl.data(), sizeof(hdr));
        bad_pl[hdr.field_off] ^= 0x01u;
        const int rc = hv41pl::restore_matrix(b2sec.data(), bad_pl.data(), N, K,
                                              out_c.data(), out_s.data(), 1, true);
        CHECK(rc == 0);
        CHECK(out_c != src_c);
    }

    // 3. Invalid b2 rank >= 1365 -> non-zero (rc == 2).
    {
        std::vector<uint8_t> bad_b2 = b2sec;
        // Set all 11-bit ranks in tile 0 to 0x7FF (2047 >= 1365).
        std::memset(bad_b2.data() + hv41b2::code_bytes(N, K), 0xFF, 11);
        // Bypass pairing hash check so restore_groups hits the rank check.
        const int rc = hv41pl::restore_matrix(bad_b2.data(), plsec.data(), N, K,
                                              out_c.data(), out_s.data(), 1, false);
        CHECK(rc == 2);
    }

    std::printf("  negative tests (pairing mismatch, flipped field bit, invalid rank): OK\n");
}


int main() {
    std::printf("Running test_plane_restore...\n");
    test_roundtrip(8, 32, true, 1, 101);
    test_roundtrip(64, 512, true, 1, 202);
    test_roundtrip(2304, 5120, true, 1, 303);
    test_roundtrip(2304, 5120, true, 4, 304);
    test_roundtrip(64, 512, false, 2, 404);
    test_expert_and_custom_cb();
    test_negative();

    if (g_failures.load() == 0) {
        std::printf("ALL PASSED\n");
        return 0;
    }
    std::printf("FAILED: %d checks\n", g_failures.load());
    return 1;
}
