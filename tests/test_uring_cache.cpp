#include <barrier>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#include "storage/expert_cache.hpp"
#include "storage/uring_io.hpp"

namespace fs = std::filesystem;
using namespace promethevs::storage;

namespace {

void fill_pattern(uint8_t* dst, size_t bytes, uint32_t seed) {
    for (size_t i = 0; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>((seed * 131u + i * 17u + (i >> 8)) & 0xFFu);
    }
}

void write_file_bytes(const fs::path& p, const std::vector<uint8_t>& data) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    assert(f.good());
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
    assert(f.good());
}

void test_uring_batched_reads() {
    std::printf("[1/5] test_uring_batched_reads...\n");
    const fs::path nvme_file = "/home/james/promethevs-rocm/build-cpu/test_uring_nvme.bin";
    const fs::path tmp_file = "/tmp/test_uring_tmp.bin";

    // 3 sections (w1, w2, w3), each 8192 bytes (4 KiB aligned).
    constexpr size_t kSecBytes = 8192;
    std::vector<uint8_t> disk(kSecBytes * 3);
    fill_pattern(disk.data() + 0 * kSecBytes, kSecBytes, 11);
    fill_pattern(disk.data() + 1 * kSecBytes, kSecBytes, 22);
    fill_pattern(disk.data() + 2 * kSecBytes, kSecBytes, 33);

    write_file_bytes(nvme_file, disk);
    write_file_bytes(tmp_file, disk);

    UringReader reader(64, 4 * 1024 * 1024, 16);
    assert(reader.is_using_uring());

    int fd_nvme = reader.open_file(nvme_file.string());
    int fd_tmp = reader.open_file(tmp_file.string());
    assert(fd_nvme >= 0);
    assert(fd_tmp >= 0);
    assert(reader.is_fd_direct(fd_nvme));

    // Use slab buffers when available so IORING_OP_READ_FIXED is exercised.
    uint8_t* b0 = reader.fixed_buffer(0);
    uint8_t* b1 = reader.fixed_buffer(1);
    uint8_t* b2 = reader.fixed_buffer(2);
    assert(b0 != nullptr && b1 != nullptr && b2 != nullptr);

    [[maybe_unused]] ReadOp ops[3] = {
        {fd_nvme, 0 * kSecBytes, b0, kSecBytes, 0},
        {fd_nvme, 1 * kSecBytes, b1, kSecBytes, 1},
        {fd_nvme, 2 * kSecBytes, b2, kSecBytes, 2},
    };
    assert(reader.read_batch(ops));
    assert(std::memcmp(b0, disk.data() + 0 * kSecBytes, kSecBytes) == 0);
    assert(std::memcmp(b1, disk.data() + 1 * kSecBytes, kSecBytes) == 0);
    assert(std::memcmp(b2, disk.data() + 2 * kSecBytes, kSecBytes) == 0);

    // Also test unaligned read on O_DIRECT fd + read on /tmp file.
    std::vector<uint8_t> unaligned_buf(1000);
    [[maybe_unused]] ReadOp unaligned_op[2] = {
        {fd_nvme, 123, unaligned_buf.data(), 1000, -1},
        {fd_tmp, kSecBytes, b1, kSecBytes, 1},
    };
    assert(reader.read_batch(unaligned_op));
    assert(std::memcmp(unaligned_buf.data(), disk.data() + 123, 1000) == 0);
    assert(std::memcmp(b1, disk.data() + kSecBytes, kSecBytes) == 0);

    // Mirror picker returns a valid fd.
    [[maybe_unused]] int picked = reader.pick_mirror(fd_nvme, fd_tmp);
    assert(picked == fd_nvme || picked == fd_tmp);

    reader.close_file(fd_nvme);
    reader.close_file(fd_tmp);
    fs::remove(nvme_file);
    fs::remove(tmp_file);
}

void test_concurrent_single_flight() {
    std::printf("[2/5] test_concurrent_single_flight...\n");
    const fs::path pack_file = "/home/james/promethevs-rocm/build-cpu/test_coalesce.bin";
    constexpr size_t kExpertBytes = 16384;
    constexpr int kUniqueKeys = 4;
    constexpr int kThreads = 8;

    std::vector<uint8_t> disk(kUniqueKeys * kExpertBytes);
    for (int k = 0; k < kUniqueKeys; ++k) {
        fill_pattern(disk.data() + k * kExpertBytes, kExpertBytes, 100u + k);
    }
    write_file_bytes(pack_file, disk);

    UringReader reader(64, 2 * 1024 * 1024, 8);
    int fd = reader.open_file(pack_file.string());
    assert(fd >= 0);

    ExpertCache cache(1024 * 1024, &reader, 3, 128);
    for (int k = 0; k < kUniqueKeys; ++k) {
        cache.register_location(0, static_cast<uint16_t>(k), fd,
                                static_cast<uint64_t>(k) * kExpertBytes,
                                kExpertBytes, true);
    }

    std::barrier start_barrier(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&]() {
            start_barrier.arrive_and_wait();
            for (int k = 0; k < kUniqueKeys; ++k) {
                AcquireResult res = cache.acquire(0, static_cast<uint16_t>(k), 0, false);
                assert(res.entry != nullptr);
                assert(!res.substituted);
                assert(res.entry->bytes == kExpertBytes);
                assert(std::memcmp(res.entry->data,
                                   disk.data() + k * kExpertBytes,
                                   kExpertBytes) == 0);
                cache.release(res.entry);
            }
        });
    }
    for (auto& th : threads) th.join();

    [[maybe_unused]] CacheStats st = cache.stats();
    assert(st.io_reads == kUniqueKeys);
    assert(st.bytes_read == kUniqueKeys * kExpertBytes);

    reader.close_file(fd);
    fs::remove(pack_file);
}

void test_dc32_eviction() {
    std::printf("[3/5] test_dc32_eviction...\n");
    const fs::path pack_file = "/home/james/promethevs-rocm/build-cpu/test_dc32.bin";
    constexpr size_t kExpertBytes = 4096;
    constexpr int kNumExperts = 16;

    std::vector<uint8_t> disk(kNumExperts * kExpertBytes);
    for (int i = 0; i < kNumExperts; ++i) {
        fill_pattern(disk.data() + i * kExpertBytes, kExpertBytes, 200u + i);
    }
    write_file_bytes(pack_file, disk);

    UringReader reader(64, 1024 * 1024, 4);
    int fd = reader.open_file(pack_file.string());
    assert(fd >= 0);

    // Capacity for 4 experts (16 KiB).
    ExpertCache cache(4 * kExpertBytes, &reader, 3, 32);
    for (int i = 0; i < kNumExperts; ++i) {
        cache.register_location(1, static_cast<uint16_t>(i), fd,
                                static_cast<uint64_t>(i) * kExpertBytes,
                                kExpertBytes, true);
    }

    // Load and repeatedly hit hot experts 0 and 1.
    for (int rep = 0; rep < 30; ++rep) {
        for (uint16_t hot : {uint16_t(0), uint16_t(1)}) {
            AcquireResult r = cache.acquire(1, hot, 0, false);
            assert(r.entry != nullptr);
            cache.release(r.entry);
        }
    }

    // Scan cold experts 2..15 past capacity.
    for (uint16_t cold = 2; cold < kNumExperts; ++cold) {
        AcquireResult r = cache.acquire(1, cold, 0, false);
        assert(r.entry != nullptr);
        cache.release(r.entry);
    }

    // Hot experts 0 and 1 must still be resident!
    assert(cache.is_resident(1, 0));
    assert(cache.is_resident(1, 1));
    assert(cache.stats().evictions > 0);

    // Verify GPU slot registry.
    cache.set_gpu_slot(1, 0, 7);
    assert(cache.get_gpu_slot(1, 0) == 7);
    assert(cache.get_gpu_slot(1, 99) == -1);

    reader.close_file(fd);
    fs::remove(pack_file);
}

void test_keep3_substitution() {
    std::printf("[4/5] test_keep3_substitution...\n");
    const fs::path pack_file = "/home/james/promethevs-rocm/build-cpu/test_sub.bin";
    constexpr size_t kExpertBytes = 4096;
    constexpr int kNumExperts = 8;

    std::vector<uint8_t> disk(kNumExperts * kExpertBytes);
    for (int i = 0; i < kNumExperts; ++i) {
        fill_pattern(disk.data() + i * kExpertBytes, kExpertBytes, 300u + i);
    }
    write_file_bytes(pack_file, disk);

    UringReader reader(64, 1024 * 1024, 4);
    int fd = reader.open_file(pack_file.string());
    assert(fd >= 0);

    ExpertCache cache(8 * kExpertBytes, &reader, /*max_substitutes=*/3, 128);
    for (int i = 0; i < kNumExperts; ++i) {
        cache.register_location(2, static_cast<uint16_t>(i), fd,
                                static_cast<uint64_t>(i) * kExpertBytes,
                                kExpertBytes, false);
    }

    // Warm expert 0 in layer 2 (rank 0, never substituted).
    AcquireResult r0 = cache.acquire(2, 0, /*rank_in_topk=*/0, /*allow_substitute=*/true);
    assert(r0.entry != nullptr && !r0.substituted && r0.entry->key == make_key(2, 0));
    cache.release(r0.entry);

    // Cold expert 1 with rank_in_topk == 0: NEVER substituted even if allow_substitute == true.
    AcquireResult r1 = cache.acquire(2, 1, /*rank_in_topk=*/0, /*allow_substitute=*/true);
    assert(r1.entry != nullptr && !r1.substituted && r1.entry->key == make_key(2, 1));
    cache.release(r1.entry);

    // Cold expert 2 with allow_substitute == false: NEVER substituted even if rank_in_topk > 0.
    AcquireResult r2 = cache.acquire(2, 2, /*rank_in_topk=*/1, /*allow_substitute=*/false);
    assert(r2.entry != nullptr && !r2.substituted && r2.entry->key == make_key(2, 2));
    cache.release(r2.entry);

    // Cold experts 3, 4, 5 with rank_in_topk > 0 and allow_substitute == true: substituted (up to 3).
    for (uint16_t ex : {uint16_t(3), uint16_t(4), uint16_t(5)}) {
        AcquireResult rs = cache.acquire(2, ex, /*rank_in_topk=*/1, /*allow_substitute=*/true);
        assert(rs.entry != nullptr);
        assert(rs.substituted);
        assert(key_layer(rs.entry->key) == 2);
        cache.release(rs.entry);
    }

    // 4th substitution in same pass (max_substitutes == 3) must load cold expert 6.
    AcquireResult r6 = cache.acquire(2, 6, /*rank_in_topk=*/2, /*allow_substitute=*/true);
    assert(r6.entry != nullptr && !r6.substituted && r6.entry->key == make_key(2, 6));
    cache.release(r6.entry);

    assert(cache.stats().substitutions == 3);

    reader.close_file(fd);
    fs::remove(pack_file);
}

void test_warm_and_cancel() {
    std::printf("[5/5] test_warm_and_cancel...\n");
    const fs::path pack_file = "/home/james/promethevs-rocm/build-cpu/test_warm.bin";
    constexpr size_t kExpertBytes = 4096;
    constexpr int kNumExperts = 64;

    std::vector<uint8_t> disk(kNumExperts * kExpertBytes);
    for (int i = 0; i < kNumExperts; ++i) {
        fill_pattern(disk.data() + i * kExpertBytes, kExpertBytes, 400u + i);
    }
    write_file_bytes(pack_file, disk);

    UringReader reader(64, 1024 * 1024, 4);
    int fd = reader.open_file(pack_file.string());
    assert(fd >= 0);

    ExpertCache cache(kNumExperts * kExpertBytes, &reader, 3, 128);
    std::vector<uint32_t> keys;
    keys.reserve(kNumExperts);
    for (int i = 0; i < kNumExperts; ++i) {
        cache.register_location(3, static_cast<uint16_t>(i), fd,
                                static_cast<uint64_t>(i) * kExpertBytes,
                                kExpertBytes, true);
        keys.push_back(make_key(3, static_cast<uint16_t>(i)));
    }

    cache.warm_from_list(keys);
    cache.warm_cancel();  // Immediate cancel must join cleanly without deadlock or leaks.

    [[maybe_unused]] CacheStats st = cache.stats();
    assert(st.preload_loaded + st.preload_cancelled <= kNumExperts);

    reader.close_file(fd);
    fs::remove(pack_file);
}

}  // namespace

int main() {
    test_uring_batched_reads();
    test_concurrent_single_flight();
    test_dc32_eviction();
    test_keep3_substitution();
    test_warm_and_cancel();
    std::printf("ALL M2 TESTS PASSED\n");
    return 0;
}
