#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "storage/uring_io.hpp"

namespace promethevs::storage {

inline constexpr uint32_t make_key(uint16_t layer, uint16_t expert) {
    return (uint32_t(layer) << 16) | uint32_t(expert);
}

inline constexpr uint16_t key_layer(uint32_t key) {
    return static_cast<uint16_t>(key >> 16);
}

inline constexpr uint16_t key_expert(uint32_t key) {
    return static_cast<uint16_t>(key & 0xFFFFu);
}

struct ExpertEntry {
    uint32_t key = 0;
    uint8_t* data = nullptr;
    size_t bytes = 0;
    uint32_t dc32_score = 0;
    int32_t gpu_slot = -1;
    uint32_t pin_count = 0;
    bool is_b2 = false;
};

struct AcquireResult {
    const ExpertEntry* entry = nullptr;
    bool hit = false;
    bool substituted = false;
};

struct CacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t io_reads = 0;
    uint64_t bytes_read = 0;
    uint64_t evictions = 0;
    uint64_t substitutions = 0;
    uint64_t coalesced_waits = 0;
    uint64_t preload_loaded = 0;
    uint64_t preload_cancelled = 0;
};

class ExpertCache {
public:
    ExpertCache(size_t capacity_bytes,
                UringReader* reader,
                uint32_t max_substitutes = 3,
                uint64_t decay_interval = 128);
    ~ExpertCache();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    void register_location(uint16_t layer, uint16_t expert,
                           int fd, uint64_t offset, size_t bytes,
                           bool is_b2, uint64_t expected_hash = 0);

    AcquireResult acquire(uint16_t layer, uint16_t expert,
                          int rank_in_topk, bool allow_substitute);

    // Parallel io_uring batch-load of all non-resident experts in `experts` for `layer`.
    void prefetch_batch(uint16_t layer, const std::vector<uint16_t>& experts);

    // Non-blocking background prefetch of `experts` for `layer` (1-deep coalesced slot).
    void prefetch_async(uint16_t layer, std::vector<uint16_t> experts);

    void release(const ExpertEntry* entry);

    void set_gpu_slot(uint16_t layer, uint16_t expert, int32_t slot);
    int32_t get_gpu_slot(uint16_t layer, uint16_t expert) const;

    void warm_from_list(std::vector<uint32_t> keys);
    void warm_cancel();

    CacheStats stats() const;
    size_t resident_count() const;
    size_t used_bytes() const;
    bool is_resident(uint16_t layer, uint16_t expert) const;
    bool all_resident(uint16_t layer, const std::vector<uint16_t>& experts) const;

private:
    struct Location {
        int fd = -1;
        uint64_t offset = 0;
        size_t bytes = 0;
        bool is_b2 = false;
        uint64_t expected_hash = 0;
    };

    struct Inflight {
        std::condition_variable cv;
        bool done = false;
        bool ok = false;
    };

    void maybe_decay_locked();
    void evict_for_locked(size_t needed_bytes);
    uint8_t* alloc_slot_locked(size_t alloc_bytes);
    void recycle_slot_locked(uint8_t* ptr, size_t alloc_bytes);
    ExpertEntry* find_substitute_locked(uint16_t layer, uint32_t exclude_key) const;
    bool load_key_as_leader(uint32_t key, const Location& loc,
                            uint32_t initial_pins, ExpertEntry*& out_entry);
    void prefetch_worker_loop();

    size_t capacity_bytes_ = 0;
    UringReader* reader_ = nullptr;
    uint32_t max_substitutes_ = 3;
    uint64_t decay_interval_ = 128;

    mutable std::mutex mu_;
    size_t used_bytes_ = 0;
    uint64_t access_count_ = 0;
    CacheStats stats_{};

    std::unordered_map<uint32_t, Location> locations_;
    std::unordered_map<uint32_t, std::unique_ptr<ExpertEntry>> entries_;
    std::unordered_map<uint32_t, std::shared_ptr<Inflight>> inflight_;
    std::unordered_map<uint32_t, int32_t> gpu_slots_;
    std::unordered_map<uint16_t, uint32_t> layer_sub_counts_;
    std::vector<std::pair<size_t, uint8_t*>> free_slots_;

    std::atomic<bool> warm_cancel_flag_{false};
    std::thread warm_thread_;

    std::mutex prefetch_mu_;
    std::condition_variable prefetch_cv_;
    bool prefetch_stop_ = false;
    bool prefetch_pending_ = false;
    uint16_t prefetch_layer_ = 0;
    std::vector<uint16_t> prefetch_experts_;
    std::thread prefetch_thread_;
};

}  // namespace promethevs::storage
