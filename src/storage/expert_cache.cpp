#include "storage/expert_cache.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace promethevs::storage {

namespace {

inline size_t align_up_4k(size_t n) {
    if (n == 0) return UringReader::kAlign;
    return (n + UringReader::kAlign - 1) & ~(UringReader::kAlign - 1);
}

}  // namespace

ExpertCache::ExpertCache(size_t capacity_bytes,
                         UringReader* reader,
                         uint32_t max_substitutes,
                         uint64_t decay_interval)
    : capacity_bytes_(capacity_bytes),
      reader_(reader),
      max_substitutes_(max_substitutes),
      decay_interval_(std::max<uint64_t>(1, decay_interval)) {}

ExpertCache::~ExpertCache() {
    {
        std::lock_guard<std::mutex> plk(prefetch_mu_);
        prefetch_stop_ = true;
    }
    prefetch_cv_.notify_one();
    if (prefetch_thread_.joinable()) {
        prefetch_thread_.join();
    }

    warm_cancel();
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& [k, entry] : entries_) {
        if (entry && entry->data != nullptr) {
            std::free(entry->data);
            entry->data = nullptr;
        }
    }
    entries_.clear();
    for (auto& [sz, ptr] : free_slots_) {
        (void)sz;
        std::free(ptr);
    }
    free_slots_.clear();
    used_bytes_ = 0;
}

uint8_t* ExpertCache::alloc_slot_locked(size_t alloc_bytes) {
    for (std::size_t i = 0; i < free_slots_.size(); ++i) {
        if (free_slots_[i].first == alloc_bytes) {
            uint8_t* ptr = free_slots_[i].second;
            free_slots_[i] = free_slots_.back();
            free_slots_.pop_back();
            return ptr;
        }
    }
    auto* ptr = static_cast<uint8_t*>(std::aligned_alloc(UringReader::kAlign, alloc_bytes));
#ifdef __linux__
    if (ptr && alloc_bytes >= (2u << 20)) {
        (void)::madvise(ptr, alloc_bytes, MADV_HUGEPAGE);
    }
#endif
    return ptr;
}

void ExpertCache::recycle_slot_locked(uint8_t* ptr, size_t alloc_bytes) {
    if (!ptr) return;
    if (free_slots_.size() < 64) {
        free_slots_.emplace_back(alloc_bytes, ptr);
    } else {
        std::free(ptr);
    }
}

bool ExpertCache::all_resident(uint16_t layer, const std::vector<uint16_t>& experts) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (uint16_t eid : experts) {
        if (entries_.find(make_key(layer, eid)) == entries_.end()) {
            return false;
        }
    }
    return true;
}

void ExpertCache::register_location(uint16_t layer, uint16_t expert,
                                    int fd, uint64_t offset, size_t bytes,
                                    bool is_b2, uint64_t expected_hash) {
    std::lock_guard<std::mutex> lk(mu_);
    locations_[make_key(layer, expert)] = Location{fd, offset, bytes, is_b2, expected_hash};
}

void ExpertCache::maybe_decay_locked() {
    ++access_count_;
    if (access_count_ % decay_interval_ == 0) {
        for (auto& [k, entry] : entries_) {
            entry->dc32_score >>= 1;
        }
    }
}

void ExpertCache::evict_for_locked(size_t needed_bytes) {
    while (used_bytes_ + needed_bytes > capacity_bytes_ && !entries_.empty()) {
        uint32_t victim_key = 0;
        uint32_t min_score = std::numeric_limits<uint32_t>::max();
        bool found = false;

        for (const auto& [k, entry] : entries_) {
            if (entry->pin_count == 0) {
                if (!found || entry->dc32_score < min_score) {
                    min_score = entry->dc32_score;
                    victim_key = k;
                    found = true;
                }
            }
        }

        if (!found) {
            // All resident entries are currently pinned.
            break;
        }

        auto it = entries_.find(victim_key);
        if (it != entries_.end()) {
            const size_t ev_bytes = it->second->bytes;
            used_bytes_ -= ev_bytes;
            if (it->second->data != nullptr) {
                recycle_slot_locked(it->second->data, align_up_4k(ev_bytes));
            }
            entries_.erase(it);
            ++stats_.evictions;
        }
    }
}

ExpertEntry* ExpertCache::find_substitute_locked(uint16_t layer,
                                                 uint32_t exclude_key) const {
    ExpertEntry* best = nullptr;
    for (const auto& [k, entry] : entries_) {
        if (k == exclude_key) continue;
        if (key_layer(k) != layer) continue;
        if (best == nullptr || entry->dc32_score > best->dc32_score) {
            best = entry.get();
        }
    }
    return best;
}

bool ExpertCache::load_key_as_leader(uint32_t key, const Location& loc,
                                     uint32_t initial_pins, ExpertEntry*& out_entry) {
    auto inf = std::make_shared<Inflight>();
    inflight_[key] = inf;
    const size_t alloc_bytes = align_up_4k(loc.bytes);
    uint8_t* buf = alloc_slot_locked(alloc_bytes);

    mu_.unlock();

    bool ok = false;
    if (buf != nullptr && reader_ != nullptr) {
        ReadOp op{loc.fd, loc.offset, buf, loc.bytes, -1};
        ok = reader_->read_batch(std::span<const ReadOp>(&op, 1));
    }

    mu_.lock();

    if (ok) {
        stats_.io_reads += 1;
        stats_.bytes_read += loc.bytes;

        evict_for_locked(loc.bytes);

        auto entry = std::make_unique<ExpertEntry>();
        entry->key = key;
        entry->data = buf;
        entry->bytes = loc.bytes;
        entry->dc32_score = 1;
        entry->pin_count = initial_pins;
        entry->is_b2 = loc.is_b2;

        auto git = gpu_slots_.find(key);
        entry->gpu_slot = (git != gpu_slots_.end()) ? git->second : -1;

        used_bytes_ += loc.bytes;
        out_entry = entry.get();
        entries_[key] = std::move(entry);

        inf->ok = true;
        inf->done = true;
        inf->cv.notify_all();
        inflight_.erase(key);
        return true;
    }

    if (buf != nullptr) {
        recycle_slot_locked(buf, alloc_bytes);
    }
    inf->ok = false;
    inf->done = true;
    inf->cv.notify_all();
    inflight_.erase(key);
    out_entry = nullptr;
    return false;
}

AcquireResult ExpertCache::acquire(uint16_t layer, uint16_t expert,
                                   int rank_in_topk, bool allow_substitute) {
    const uint32_t key = make_key(layer, expert);
    std::unique_lock<std::mutex> lk(mu_);

    if (rank_in_topk == 0) {
        layer_sub_counts_[layer] = 0;
    }

    maybe_decay_locked();

    // 1. Cache hit?
    if (auto it = entries_.find(key); it != entries_.end()) {
        if (it->second->dc32_score < std::numeric_limits<uint32_t>::max()) {
            it->second->dc32_score += 1;
        }
        it->second->pin_count += 1;
        stats_.hits += 1;
        return {it->second.get(), true, false};
    }

    // 2. Keep-3 substitution for cold non-rank-0 experts when allowed.
    if (allow_substitute && rank_in_topk > 0) {
        uint32_t& sub_cnt = layer_sub_counts_[layer];
        if (sub_cnt < max_substitutes_) {
            if (ExpertEntry* sub = find_substitute_locked(layer, key)) {
                sub->pin_count += 1;
                if (sub->dc32_score < std::numeric_limits<uint32_t>::max()) {
                    sub->dc32_score += 1;
                }
                sub_cnt += 1;
                stats_.misses += 1;
                stats_.substitutions += 1;
                return {sub, false, true};
            }
        }
    }

    // 3. Single-flight coalescing if another thread is already loading this key.
    if (auto iit = inflight_.find(key); iit != inflight_.end()) {
        std::shared_ptr<Inflight> inf = iit->second;
        stats_.coalesced_waits += 1;
        stats_.misses += 1;
        inf->cv.wait(lk, [&] { return inf->done; });
        if (!inf->ok) {
            return {nullptr, false, false};
        }
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            return {nullptr, false, false};
        }
        it->second->pin_count += 1;
        if (it->second->dc32_score < std::numeric_limits<uint32_t>::max()) {
            it->second->dc32_score += 1;
        }
        return {it->second.get(), false, false};
    }

    // 4. Cold miss: we are the leader thread for this key.
    stats_.misses += 1;
    auto lit = locations_.find(key);
    if (lit == locations_.end()) {
        return {nullptr, false, false};
    }
    const Location loc = lit->second;

    ExpertEntry* loaded = nullptr;
    if (!load_key_as_leader(key, loc, /*initial_pins=*/1, loaded)) {
        return {nullptr, false, false};
    }
    return {loaded, false, false};
}

void ExpertCache::prefetch_batch(uint16_t layer, const std::vector<uint16_t>& experts) {
    if (experts.empty() || reader_ == nullptr) return;

    struct PendingLoad {
        uint32_t key;
        Location loc;
        uint8_t* buf;
        std::shared_ptr<Inflight> inf;
    };
    std::vector<PendingLoad> pending;
    pending.reserve(experts.size());

    {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint16_t eid : experts) {
            const uint32_t key = make_key(layer, eid);
            if (entries_.find(key) != entries_.end()) continue;
            if (inflight_.find(key) != inflight_.end()) continue;
            auto lit = locations_.find(key);
            if (lit == locations_.end()) continue;
            const size_t alloc_bytes = align_up_4k(lit->second.bytes);
            uint8_t* buf = alloc_slot_locked(alloc_bytes);
            if (!buf) continue;
            auto inf = std::make_shared<Inflight>();
            inflight_[key] = inf;
            pending.push_back(PendingLoad{key, lit->second, buf, std::move(inf)});
        }
    }

    if (pending.empty()) return;

    std::vector<ReadOp> ops;
    ops.reserve(pending.size());
    for (const auto& p : pending) {
        ops.push_back(ReadOp{p.loc.fd, p.loc.offset, p.buf, p.loc.bytes, -1});
    }
    const bool ok = reader_->read_batch(ops);

    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : pending) {
        if (ok) {
            stats_.io_reads += 1;
            stats_.bytes_read += p.loc.bytes;
            evict_for_locked(p.loc.bytes);

            auto entry = std::make_unique<ExpertEntry>();
            entry->key = p.key;
            entry->data = p.buf;
            entry->bytes = p.loc.bytes;
            entry->dc32_score = 1;
            entry->pin_count = 0;
            entry->is_b2 = p.loc.is_b2;

            auto git = gpu_slots_.find(p.key);
            entry->gpu_slot = (git != gpu_slots_.end()) ? git->second : -1;

            used_bytes_ += p.loc.bytes;
            entries_[p.key] = std::move(entry);
            p.inf->ok = true;
        } else {
            std::free(p.buf);
            p.inf->ok = false;
        }
        p.inf->done = true;
        p.inf->cv.notify_all();
        inflight_.erase(p.key);
    }
}

void ExpertCache::prefetch_async(uint16_t layer, std::vector<uint16_t> experts) {
    if (experts.empty() || all_resident(layer, experts)) {
        return;
    }
    {
        std::lock_guard<std::mutex> plk(prefetch_mu_);
        prefetch_layer_ = layer;
        prefetch_experts_ = std::move(experts);
        prefetch_pending_ = true;
        if (!prefetch_thread_.joinable()) {
            prefetch_thread_ = std::thread(&ExpertCache::prefetch_worker_loop, this);
        }
    }
    prefetch_cv_.notify_one();
}

void ExpertCache::prefetch_worker_loop() {
    for (;;) {
        uint16_t layer = 0;
        std::vector<uint16_t> experts;
        {
            std::unique_lock<std::mutex> plk(prefetch_mu_);
            prefetch_cv_.wait(plk, [this] {
                return prefetch_stop_ || prefetch_pending_;
            });
            if (prefetch_stop_) {
                return;
            }
            layer = prefetch_layer_;
            experts = std::move(prefetch_experts_);
            prefetch_experts_.clear();
            prefetch_pending_ = false;
        }
        prefetch_batch(layer, experts);
    }
}

void ExpertCache::release(const ExpertEntry* entry) {
    if (entry == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(entry->key);
    if (it != entries_.end() && it->second.get() == entry) {
        if (it->second->pin_count > 0) {
            it->second->pin_count -= 1;
        }
    }
}

void ExpertCache::set_gpu_slot(uint16_t layer, uint16_t expert, int32_t slot) {
    const uint32_t key = make_key(layer, expert);
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0) {
        gpu_slots_.erase(key);
    } else {
        gpu_slots_[key] = slot;
    }
    if (auto it = entries_.find(key); it != entries_.end()) {
        it->second->gpu_slot = slot;
    }
}

int32_t ExpertCache::get_gpu_slot(uint16_t layer, uint16_t expert) const {
    const uint32_t key = make_key(layer, expert);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = gpu_slots_.find(key);
    return (it != gpu_slots_.end()) ? it->second : -1;
}

void ExpertCache::warm_from_list(std::vector<uint32_t> keys) {
    warm_cancel();
    warm_cancel_flag_.store(false, std::memory_order_release);
    warm_thread_ = std::thread([this, keys = std::move(keys)]() {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (warm_cancel_flag_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mu_);
                stats_.preload_cancelled += (keys.size() - i);
                return;
            }
            const uint32_t key = keys[i];
            std::unique_lock<std::mutex> lk(mu_);
            if (entries_.find(key) != entries_.end() ||
                inflight_.find(key) != inflight_.end()) {
                continue;
            }
            auto lit = locations_.find(key);
            if (lit == locations_.end()) {
                continue;
            }
            const Location loc = lit->second;
            ExpertEntry* loaded = nullptr;
            if (load_key_as_leader(key, loc, /*initial_pins=*/0, loaded)) {
                stats_.preload_loaded += 1;
            }
        }
    });
}

void ExpertCache::warm_cancel() {
    warm_cancel_flag_.store(true, std::memory_order_release);
    if (warm_thread_.joinable()) {
        warm_thread_.join();
    }
}

CacheStats ExpertCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

size_t ExpertCache::resident_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

size_t ExpertCache::used_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return used_bytes_;
}

bool ExpertCache::is_resident(uint16_t layer, uint16_t expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.find(make_key(layer, expert)) != entries_.end();
}

}  // namespace promethevs::storage
