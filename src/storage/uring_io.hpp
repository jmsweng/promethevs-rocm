#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace promethevs::storage {

struct ReadOp {
    int fd = -1;
    uint64_t offset = 0;
    void* dst = nullptr;
    size_t bytes = 0;
    int buf_idx = -1;
};

class UringReader {
public:
    static constexpr size_t kAlign = 4096;

    explicit UringReader(size_t queue_depth = 256,
                         size_t slab_bytes = 4 * 1024 * 1024,
                         size_t num_fixed_bufs = 64);
    ~UringReader();

    UringReader(const UringReader&) = delete;
    UringReader& operator=(const UringReader&) = delete;

    // Opens a pack file with O_RDONLY | O_DIRECT | O_CLOEXEC, falling back
    // to O_RDONLY | O_CLOEXEC if O_DIRECT is unsupported (e.g. tmpfs).
    int open_file(const std::string& path);
    void close_file(int fd);

    // Submits all ops in a single io_uring_enter batch (or pread fallback)
    // and waits for all completions. Handles O_DIRECT alignment automatically.
    bool read_batch(std::span<const ReadOp> ops);

    // Balances dual-drive mirror reads by picking the fd with fewer in-flight SQEs.
    int pick_mirror(int fd_a, int fd_b) const;

    bool is_mlocked() const { return mlocked_; }
    bool has_registered_buffers() const { return buffers_registered_; }
    bool is_using_uring() const { return uring_available_; }
    bool is_fd_direct(int fd) const;

    uint8_t* slab_base() const { return slab_base_; }
    size_t slab_bytes() const { return slab_bytes_; }
    size_t num_fixed_buffers() const { return fixed_buf_count_; }
    size_t fixed_buffer_size() const { return fixed_buf_size_; }
    uint8_t* fixed_buffer(size_t idx) const;

private:
    struct Ring;

    Ring* acquire_ring();
    void release_ring(Ring* r);
    void init_slab(size_t slab_bytes, size_t num_fixed_bufs);
    void destroy_slab();

    void add_inflight(int fd, uint64_t delta);
    uint64_t get_inflight(int fd) const;

    bool read_batch_ring(Ring* r, std::span<const ReadOp> ops);
    bool read_batch_pread(std::span<const ReadOp> ops);

    size_t queue_depth_ = 256;
    bool uring_available_ = false;
    bool mlocked_ = false;
    bool buffers_registered_ = false;

    uint8_t* slab_base_ = nullptr;
    size_t slab_bytes_ = 0;
    size_t fixed_buf_count_ = 0;
    size_t fixed_buf_size_ = 0;

    mutable std::mutex fd_mu_;
    std::unordered_map<int, bool> direct_fds_;
    std::unordered_map<int, uint64_t> inflight_per_fd_;

    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::vector<std::unique_ptr<Ring>> all_rings_;
    std::vector<Ring*> free_rings_;
};

}  // namespace promethevs::storage
