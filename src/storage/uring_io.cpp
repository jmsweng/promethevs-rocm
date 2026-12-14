#include "storage/uring_io.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#ifdef __linux__
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace promethevs::storage {

namespace {

inline size_t align_up(size_t val, size_t align) {
    return (val + align - 1) & ~(align - 1);
}

inline uint64_t align_down_u64(uint64_t val, uint64_t align) {
    return val & ~(align - 1);
}

#ifdef __linux__
int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return static_cast<int>(syscall(__NR_io_uring_setup, entries, p));
}

int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete,
                       unsigned flags, const sigset_t* sig, size_t sz) {
    return static_cast<int>(
        syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, sig, sz));
}

int sys_io_uring_register(int fd, unsigned opcode, const void* arg, unsigned nr_args) {
    return static_cast<int>(syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}
#endif

bool pread_all(int fd, void* dst, size_t bytes, uint64_t offset) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = ::pread(fd, out + done, bytes - done,
                            static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) {
            return false;  // Unexpected EOF
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

}  // namespace

struct UringReader::Ring {
    int ring_fd = -1;
    void* sq_ptr = MAP_FAILED;
    size_t sq_ring_sz = 0;
    void* cq_ptr = MAP_FAILED;
    size_t cq_ring_sz = 0;
    bool single_mmap = false;

#ifdef __linux__
    struct io_uring_sqe* sqes = nullptr;
#else
    void* sqes = nullptr;
#endif
    size_t sqes_sz = 0;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
#ifdef __linux__
    struct io_uring_cqe* cqes = nullptr;
#else
    void* cqes = nullptr;
#endif

    uint32_t sq_entries = 0;
    bool has_registered_bufs = false;

    ~Ring() {
#ifdef __linux__
        if (sqes != nullptr && sqes != MAP_FAILED) {
            ::munmap(sqes, sqes_sz);
        }
        if (!single_mmap && cq_ptr != MAP_FAILED && cq_ptr != nullptr) {
            ::munmap(cq_ptr, cq_ring_sz);
        }
        if (sq_ptr != MAP_FAILED && sq_ptr != nullptr) {
            ::munmap(sq_ptr, sq_ring_sz);
        }
        if (ring_fd >= 0) {
            ::close(ring_fd);
        }
#endif
    }
};

UringReader::UringReader(size_t queue_depth, size_t slab_bytes, size_t num_fixed_bufs)
    : queue_depth_(std::max<size_t>(16, queue_depth)) {
    init_slab(slab_bytes, num_fixed_bufs);

    // Probe io_uring availability by creating an initial ring.
    Ring* initial = acquire_ring();
    if (initial != nullptr) {
        uring_available_ = true;
        buffers_registered_ = initial->has_registered_bufs;
        release_ring(initial);
    } else {
        uring_available_ = false;
    }
}

UringReader::~UringReader() {
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        all_rings_.clear();
        free_rings_.clear();
    }
    destroy_slab();
}

void UringReader::init_slab(size_t slab_bytes, size_t num_fixed_bufs) {
#ifdef __linux__
    if (slab_bytes == 0) return;
    slab_bytes_ = align_up(slab_bytes, kAlign);
    void* mem = ::mmap(nullptr, slab_bytes_, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        slab_bytes_ = 0;
        return;
    }
    slab_base_ = static_cast<uint8_t*>(mem);
    ::madvise(slab_base_, slab_bytes_, MADV_HUGEPAGE);

    if (::mlock(slab_base_, slab_bytes_) == 0) {
        mlocked_ = true;
    } else {
        mlocked_ = false;
    }

    if (num_fixed_bufs > 0 && slab_bytes_ >= num_fixed_bufs * kAlign) {
        fixed_buf_size_ = (slab_bytes_ / num_fixed_bufs) & ~(kAlign - 1);
        fixed_buf_count_ = num_fixed_bufs;
    }
#else
    (void)slab_bytes;
    (void)num_fixed_bufs;
#endif
}

void UringReader::destroy_slab() {
#ifdef __linux__
    if (slab_base_ != nullptr) {
        if (mlocked_) {
            ::munlock(slab_base_, slab_bytes_);
            mlocked_ = false;
        }
        ::munmap(slab_base_, slab_bytes_);
        slab_base_ = nullptr;
        slab_bytes_ = 0;
    }
#endif
}

uint8_t* UringReader::fixed_buffer(size_t idx) const {
    if (slab_base_ == nullptr || idx >= fixed_buf_count_) return nullptr;
    return slab_base_ + idx * fixed_buf_size_;
}

int UringReader::open_file(const std::string& path) {
#ifdef __linux__
    int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    bool is_direct = true;
    if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOTTY)) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        is_direct = false;
    }
    if (fd >= 0) {
        std::lock_guard<std::mutex> lk(fd_mu_);
        direct_fds_[fd] = is_direct;
        inflight_per_fd_[fd] = 0;
    }
    return fd;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        std::lock_guard<std::mutex> lk(fd_mu_);
        direct_fds_[fd] = false;
        inflight_per_fd_[fd] = 0;
    }
    return fd;
#endif
}

void UringReader::close_file(int fd) {
    if (fd < 0) return;
    {
        std::lock_guard<std::mutex> lk(fd_mu_);
        direct_fds_.erase(fd);
        inflight_per_fd_.erase(fd);
    }
    ::close(fd);
}

bool UringReader::is_fd_direct(int fd) const {
    {
        std::lock_guard<std::mutex> lk(fd_mu_);
        auto it = direct_fds_.find(fd);
        if (it != direct_fds_.end()) return it->second;
    }
#ifdef __linux__
    int flags = ::fcntl(fd, F_GETFL);
    if (flags >= 0 && (flags & O_DIRECT)) return true;
#endif
    return false;
}

void UringReader::add_inflight(int fd, uint64_t delta) {
    std::lock_guard<std::mutex> lk(fd_mu_);
    inflight_per_fd_[fd] += delta;
}

uint64_t UringReader::get_inflight(int fd) const {
    std::lock_guard<std::mutex> lk(fd_mu_);
    auto it = inflight_per_fd_.find(fd);
    return (it != inflight_per_fd_.end()) ? it->second : 0;
}

int UringReader::pick_mirror(int fd_a, int fd_b) const {
    if (fd_b < 0) return fd_a;
    if (fd_a < 0) return fd_b;
    std::lock_guard<std::mutex> lk(fd_mu_);
    auto it_a = inflight_per_fd_.find(fd_a);
    auto it_b = inflight_per_fd_.find(fd_b);
    uint64_t count_a = (it_a != inflight_per_fd_.end()) ? it_a->second : 0;
    uint64_t count_b = (it_b != inflight_per_fd_.end()) ? it_b->second : 0;
    return (count_a <= count_b) ? fd_a : fd_b;
}

UringReader::Ring* UringReader::acquire_ring() {
#ifdef __linux__
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (!free_rings_.empty()) {
            Ring* r = free_rings_.back();
            free_rings_.pop_back();
            return r;
        }
    }

    // Create a new io_uring instance outside lock.
    auto r = std::make_unique<Ring>();
    struct io_uring_params params {};
    int ring_fd = sys_io_uring_setup(static_cast<unsigned>(queue_depth_), &params);
    if (ring_fd < 0) {
        return nullptr;
    }
    r->ring_fd = ring_fd;
    r->sq_entries = params.sq_entries;
    r->single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;

    r->sq_ring_sz = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    r->cq_ring_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    if (r->single_mmap) {
        r->sq_ring_sz = std::max(r->sq_ring_sz, r->cq_ring_sz);
        r->cq_ring_sz = r->sq_ring_sz;
    }

    r->sq_ptr = ::mmap(nullptr, r->sq_ring_sz, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
    if (r->sq_ptr == MAP_FAILED) {
        return nullptr;
    }

    if (r->single_mmap) {
        r->cq_ptr = r->sq_ptr;
    } else {
        r->cq_ptr = ::mmap(nullptr, r->cq_ring_sz, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
        if (r->cq_ptr == MAP_FAILED) {
            return nullptr;
        }
    }

    r->sqes_sz = params.sq_entries * sizeof(struct io_uring_sqe);
    void* sqes_mem = ::mmap(nullptr, r->sqes_sz, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
    if (sqes_mem == MAP_FAILED) {
        return nullptr;
    }
    r->sqes = static_cast<struct io_uring_sqe*>(sqes_mem);

    auto* sq_base = static_cast<uint8_t*>(r->sq_ptr);
    auto* cq_base = static_cast<uint8_t*>(r->cq_ptr);
    r->sq_head = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
    r->sq_tail = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
    r->sq_mask = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
    r->sq_array = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);

    r->cq_head = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
    r->cq_tail = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
    r->cq_mask = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
    r->cqes = reinterpret_cast<struct io_uring_cqe*>(cq_base + params.cq_off.cqes);

    // Best-effort fixed buffer registration.
    if (slab_base_ != nullptr && fixed_buf_count_ > 0) {
        std::vector<struct iovec> iovs(fixed_buf_count_);
        for (size_t i = 0; i < fixed_buf_count_; ++i) {
            iovs[i].iov_base = slab_base_ + i * fixed_buf_size_;
            iovs[i].iov_len = fixed_buf_size_;
        }
        if (sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS, iovs.data(),
                                  static_cast<unsigned>(iovs.size())) == 0) {
            r->has_registered_bufs = true;
        }
    }

    Ring* raw = r.get();
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        all_rings_.push_back(std::move(r));
    }
    return raw;
#else
    return nullptr;
#endif
}

void UringReader::release_ring(Ring* r) {
    if (r == nullptr) return;
    std::lock_guard<std::mutex> lk(pool_mu_);
    free_rings_.push_back(r);
    pool_cv_.notify_one();
}

bool UringReader::read_batch(std::span<const ReadOp> ops) {
    if (ops.empty()) return true;

    if (!uring_available_) {
        return read_batch_pread(ops);
    }

    Ring* r = acquire_ring();
    if (r == nullptr) {
        return read_batch_pread(ops);
    }
    bool ok = read_batch_ring(r, ops);
    release_ring(r);
    return ok;
}

bool UringReader::read_batch_ring(Ring* r, std::span<const ReadOp> ops) {
#ifdef __linux__
    struct Bounce {
        uint8_t* buf = nullptr;
        void* user_dst = nullptr;
        size_t copy_offset = 0;
        size_t copy_bytes = 0;
        size_t req_bytes = 0;
        int fd = -1;
        uint64_t user_offset = 0;
    };

    const size_t max_batch = r->sq_entries;
    size_t pos = 0;

    while (pos < ops.size()) {
        const size_t count = std::min(max_batch, ops.size() - pos);
        std::vector<Bounce> bounces(count);

        auto cleanup_bounces = [&]() {
            for (auto& b : bounces) {
                if (b.buf != nullptr) {
                    std::free(b.buf);
                    b.buf = nullptr;
                }
            }
        };

        // Track in-flight SQEs per fd for pick_mirror().
        for (size_t i = 0; i < count; ++i) {
            add_inflight(ops[pos + i].fd, 1);
        }
        auto release_inflight = [&]() {
            for (size_t i = 0; i < count; ++i) {
                std::lock_guard<std::mutex> lk(fd_mu_);
                auto it = inflight_per_fd_.find(ops[pos + i].fd);
                if (it != inflight_per_fd_.end() && it->second > 0) {
                    it->second -= 1;
                }
            }
        };

        uint32_t tail = __atomic_load_n(r->sq_tail, __ATOMIC_RELAXED);
        const uint32_t sq_mask = *r->sq_mask;
        uint32_t submitted_ops = 0;

        for (size_t i = 0; i < count; ++i) {
            const ReadOp& op = ops[pos + i];
            bounces[i].user_dst = op.dst;
            bounces[i].req_bytes = op.bytes;
            bounces[i].fd = op.fd;
            bounces[i].user_offset = op.offset;

            if (op.bytes == 0) {
                continue;
            }

            const bool direct = is_fd_direct(op.fd);
            const bool ptr_aligned = (reinterpret_cast<uintptr_t>(op.dst) % kAlign) == 0;
            const bool off_aligned = (op.offset % kAlign) == 0;
            const bool len_aligned = (op.bytes % kAlign) == 0;

            void* read_dst = op.dst;
            uint64_t read_off = op.offset;
            size_t read_len = op.bytes;
            bool use_fixed = false;

            if (direct && !(ptr_aligned && off_aligned && len_aligned)) {
                read_off = align_down_u64(op.offset, kAlign);
                const size_t head_pad = static_cast<size_t>(op.offset - read_off);
                read_len = align_up(head_pad + op.bytes, kAlign);
                auto* bbuf = static_cast<uint8_t*>(std::aligned_alloc(kAlign, read_len));
                if (bbuf == nullptr) {
                    release_inflight();
                    cleanup_bounces();
                    return false;
                }
                bounces[i].buf = bbuf;
                bounces[i].copy_offset = head_pad;
                bounces[i].copy_bytes = op.bytes;
                read_dst = bbuf;
            } else if (r->has_registered_bufs && op.buf_idx >= 0 &&
                       static_cast<size_t>(op.buf_idx) < fixed_buf_count_) {
                uint8_t* reg_base = fixed_buffer(static_cast<size_t>(op.buf_idx));
                auto* dst_u8 = static_cast<uint8_t*>(op.dst);
                if (dst_u8 >= reg_base &&
                    dst_u8 + op.bytes <= reg_base + fixed_buf_size_) {
                    use_fixed = true;
                }
            }

            const uint32_t sq_idx = (tail + submitted_ops) & sq_mask;
            struct io_uring_sqe& sqe = r->sqes[sq_idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = use_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe.fd = op.fd;
            sqe.off = read_off;
            sqe.addr = reinterpret_cast<uint64_t>(read_dst);
            sqe.len = static_cast<uint32_t>(read_len);
            sqe.user_data = static_cast<uint64_t>(i);
            if (use_fixed) {
                sqe.buf_index = static_cast<uint16_t>(op.buf_idx);
            }
            r->sq_array[sq_idx] = sq_idx;
            ++submitted_ops;
        }

        if (submitted_ops == 0) {
            release_inflight();
            cleanup_bounces();
            pos += count;
            continue;
        }

        __atomic_store_n(r->sq_tail, tail + submitted_ops, __ATOMIC_RELEASE);

        uint32_t to_submit = submitted_ops;
        uint32_t completed = 0;
        bool batch_ok = true;

        while (completed < submitted_ops) {
            uint32_t min_comp = submitted_ops - completed;
            int ret = sys_io_uring_enter(r->ring_fd, to_submit, min_comp,
                                           IORING_ENTER_GETEVENTS, nullptr, 0);
            if (ret < 0) {
                if (errno == EINTR || errno == EAGAIN) {
                    to_submit = 0;
                    continue;
                }
                release_inflight();
                cleanup_bounces();
                return false;
            }
            to_submit = 0;

            uint32_t cq_head = __atomic_load_n(r->cq_head, __ATOMIC_RELAXED);
            const uint32_t cq_tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
            const uint32_t cq_mask = *r->cq_mask;

            while (cq_head != cq_tail) {
                const struct io_uring_cqe& cqe = r->cqes[cq_head & cq_mask];
                const size_t idx = static_cast<size_t>(cqe.user_data);
                if (cqe.res < 0) {
                    batch_ok = false;
                } else if (idx < count) {
                    const Bounce& b = bounces[idx];
                    if (b.buf != nullptr) {
                        if (static_cast<size_t>(cqe.res) < b.copy_offset + b.copy_bytes) {
                            batch_ok = false;
                        } else {
                            std::memcpy(b.user_dst, b.buf + b.copy_offset, b.copy_bytes);
                        }
                    } else if (static_cast<size_t>(cqe.res) < b.req_bytes) {
                        // Partial read: finish remainder synchronously via pread.
                        const size_t got = static_cast<size_t>(cqe.res);
                        if (!pread_all(b.fd,
                                       static_cast<uint8_t*>(b.user_dst) + got,
                                       b.req_bytes - got,
                                       b.user_offset + got)) {
                            batch_ok = false;
                        }
                    }
                }
                ++cq_head;
                ++completed;
            }
            __atomic_store_n(r->cq_head, cq_head, __ATOMIC_RELEASE);
        }

        release_inflight();
        cleanup_bounces();
        if (!batch_ok) return false;
        pos += count;
    }
    return true;
#else
    (void)r;
    return read_batch_pread(ops);
#endif
}

bool UringReader::read_batch_pread(std::span<const ReadOp> ops) {
    for (const auto& op : ops) {
        if (op.bytes == 0) continue;
        add_inflight(op.fd, 1);
        bool ok = false;
        const bool direct = is_fd_direct(op.fd);
        const bool ptr_aligned = (reinterpret_cast<uintptr_t>(op.dst) % kAlign) == 0;
        const bool off_aligned = (op.offset % kAlign) == 0;
        const bool len_aligned = (op.bytes % kAlign) == 0;

        if (direct && !(ptr_aligned && off_aligned && len_aligned)) {
            const uint64_t aligned_off = align_down_u64(op.offset, kAlign);
            const size_t head_pad = static_cast<size_t>(op.offset - aligned_off);
            const size_t aligned_len = align_up(head_pad + op.bytes, kAlign);
            auto* bbuf = static_cast<uint8_t*>(std::aligned_alloc(kAlign, aligned_len));
            if (bbuf != nullptr) {
                ok = pread_all(op.fd, bbuf, aligned_len, aligned_off);
                if (ok) {
                    std::memcpy(op.dst, bbuf + head_pad, op.bytes);
                }
                std::free(bbuf);
            }
        } else {
            ok = pread_all(op.fd, op.dst, op.bytes, op.offset);
        }

        {
            std::lock_guard<std::mutex> lk(fd_mu_);
            auto it = inflight_per_fd_.find(op.fd);
            if (it != inflight_per_fd_.end() && it->second > 0) {
                it->second -= 1;
            }
        }
        if (!ok) return false;
    }
    return true;
}

}  // namespace promethevs::storage
