// gguf_reader.hpp -- zero-dependency POSIX mmap GGUF v3 reader.
//
// Namespace promethevs::fmt. Header-only, C++20, POSIX mmap (PROT_READ, MAP_PRIVATE).
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace promethevs::fmt {

enum class GGUFType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFValue {
    GGUFType type = GGUFType::UINT32;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b = false;
    std::string str;
    GGUFType array_type = GGUFType::UINT32;
    std::vector<GGUFValue> arr;

    uint64_t as_u64() const {
        switch (type) {
            case GGUFType::UINT8:
            case GGUFType::UINT16:
            case GGUFType::UINT32:
            case GGUFType::UINT64: return u64;
            case GGUFType::INT8:
            case GGUFType::INT16:
            case GGUFType::INT32:
            case GGUFType::INT64: return static_cast<uint64_t>(i64);
            case GGUFType::BOOL: return b ? 1ULL : 0ULL;
            default: return 0ULL;
        }
    }

    int64_t as_i64() const {
        switch (type) {
            case GGUFType::INT8:
            case GGUFType::INT16:
            case GGUFType::INT32:
            case GGUFType::INT64: return i64;
            case GGUFType::UINT8:
            case GGUFType::UINT16:
            case GGUFType::UINT32:
            case GGUFType::UINT64: return static_cast<int64_t>(u64);
            case GGUFType::BOOL: return b ? 1LL : 0LL;
            default: return 0LL;
        }
    }

    double as_f64() const {
        if (type == GGUFType::FLOAT32 || type == GGUFType::FLOAT64) return f64;
        return static_cast<double>(as_i64());
    }

    bool as_bool() const { return b; }
    const std::string& as_str() const { return str; }
};

struct GGUFTensor {
    std::string name;
    uint32_t ndim = 0;
    uint64_t dims[4] = {0, 0, 0, 0};
    uint32_t ggml_type = 0;
    uint64_t offset = 0;          // relative to data_offset
    const uint8_t* ptr = nullptr; // mapped_ + data_offset + offset
};

class GGUFReader {
public:
    GGUFReader() = default;
    ~GGUFReader() { close(); }

    GGUFReader(const GGUFReader&) = delete;
    GGUFReader& operator=(const GGUFReader&) = delete;

    GGUFReader(GGUFReader&& other) noexcept { move_from(std::move(other)); }
    GGUFReader& operator=(GGUFReader&& other) noexcept {
        if (this != &other) {
            close();
            move_from(std::move(other));
        }
        return *this;
    }

    bool open(const std::string& path, std::string* err = nullptr) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            if (err) *err = "Failed to open GGUF file: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            if (err) *err = "fstat failed: " + path;
            close();
            return false;
        }
        file_size_ = static_cast<size_t>(st.st_size);
        if (file_size_ < 24) {
            if (err) *err = "GGUF file too small: " + path;
            close();
            return false;
        }
        void* m = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (m == MAP_FAILED) {
            if (err) *err = "mmap failed: " + path;
            close();
            return false;
        }
        mapped_ = static_cast<const uint8_t*>(m);

        size_t pos = 0;
        if (std::memcmp(mapped_, "GGUF", 4) != 0) {
            if (err) *err = "Invalid GGUF magic in: " + path;
            close();
            return false;
        }
        pos += 4;

        uint32_t version = 0;
        if (!read_pod(pos, version) || version != 3) {
            if (err) *err = "Unsupported GGUF version (expected 3) in: " + path;
            close();
            return false;
        }

        uint64_t tensor_count = 0;
        uint64_t kv_count = 0;
        if (!read_pod(pos, tensor_count) || !read_pod(pos, kv_count)) {
            if (err) *err = "Failed to read GGUF counts in: " + path;
            close();
            return false;
        }

        for (uint64_t i = 0; i < kv_count; ++i) {
            std::string key;
            if (!read_string(pos, key)) {
                if (err) *err = "Failed to read GGUF KV key";
                close();
                return false;
            }
            uint32_t raw_type = 0;
            if (!read_pod(pos, raw_type)) {
                if (err) *err = "Failed to read GGUF KV type";
                close();
                return false;
            }
            GGUFValue val;
            if (!read_value(pos, static_cast<GGUFType>(raw_type), val, 0)) {
                if (err) *err = "Failed to read GGUF KV value for: " + key;
                close();
                return false;
            }
            kvs_.emplace(std::move(key), std::move(val));
        }

        alignment_ = 32;
        if (const GGUFValue* al = get_kv("general.alignment")) {
            uint64_t a = al->as_u64();
            if (a > 0 && (a & (a - 1)) == 0) {
                alignment_ = static_cast<size_t>(a);
            }
        }

        tensors_.reserve(static_cast<size_t>(tensor_count));
        for (uint64_t i = 0; i < tensor_count; ++i) {
            GGUFTensor t;
            if (!read_string(pos, t.name)) {
                if (err) *err = "Failed to read GGUF tensor name";
                close();
                return false;
            }
            if (!read_pod(pos, t.ndim) || t.ndim > 4) {
                if (err) *err = "Invalid GGUF tensor ndim for: " + t.name;
                close();
                return false;
            }
            for (uint32_t d = 0; d < t.ndim; ++d) {
                if (!read_pod(pos, t.dims[d])) {
                    if (err) *err = "Failed to read GGUF tensor dim";
                    close();
                    return false;
                }
            }
            if (!read_pod(pos, t.ggml_type) || !read_pod(pos, t.offset)) {
                if (err) *err = "Failed to read GGUF tensor type/offset";
                close();
                return false;
            }
            tensor_index_.emplace(t.name, tensors_.size());
            tensors_.push_back(std::move(t));
        }

        data_offset_ = (pos + alignment_ - 1) / alignment_ * alignment_;
        if (data_offset_ > file_size_) {
            if (err) *err = "GGUF data_offset exceeds file size";
            close();
            return false;
        }
        for (auto& t : tensors_) {
            if (data_offset_ + t.offset > file_size_) {
                if (err) *err = "GGUF tensor offset exceeds file size for: " + t.name;
                close();
                return false;
            }
            t.ptr = mapped_ + data_offset_ + t.offset;
        }

        path_ = path;
        return true;
    }

    void close() {
        if (mapped_ != nullptr) {
            ::munmap(const_cast<uint8_t*>(mapped_), file_size_);
            mapped_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        data_offset_ = 0;
        alignment_ = 32;
        path_.clear();
        kvs_.clear();
        tensors_.clear();
        tensor_index_.clear();
    }

    bool is_open() const { return mapped_ != nullptr; }
    size_t data_offset() const { return data_offset_; }
    size_t alignment() const { return alignment_; }
    size_t kv_count() const { return kvs_.size(); }
    size_t tensor_count() const { return tensors_.size(); }
    const std::vector<GGUFTensor>& tensors() const { return tensors_; }

    const GGUFValue* get_kv(std::string_view key) const {
        auto it = kvs_.find(std::string(key));
        return (it == kvs_.end()) ? nullptr : &it->second;
    }

    const GGUFTensor* find_tensor(std::string_view name) const {
        auto it = tensor_index_.find(std::string(name));
        return (it == tensor_index_.end()) ? nullptr : &tensors_[it->second];
    }

private:
    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    size_t alignment_ = 32;
    std::string path_;
    std::unordered_map<std::string, GGUFValue> kvs_;
    std::vector<GGUFTensor> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;

    void move_from(GGUFReader&& other) noexcept {
        fd_ = other.fd_;
        mapped_ = other.mapped_;
        file_size_ = other.file_size_;
        data_offset_ = other.data_offset_;
        alignment_ = other.alignment_;
        path_ = std::move(other.path_);
        kvs_ = std::move(other.kvs_);
        tensors_ = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
        other.fd_ = -1;
        other.mapped_ = nullptr;
        other.file_size_ = 0;
        other.data_offset_ = 0;
    }

    template <typename T>
    bool read_pod(size_t& pos, T& out) const {
        if (pos + sizeof(T) > file_size_) return false;
        std::memcpy(&out, mapped_ + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(size_t& pos, std::string& out) const {
        uint64_t len = 0;
        if (!read_pod(pos, len)) return false;
        if (pos + len > file_size_) return false;
        out.assign(reinterpret_cast<const char*>(mapped_ + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool read_value(size_t& pos, GGUFType t, GGUFValue& val, int depth) const {
        if (depth > 32) return false;
        val.type = t;
        switch (t) {
            case GGUFType::UINT8: {
                uint8_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.u64 = v;
                return true;
            }
            case GGUFType::INT8: {
                int8_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.i64 = v;
                return true;
            }
            case GGUFType::UINT16: {
                uint16_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.u64 = v;
                return true;
            }
            case GGUFType::INT16: {
                int16_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.i64 = v;
                return true;
            }
            case GGUFType::UINT32: {
                uint32_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.u64 = v;
                return true;
            }
            case GGUFType::INT32: {
                int32_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.i64 = v;
                return true;
            }
            case GGUFType::FLOAT32: {
                float v = 0.0f;
                if (!read_pod(pos, v)) return false;
                val.f64 = static_cast<double>(v);
                return true;
            }
            case GGUFType::BOOL: {
                uint8_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.b = (v != 0);
                return true;
            }
            case GGUFType::STRING: {
                return read_string(pos, val.str);
            }
            case GGUFType::ARRAY: {
                uint32_t elem_raw = 0;
                uint64_t count = 0;
                if (!read_pod(pos, elem_raw) || !read_pod(pos, count)) return false;
                val.array_type = static_cast<GGUFType>(elem_raw);
                if (count > file_size_) return false;
                val.arr.resize(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    if (!read_value(pos, val.array_type, val.arr[static_cast<size_t>(i)], depth + 1)) {
                        return false;
                    }
                }
                return true;
            }
            case GGUFType::UINT64: {
                uint64_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.u64 = v;
                return true;
            }
            case GGUFType::INT64: {
                int64_t v = 0;
                if (!read_pod(pos, v)) return false;
                val.i64 = v;
                return true;
            }
            case GGUFType::FLOAT64: {
                double v = 0.0;
                if (!read_pod(pos, v)) return false;
                val.f64 = v;
                return true;
            }
            default:
                return false;
        }
    }
};

}  // namespace promethevs::fmt
