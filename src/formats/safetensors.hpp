// safetensors.hpp -- zero-dependency POSIX mmap Safetensors shard & index reader.
//
// Namespace promethevs::fmt. Header-only, C++20, POSIX mmap (PROT_READ, MAP_PRIVATE).
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace promethevs::fmt {

enum class DType {
    Unknown = 0,
    F8_E4M3,
    F8_E8M0,
    BF16,
    F16,
    F32,
    F64,
    U8,
    I8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F4_E2M1,
    BOOL,
};

inline DType dtype_from_string(std::string_view s) {
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E8M0") return DType::F8_E8M0;
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "F64") return DType::F64;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    if (s == "I16") return DType::I16;
    if (s == "U16") return DType::U16;
    if (s == "I32") return DType::I32;
    if (s == "U32") return DType::U32;
    if (s == "I64") return DType::I64;
    if (s == "U64") return DType::U64;
    if (s == "F4_E2M1") return DType::F4_E2M1;
    if (s == "BOOL") return DType::BOOL;
    return DType::Unknown;
}

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E8M0: return "F8_E8M0";
        case DType::BF16: return "BF16";
        case DType::F16: return "F16";
        case DType::F32: return "F32";
        case DType::F64: return "F64";
        case DType::U8: return "U8";
        case DType::I8: return "I8";
        case DType::I16: return "I16";
        case DType::U16: return "U16";
        case DType::I32: return "I32";
        case DType::U32: return "U32";
        case DType::I64: return "I64";
        case DType::U64: return "U64";
        case DType::F4_E2M1: return "F4_E2M1";
        case DType::BOOL: return "BOOL";
        default: return "Unknown";
    }
}

struct TensorView {
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    const uint8_t* ptr = nullptr;
    size_t nbytes = 0;

    bool valid() const { return ptr != nullptr; }
};

struct TensorMeta {
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

namespace detail {

// Minimal self-contained JSON cursor for safetensors headers & index files.
struct JsonCursor {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
            ++p;
        }
    }

    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return (p < end) ? *p : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char esc = *p++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end - p < 4) return false;
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = p[i];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else return false;
                        }
                        p += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        if (p >= end) return false;
        bool neg = false;
        if (*p == '-') {
            neg = true;
            ++p;
        }
        if (p >= end || !std::isdigit(static_cast<unsigned char>(*p))) return false;
        uint64_t val = 0;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
            val = val * 10 + static_cast<uint64_t>(*p - '0');
            ++p;
        }
        out = neg ? -static_cast<int64_t>(val) : static_cast<int64_t>(val);
        return true;
    }

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (p >= end || !std::isdigit(static_cast<unsigned char>(*p))) return false;
        uint64_t val = 0;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
            val = val * 10 + static_cast<uint64_t>(*p - '0');
            ++p;
        }
        out = val;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p;
            if (consume('}')) return true;
            std::string k;
            while (true) {
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++p;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            return true;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            return true;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            return true;
        }
        // Number
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            if (*p == '-') ++p;
            if (p >= end || !std::isdigit(static_cast<unsigned char>(*p))) return false;
            while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
            if (p < end && *p == '.') {
                ++p;
                while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
            }
            return true;
        }
        return false;
    }
};

}  // namespace detail

class SafetensorsShard {
public:
    SafetensorsShard() = default;
    ~SafetensorsShard() { close(); }

    SafetensorsShard(const SafetensorsShard&) = delete;
    SafetensorsShard& operator=(const SafetensorsShard&) = delete;

    SafetensorsShard(SafetensorsShard&& other) noexcept { move_from(std::move(other)); }
    SafetensorsShard& operator=(SafetensorsShard&& other) noexcept {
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
            if (err) *err = "Failed to open safetensors file: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            if (err) *err = "fstat failed: " + path;
            close();
            return false;
        }
        file_size_ = static_cast<size_t>(st.st_size);
        if (file_size_ < 8) {
            if (err) *err = "Safetensors file too small: " + path;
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

        uint64_t header_len = 0;
        std::memcpy(&header_len, mapped_, 8);
        if (header_len > file_size_ - 8) {
            if (err) *err = "Invalid safetensors header length in: " + path;
            close();
            return false;
        }
        data_offset_ = 8 + static_cast<size_t>(header_len);
        const char* hdr_begin = reinterpret_cast<const char*>(mapped_ + 8);
        const char* hdr_end = hdr_begin + header_len;

        if (!parse_header(hdr_begin, hdr_end, err)) {
            close();
            return false;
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
        tensors_.clear();
        path_.clear();
    }

    bool is_open() const { return mapped_ != nullptr; }
    const std::string& path() const { return path_; }

    bool has_tensor(std::string_view name) const {
        return tensors_.find(std::string(name)) != tensors_.end();
    }

    TensorView get_tensor(std::string_view name) const {
        auto it = tensors_.find(std::string(name));
        if (it == tensors_.end() || mapped_ == nullptr) return {};
        const TensorMeta& m = it->second;
        TensorView v;
        v.dtype = m.dtype;
        v.shape = m.shape;
        v.ptr = mapped_ + data_offset_ + m.begin;
        v.nbytes = static_cast<size_t>(m.end - m.begin);
        return v;
    }

    std::vector<std::string> tensor_names() const {
        std::vector<std::string> names;
        names.reserve(tensors_.size());
        for (const auto& kv : tensors_) names.push_back(kv.first);
        return names;
    }

    size_t tensor_count() const { return tensors_.size(); }

    void advise_dontneed() {
        if (mapped_ != nullptr && file_size_ > 0) {
            ::madvise(const_cast<uint8_t*>(mapped_), file_size_, MADV_DONTNEED);
        }
    }

private:
    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::string path_;
    std::unordered_map<std::string, TensorMeta> tensors_;

    void move_from(SafetensorsShard&& other) noexcept {
        fd_ = other.fd_;
        mapped_ = other.mapped_;
        file_size_ = other.file_size_;
        data_offset_ = other.data_offset_;
        path_ = std::move(other.path_);
        tensors_ = std::move(other.tensors_);
        other.fd_ = -1;
        other.mapped_ = nullptr;
        other.file_size_ = 0;
        other.data_offset_ = 0;
    }

    bool parse_header(const char* begin, const char* end, std::string* err) {
        detail::JsonCursor cur{begin, end};
        if (!cur.consume('{')) {
            if (err) *err = "Safetensors header is not a JSON object";
            return false;
        }
        if (cur.consume('}')) return true;

        std::string key;
        while (true) {
            if (!cur.parse_string(key)) {
                if (err) *err = "Failed to parse tensor name in safetensors header";
                return false;
            }
            if (!cur.consume(':')) {
                if (err) *err = "Expected ':' in safetensors header";
                return false;
            }
            if (key == "__metadata__") {
                if (!cur.skip_value()) {
                    if (err) *err = "Failed to skip __metadata__";
                    return false;
                }
            } else {
                TensorMeta meta;
                if (!parse_tensor_meta(cur, meta, err)) return false;
                if (meta.end < meta.begin || data_offset_ + meta.end > file_size_) {
                    if (err) *err = "Tensor data_offsets out of bounds for: " + key;
                    return false;
                }
                tensors_.emplace(std::move(key), std::move(meta));
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                if (err) *err = "Expected ',' or '}' in safetensors header";
                return false;
            }
        }
        return true;
    }

    static bool parse_tensor_meta(detail::JsonCursor& cur, TensorMeta& meta, std::string* err) {
        if (!cur.consume('{')) {
            if (err) *err = "Expected '{' for tensor metadata";
            return false;
        }
        if (cur.consume('}')) return true;

        bool got_offsets = false;
        std::string field;
        while (true) {
            if (!cur.parse_string(field)) {
                if (err) *err = "Expected field name in tensor metadata";
                return false;
            }
            if (!cur.consume(':')) return false;
            if (field == "dtype") {
                std::string dt_str;
                if (!cur.parse_string(dt_str)) return false;
                meta.dtype = dtype_from_string(dt_str);
            } else if (field == "shape") {
                if (!cur.consume('[')) return false;
                if (!cur.consume(']')) {
                    while (true) {
                        int64_t d = 0;
                        if (!cur.parse_int64(d)) return false;
                        meta.shape.push_back(d);
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else if (field == "data_offsets") {
                if (!cur.consume('[')) return false;
                if (!cur.parse_uint64(meta.begin)) return false;
                if (!cur.consume(',')) return false;
                if (!cur.parse_uint64(meta.end)) return false;
                if (!cur.consume(']')) return false;
                got_offsets = true;
            } else {
                if (!cur.skip_value()) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) return false;
        }
        if (!got_offsets) {
            if (err) *err = "Missing data_offsets in tensor metadata";
            return false;
        }
        return true;
    }
};

class SafetensorsIndex {
public:
    SafetensorsIndex() = default;

    // Open from one or more ';'-separated directories containing
    // model.safetensors.index.json (or a single model.safetensors fallback).
    bool open(const std::string& dirs_semicolon,
              const std::string& index_filename = "model.safetensors.index.json",
              std::string* err = nullptr) {
        dirs_.clear();
        weight_map_.clear();
        shards_.clear();
        single_shard_.reset();

        std::stringstream ss(dirs_semicolon);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) {
                while (item.size() > 1 && item.back() == '/') item.pop_back();
                dirs_.push_back(item);
            }
        }
        if (dirs_.empty()) {
            if (err) *err = "No directories provided to SafetensorsIndex::open";
            return false;
        }

        std::string index_path;
        for (const auto& d : dirs_) {
            std::string cand = d + "/" + index_filename;
            if (::access(cand.c_str(), R_OK) == 0) {
                index_path = cand;
                break;
            }
        }

        if (index_path.empty()) {
            // Fallback: check if model.safetensors exists directly in any dir.
            for (const auto& d : dirs_) {
                std::string cand = d + "/model.safetensors";
                if (::access(cand.c_str(), R_OK) == 0) {
                    auto sh = std::make_unique<SafetensorsShard>();
                    if (!sh->open(cand, err)) return false;
                    for (const auto& name : sh->tensor_names()) {
                        weight_map_[name] = "model.safetensors";
                    }
                    shards_["model.safetensors"] = std::move(sh);
                    return true;
                }
            }
            if (err) *err = "Could not find " + index_filename + " in provided directories";
            return false;
        }

        int fd = ::open(index_path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "Failed to open index file: " + index_path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            if (err) *err = "Failed to stat index file: " + index_path;
            return false;
        }
        std::string buf(static_cast<size_t>(st.st_size), '\0');
        size_t total = 0;
        while (total < buf.size()) {
            ssize_t r = ::read(fd, buf.data() + total, buf.size() - total);
            if (r <= 0) break;
            total += static_cast<size_t>(r);
        }
        ::close(fd);
        buf.resize(total);

        return parse_index_json(buf, err);
    }

    bool has_tensor(std::string_view name) const {
        return weight_map_.find(std::string(name)) != weight_map_.end();
    }

    TensorView get_tensor(std::string_view name) const {
        auto it = weight_map_.find(std::string(name));
        if (it == weight_map_.end()) return {};
        const std::string& shard_file = it->second;

        std::lock_guard<std::mutex> lock(mu_);
        auto sit = shards_.find(shard_file);
        if (sit == shards_.end()) {
            std::string found_path;
            for (const auto& d : dirs_) {
                std::string cand = d + "/" + shard_file;
                if (::access(cand.c_str(), R_OK) == 0) {
                    found_path = cand;
                    break;
                }
            }
            if (found_path.empty()) return {};
            auto sh = std::make_unique<SafetensorsShard>();
            if (!sh->open(found_path)) return {};
            sit = shards_.emplace(shard_file, std::move(sh)).first;
        }
        return sit->second->get_tensor(name);
    }

    std::vector<std::string> tensor_names() const {
        std::vector<std::string> out;
        out.reserve(weight_map_.size());
        for (const auto& kv : weight_map_) out.push_back(kv.first);
        return out;
    }

    size_t tensor_count() const { return weight_map_.size(); }

    void release_shards() {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& kv : shards_) {
            if (kv.second) kv.second->advise_dontneed();
        }
        shards_.clear();
    }

private:
    std::vector<std::string> dirs_;
    std::unordered_map<std::string, std::string> weight_map_;
    mutable std::mutex mu_;
    mutable std::unordered_map<std::string, std::unique_ptr<SafetensorsShard>> shards_;
    std::unique_ptr<SafetensorsShard> single_shard_;

    bool parse_index_json(const std::string& json, std::string* err) {
        detail::JsonCursor cur{json.data(), json.data() + json.size()};
        if (!cur.consume('{')) {
            if (err) *err = "Index JSON is not an object";
            return false;
        }
        if (cur.consume('}')) return true;

        std::string key;
        bool found_wm = false;
        while (true) {
            if (!cur.parse_string(key)) {
                if (err) *err = "Failed to parse key in index JSON";
                return false;
            }
            if (!cur.consume(':')) return false;
            if (key == "weight_map") {
                if (!cur.consume('{')) {
                    if (err) *err = "weight_map is not a JSON object";
                    return false;
                }
                if (!cur.consume('}')) {
                    std::string tname, sfile;
                    while (true) {
                        if (!cur.parse_string(tname)) return false;
                        if (!cur.consume(':')) return false;
                        if (!cur.parse_string(sfile)) return false;
                        weight_map_.emplace(std::move(tname), std::move(sfile));
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
                found_wm = true;
            } else {
                if (!cur.skip_value()) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) return false;
        }
        if (!found_wm) {
            if (err) *err = "Missing weight_map in index JSON";
            return false;
        }
        return true;
    }
};

}  // namespace promethevs::fmt
