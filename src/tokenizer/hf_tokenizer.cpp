#include "tokenizer/hf_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>

#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
#include <tokenizers_cpp.h>
#endif

namespace promethevs::tokenizer {

namespace {

bool read_file_bytes(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const auto sz = ifs.tellg();
    if (sz < 0) {
        return false;
    }
    out.resize(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(out.data(), sz)) {
        return false;
    }
    return true;
}

void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

uint32_t decode_utf8_at(std::string_view s, std::size_t pos, std::size_t& next_pos) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        next_pos = pos + 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            next_pos = pos + 2;
            return ((uint32_t(b0 & 0x1Fu)) << 6) | uint32_t(b1 & 0x3Fu);
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            next_pos = pos + 3;
            return ((uint32_t(b0 & 0x0Fu)) << 12) | ((uint32_t(b1 & 0x3Fu)) << 6) |
                   uint32_t(b2 & 0x3Fu);
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            next_pos = pos + 4;
            return ((uint32_t(b0 & 0x07u)) << 18) | ((uint32_t(b1 & 0x3Fu)) << 12) |
                   ((uint32_t(b2 & 0x3Fu)) << 6) | uint32_t(b3 & 0x3Fu);
        }
    }
    next_pos = pos + 1;
    return b0;
}

#ifndef PROMETHEVS_HAS_TOKENIZERS_CPP

// Minimal, strict, self-contained JSON parser for HuggingFace tokenizer.json.
struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::unordered_map<std::string, JsonValue>;
    using ArrayPtr = std::unique_ptr<Array>;
    using ObjectPtr = std::unique_ptr<Object>;
    using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, ArrayPtr, ObjectPtr>;

    Variant data;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_int() const { return std::holds_alternative<int64_t>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<ArrayPtr>(data); }
    bool is_object() const { return std::holds_alternative<ObjectPtr>(data); }

    const std::string* as_string() const { return std::get_if<std::string>(&data); }
    const Array* as_array() const {
        const auto* p = std::get_if<ArrayPtr>(&data);
        return p ? p->get() : nullptr;
    }
    const Object* as_object() const {
        const auto* p = std::get_if<ObjectPtr>(&data);
        return p ? p->get() : nullptr;
    }

    bool as_bool(bool def = false) const {
        if (const auto* p = std::get_if<bool>(&data)) {
            return *p;
        }
        return def;
    }

    int64_t as_int(int64_t def = 0) const {
        if (const auto* p = std::get_if<int64_t>(&data)) {
            return *p;
        }
        if (const auto* p = std::get_if<double>(&data)) {
            return static_cast<int64_t>(*p);
        }
        return def;
    }

    const JsonValue* get(std::string_view key) const {
        const auto* obj = as_object();
        if (!obj) {
            return nullptr;
        }
        auto it = obj->find(std::string(key));
        return it == obj->end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : src_(src), pos_(0) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out)) {
            return false;
        }
        skip_ws();
        return pos_ == src_.size();
    }

private:
    std::string_view src_;
    std::size_t pos_;

    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool consume(char expected) {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > src_.size()) {
            return false;
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return false;
            }
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return false;
                }
                const char esc = src_[pos_++];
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
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) {
                            return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low)) {
                                    return false;
                                }
                                if (low >= 0xDC00u && low <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                                }
                            }
                        }
                        append_utf8(cp, out);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(JsonValue& out) {
        const std::size_t start = pos_;
        if (src_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            return false;
        }
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return false;
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return false;
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        std::string tmp(src_.substr(start, pos_ - start));
        if (is_float) {
            char* endp = nullptr;
            double v = std::strtod(tmp.c_str(), &endp);
            if (endp != tmp.c_str() + tmp.size()) {
                return false;
            }
            out.data = v;
        } else {
            char* endp = nullptr;
            long long v = std::strtoll(tmp.c_str(), &endp, 10);
            if (endp != tmp.c_str() + tmp.size()) {
                return false;
            }
            out.data = static_cast<int64_t>(v);
        }
        return true;
    }

    bool parse_value(JsonValue& out) {
        skip_ws();
        if (pos_ >= src_.size()) {
            return false;
        }
        const char c = src_[pos_];
        if (c == '"') {
            std::string s;
            if (!parse_string(s)) {
                return false;
            }
            out.data = std::move(s);
            return true;
        }
        if (c == '{') {
            ++pos_;
            auto obj = std::make_unique<JsonValue::Object>();
            if (consume('}')) {
                out.data = std::move(obj);
                return true;
            }
            while (true) {
                std::string key;
                if (!parse_string(key) || !consume(':')) {
                    return false;
                }
                JsonValue val;
                if (!parse_value(val)) {
                    return false;
                }
                obj->emplace(std::move(key), std::move(val));
                if (consume('}')) {
                    out.data = std::move(obj);
                    return true;
                }
                if (!consume(',')) {
                    return false;
                }
            }
        }
        if (c == '[') {
            ++pos_;
            auto arr = std::make_unique<JsonValue::Array>();
            if (consume(']')) {
                out.data = std::move(arr);
                return true;
            }
            while (true) {
                JsonValue val;
                if (!parse_value(val)) {
                    return false;
                }
                arr->push_back(std::move(val));
                if (consume(']')) {
                    out.data = std::move(arr);
                    return true;
                }
                if (!consume(',')) {
                    return false;
                }
            }
        }
        if (c == 't' && src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.data = true;
            return true;
        }
        if (c == 'f' && src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.data = false;
            return true;
        }
        if (c == 'n' && src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.data = nullptr;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out);
        }
        return false;
    }
};

// Unicode character class helpers matching GPT-2 / HF ByteLevel regex:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
bool is_unicode_ws(uint32_t cp) {
    if (cp <= 0x20u) {
        return cp == ' ' || (cp >= 0x09u && cp <= 0x0Du);
    }
    return cp == 0x85u || cp == 0xA0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
           cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') {
        return true;
    }
    return cp == 0xB2u || cp == 0xB3u || cp == 0xB9u ||
           (cp >= 0xBCu && cp <= 0xBEu) ||
           (cp >= 0x0660u && cp <= 0x0669u) ||
           (cp >= 0x06F0u && cp <= 0x06F9u) ||
           (cp >= 0x0966u && cp <= 0x096Fu) ||
           (cp >= 0x2070u && cp <= 0x208Eu) ||
           (cp >= 0x2150u && cp <= 0x218Bu) ||
           (cp >= 0xFF10u && cp <= 0xFF19u);
}

bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
        return true;
    }
    if (cp < 0x80u) {
        return false;
    }
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00F6u) ||
        (cp >= 0x00F8u && cp <= 0x02FFu)) {
        return true;
    }
    if ((cp >= 0x0370u && cp <= 0x1FFFu) && cp != 0x037Eu && cp != 0x0387u &&
        !(cp >= 0x0660u && cp <= 0x0669u) && !(cp >= 0x06F0u && cp <= 0x06F9u) &&
        !(cp >= 0x0966u && cp <= 0x096Fu) && cp != 0x1680u) {
        return true;
    }
    if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3130u && cp <= 0x318Fu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au) ||
        (cp >= 0x20000u && cp <= 0x2CEAFu)) {
        return true;
    }
    return false;
}

std::vector<std::pair<std::size_t, std::size_t>> gpt2_pre_tokenize(std::string_view s) {
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    std::size_t pos = 0;
    const std::size_t n = s.size();

    while (pos < n) {
        // 1. English contractions: 's|'t|'re|'ve|'m|'ll|'d
        if (s[pos] == '\'') {
            const std::size_t rem = n - pos;
            if (rem >= 2 && (s[pos + 1] == 's' || s[pos + 1] == 't' || s[pos + 1] == 'm' || s[pos + 1] == 'd')) {
                spans.emplace_back(pos, pos + 2);
                pos += 2;
                continue;
            }
            if (rem >= 3 && ((s[pos + 1] == 'r' && s[pos + 2] == 'e') ||
                             (s[pos + 1] == 'v' && s[pos + 2] == 'e') ||
                             (s[pos + 1] == 'l' && s[pos + 2] == 'l'))) {
                spans.emplace_back(pos, pos + 3);
                pos += 3;
                continue;
            }
        }

        // Helper position after optional leading single space ' '.
        const std::size_t p_after_space = (s[pos] == ' ') ? (pos + 1) : pos;
        if (p_after_space < n) {
            std::size_t next_p = p_after_space;
            const uint32_t cp = decode_utf8_at(s, p_after_space, next_p);

            // 2.  ?\p{L}+
            if (is_unicode_letter(cp)) {
                std::size_t end = next_p;
                while (end < n) {
                    std::size_t np = end;
                    const uint32_t c2 = decode_utf8_at(s, end, np);
                    if (!is_unicode_letter(c2)) {
                        break;
                    }
                    end = np;
                }
                spans.emplace_back(pos, end);
                pos = end;
                continue;
            }

            // 3.  ?\p{N}+
            if (is_unicode_number(cp)) {
                std::size_t end = next_p;
                while (end < n) {
                    std::size_t np = end;
                    const uint32_t c2 = decode_utf8_at(s, end, np);
                    if (!is_unicode_number(c2)) {
                        break;
                    }
                    end = np;
                }
                spans.emplace_back(pos, end);
                pos = end;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+
            if (!is_unicode_ws(cp)) {
                std::size_t end = next_p;
                while (end < n) {
                    std::size_t np = end;
                    const uint32_t c2 = decode_utf8_at(s, end, np);
                    if (is_unicode_ws(c2) || is_unicode_letter(c2) || is_unicode_number(c2)) {
                        break;
                    }
                    end = np;
                }
                spans.emplace_back(pos, end);
                pos = end;
                continue;
            }
        }

        // 5 & 6. \s+(?!\S)|\s+
        std::size_t ws_end = pos;
        std::size_t prev_ws_end = pos;
        while (ws_end < n) {
            std::size_t np = ws_end;
            const uint32_t c2 = decode_utf8_at(s, ws_end, np);
            if (!is_unicode_ws(c2)) {
                break;
            }
            prev_ws_end = ws_end;
            ws_end = np;
        }
        if (ws_end > pos) {
            if (ws_end < n && prev_ws_end > pos) {
                // \s+(?!\S) stops before the last whitespace char preceding \S.
                spans.emplace_back(pos, prev_ws_end);
                pos = prev_ws_end;
            } else {
                spans.emplace_back(pos, ws_end);
                pos = ws_end;
            }
            continue;
        }

        // Fallback: advance 1 byte to guarantee progress.
        spans.emplace_back(pos, pos + 1);
        ++pos;
    }

    return spans;
}

struct TrieNode {
    int32_t token_id = -1;
    std::array<int32_t, 256> next;

    TrieNode() { next.fill(-1); }
};

#endif  // PROMETHEVS_HAS_TOKENIZERS_CPP

}  // namespace

struct HfTokenizer::Impl {
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    std::unique_ptr<tokenizers::Tokenizer> tok;
    std::unordered_set<int32_t> special_ids;
    int32_t bos = -1;
    int32_t eos = -1;
    int32_t v_size = 0;
#else
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte;

    std::unordered_map<std::string, int32_t> token_to_id;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> merges;  // key: a + '\0' + b -> rank

    std::vector<TrieNode> added_trie;
    std::unordered_set<int32_t> added_ids;
    std::unordered_set<int32_t> special_ids;

    int32_t unk_id = -1;
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t vocab_count = 0;
    bool loaded = false;

    Impl() {
        init_byte_tables();
        added_trie.emplace_back();
    }

    void init_byte_tables() {
        std::array<bool, 256> is_direct{};
        for (int b = 0x21; b <= 0x7E; ++b) is_direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

        uint32_t extra_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra_cp++;
            byte_to_utf8[b].clear();
            append_utf8(cp, byte_to_utf8[b]);
            unicode_to_byte[cp] = static_cast<uint8_t>(b);
        }
    }

    void insert_added_token(std::string_view content, int32_t id) {
        if (content.empty()) {
            return;
        }
        int32_t node = 0;
        for (unsigned char uc : content) {
            int32_t nxt = added_trie[node].next[uc];
            if (nxt < 0) {
                nxt = static_cast<int32_t>(added_trie.size());
                added_trie[node].next[uc] = nxt;
                added_trie.emplace_back();
            }
            node = nxt;
        }
        added_trie[node].token_id = id;
    }

    std::pair<std::size_t, int32_t> match_added_token(std::string_view s, std::size_t start) const {
        int32_t node = 0;
        int32_t best_id = -1;
        std::size_t best_end = start;
        for (std::size_t i = start; i < s.size(); ++i) {
            const uint8_t uc = static_cast<uint8_t>(s[i]);
            const int32_t nxt = added_trie[node].next[uc];
            if (nxt < 0) {
                break;
            }
            node = nxt;
            if (added_trie[node].token_id >= 0) {
                best_id = added_trie[node].token_id;
                best_end = i + 1;
            }
        }
        return {best_end, best_id};
    }

    void bpe_encode_piece(std::string_view raw, std::vector<int32_t>& out) const {
        if (raw.empty()) {
            return;
        }
        std::vector<std::string> word;
        word.reserve(raw.size());
        for (unsigned char uc : raw) {
            word.push_back(byte_to_utf8[uc]);
        }

        if (word.size() > 1 && !merges.empty()) {
            std::string key;
            while (word.size() > 1) {
                int32_t best_rank = INT32_MAX;
                std::size_t best_idx = 0;
                for (std::size_t i = 0; i + 1 < word.size(); ++i) {
                    key.clear();
                    key.append(word[i]);
                    key.push_back('\0');
                    key.append(word[i + 1]);
                    auto it = merges.find(key);
                    if (it != merges.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = i;
                    }
                }
                if (best_rank == INT32_MAX) {
                    break;
                }
                const std::string first = word[best_idx];
                const std::string second = word[best_idx + 1];

                std::vector<std::string> next_word;
                next_word.reserve(word.size());
                std::size_t i = 0;
                while (i < word.size()) {
                    if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
                        next_word.push_back(first + second);
                        i += 2;
                    } else {
                        next_word.push_back(std::move(word[i]));
                        ++i;
                    }
                }
                word = std::move(next_word);
            }
        }

        for (const auto& sym : word) {
            auto it = token_to_id.find(sym);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
            } else if (unk_id >= 0) {
                out.push_back(unk_id);
            }
        }
    }

    void encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const {
        if (seg.empty()) {
            return;
        }
        const auto spans = gpt2_pre_tokenize(seg);
        for (const auto& [s, e] : spans) {
            bpe_encode_piece(seg.substr(s, e - s), out);
        }
    }
#endif
};

HfTokenizer::HfTokenizer() : impl_(std::make_unique<Impl>()) {}
HfTokenizer::~HfTokenizer() = default;
HfTokenizer::HfTokenizer(HfTokenizer&&) noexcept = default;
HfTokenizer& HfTokenizer::operator=(HfTokenizer&&) noexcept = default;

bool HfTokenizer::load_file(const std::string& tokenizer_json_path) {
    std::string blob;
    if (!read_file_bytes(tokenizer_json_path, blob)) {
        return false;
    }
    return load_json_blob(blob);
}

bool HfTokenizer::load_json_blob(const std::string& json_blob) {
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    impl_ = std::make_unique<Impl>();
    impl_->tok = tokenizers::Tokenizer::FromBlobJSON(json_blob);
    if (!impl_->tok) {
        return false;
    }
    impl_->v_size = static_cast<int32_t>(impl_->tok->GetVocabSize());
    for (const char* cand : {"<｜begin▁of▁sentence｜>", "<|begin_of_sentence|>", "<s>", "<bos>", "[BOS]"}) {
        const int32_t id = impl_->tok->TokenToId(cand);
        if (id >= 0) {
            impl_->bos = id;
            impl_->special_ids.insert(id);
            break;
        }
    }
    for (const char* cand : {"<｜end▁of▁sentence｜>", "<|end_of_sentence|>", "</s>", "<eos>", "[EOS]"}) {
        const int32_t id = impl_->tok->TokenToId(cand);
        if (id >= 0) {
            impl_->eos = id;
            impl_->special_ids.insert(id);
            break;
        }
    }
    return true;
#else
    JsonValue root;
    JsonParser parser(json_blob);
    if (!parser.parse(root) || !root.is_object()) {
        return false;
    }

    auto next_impl = std::make_unique<Impl>();
    int32_t max_id = -1;

    // 1. Parse model.vocab and model.merges
    const JsonValue* model = root.get("model");
    if (!model || !model->is_object()) {
        return false;
    }

    const JsonValue* vocab_val = model->get("vocab");
    if (!vocab_val || !vocab_val->is_object()) {
        return false;
    }
    const auto* vocab_obj = vocab_val->as_object();
    for (const auto& [tok, id_val] : *vocab_obj) {
        const int32_t id = static_cast<int32_t>(id_val.as_int(-1));
        if (id < 0) {
            return false;
        }
        max_id = std::max(max_id, id);
    }

    const JsonValue* added_val = root.get("added_tokens");
    if (added_val && added_val->is_array()) {
        for (const auto& entry : *added_val->as_array()) {
            const JsonValue* id_v = entry.get("id");
            if (id_v) {
                max_id = std::max(max_id, static_cast<int32_t>(id_v->as_int(-1)));
            }
        }
    }

    next_impl->id_to_token.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& [tok, id_val] : *vocab_obj) {
        const int32_t id = static_cast<int32_t>(id_val.as_int(-1));
        next_impl->token_to_id[tok] = id;
        next_impl->id_to_token[static_cast<std::size_t>(id)] = tok;
    }

    if (const JsonValue* unk_v = model->get("unk_token")) {
        if (const auto* unk_s = unk_v->as_string()) {
            auto it = next_impl->token_to_id.find(*unk_s);
            if (it != next_impl->token_to_id.end()) {
                next_impl->unk_id = it->second;
            }
        }
    }

    // Parse merges: supports both "a b" strings and ["a", "b"] 2-element arrays.
    if (const JsonValue* merges_val = model->get("merges")) {
        if (!merges_val->is_array()) {
            return false;
        }
        const auto* arr = merges_val->as_array();
        next_impl->merges.reserve(arr->size());
        int32_t rank = 0;
        for (const auto& m : *arr) {
            std::string a, b;
            if (const auto* s = m.as_string()) {
                const std::size_t sp = s->find(' ');
                if (sp == std::string::npos) {
                    continue;
                }
                a = s->substr(0, sp);
                b = s->substr(sp + 1);
            } else if (const auto* pair_arr = m.as_array()) {
                if (pair_arr->size() != 2) {
                    continue;
                }
                const auto* sa = (*pair_arr)[0].as_string();
                const auto* sb = (*pair_arr)[1].as_string();
                if (!sa || !sb) {
                    continue;
                }
                a = *sa;
                b = *sb;
            } else {
                continue;
            }
            std::string key;
            key.reserve(a.size() + 1 + b.size());
            key.append(a);
            key.push_back('\0');
            key.append(b);
            next_impl->merges.emplace(std::move(key), rank++);
        }
    }

    // 2. Parse added_tokens
    if (added_val && added_val->is_array()) {
        for (const auto& entry : *added_val->as_array()) {
            if (!entry.is_object()) {
                continue;
            }
            const JsonValue* id_v = entry.get("id");
            const JsonValue* content_v = entry.get("content");
            if (!id_v || !content_v || !content_v->is_string()) {
                continue;
            }
            const int32_t id = static_cast<int32_t>(id_v->as_int(-1));
            const std::string& content = *content_v->as_string();
            if (id < 0 || content.empty()) {
                continue;
            }
            const bool is_special = entry.get("special") ? entry.get("special")->as_bool(false) : false;

            if (static_cast<std::size_t>(id) >= next_impl->id_to_token.size()) {
                next_impl->id_to_token.resize(static_cast<std::size_t>(id + 1));
            }
            next_impl->id_to_token[static_cast<std::size_t>(id)] = content;
            next_impl->token_to_id[content] = id;
            next_impl->added_ids.insert(id);
            if (is_special) {
                next_impl->special_ids.insert(id);
            }
            next_impl->insert_added_token(content, id);
        }
    }

    next_impl->vocab_count = static_cast<int32_t>(next_impl->id_to_token.size());

    // 3. Detect BOS / EOS IDs
    for (const char* cand : {"<｜begin▁of▁sentence｜>", "<|begin_of_sentence|>", "<s>", "<bos>", "[BOS]"}) {
        auto it = next_impl->token_to_id.find(cand);
        if (it != next_impl->token_to_id.end()) {
            next_impl->bos_id = it->second;
            break;
        }
    }
    for (const char* cand : {"<｜end▁of▁sentence｜>", "<|end_of_sentence|>", "</s>", "<eos>", "[EOS]"}) {
        auto it = next_impl->token_to_id.find(cand);
        if (it != next_impl->token_to_id.end()) {
            next_impl->eos_id = it->second;
            break;
        }
    }

    next_impl->loaded = true;
    impl_ = std::move(next_impl);
    return true;
#endif
}

std::vector<int32_t> HfTokenizer::encode(std::string_view text, bool add_special_tokens) const {
    std::vector<int32_t> out;
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    if (!impl_->tok) {
        return out;
    }
    if (add_special_tokens && impl_->bos >= 0) {
        out.push_back(impl_->bos);
    }
    auto ids = impl_->tok->Encode(std::string(text));
    out.insert(out.end(), ids.begin(), ids.end());
    return out;
#else
    if (!impl_->loaded) {
        return out;
    }
    if (add_special_tokens && impl_->bos_id >= 0) {
        bool already_has_bos = false;
        if (static_cast<std::size_t>(impl_->bos_id) < impl_->id_to_token.size()) {
            const std::string& bos_str = impl_->id_to_token[static_cast<std::size_t>(impl_->bos_id)];
            if (!bos_str.empty() && text.size() >= bos_str.size() &&
                text.compare(0, bos_str.size(), bos_str) == 0) {
                already_has_bos = true;
            }
        }
        if (!already_has_bos) {
            out.push_back(impl_->bos_id);
        }
    }

    std::size_t plain_start = 0;
    std::size_t i = 0;
    while (i < text.size()) {
        const auto [match_end, match_id] = impl_->match_added_token(text, i);
        if (match_id >= 0) {
            if (i > plain_start) {
                impl_->encode_plain_segment(text.substr(plain_start, i - plain_start), out);
            }
            out.push_back(match_id);
            i = match_end;
            plain_start = i;
        } else {
            ++i;
        }
    }
    if (plain_start < text.size()) {
        impl_->encode_plain_segment(text.substr(plain_start), out);
    }
    return out;
#endif
}

std::string HfTokenizer::decode(const int32_t* ids, std::size_t n, bool skip_special_tokens) const {
    if (!ids || n == 0) {
        return {};
    }
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    if (!impl_->tok) {
        return {};
    }
    std::vector<int32_t> filtered;
    filtered.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (skip_special_tokens && impl_->special_ids.count(ids[i]) > 0) {
            continue;
        }
        filtered.push_back(ids[i]);
    }
    return impl_->tok->Decode(filtered);
#else
    if (!impl_->loaded) {
        return {};
    }
    std::string out;
    for (std::size_t i = 0; i < n; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || static_cast<std::size_t>(id) >= impl_->id_to_token.size()) {
            continue;
        }
        if (skip_special_tokens && impl_->special_ids.count(id) > 0) {
            continue;
        }
        const std::string& piece = impl_->id_to_token[static_cast<std::size_t>(id)];
        if (impl_->added_ids.count(id) > 0) {
            out.append(piece);
            continue;
        }
        std::size_t pos = 0;
        while (pos < piece.size()) {
            std::size_t next_pos = pos;
            const uint32_t cp = decode_utf8_at(piece, pos, next_pos);
            auto it = impl_->unicode_to_byte.find(cp);
            if (it != impl_->unicode_to_byte.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(piece.data() + pos, next_pos - pos);
            }
            pos = next_pos;
        }
    }
    return out;
#endif
}

std::string HfTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    return decode(ids.data(), ids.size(), skip_special_tokens);
}

std::string HfTokenizer::id_to_piece(int32_t id) const {
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    if (!impl_->tok || id < 0) {
        return {};
    }
    return impl_->tok->IdToToken(id);
#else
    if (!impl_->loaded || id < 0 || static_cast<std::size_t>(id) >= impl_->id_to_token.size()) {
        return {};
    }
    return impl_->id_to_token[static_cast<std::size_t>(id)];
#endif
}

int32_t HfTokenizer::token_to_id(std::string_view token) const {
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    if (!impl_->tok) {
        return -1;
    }
    return impl_->tok->TokenToId(std::string(token));
#else
    if (!impl_->loaded) {
        return -1;
    }
    auto it = impl_->token_to_id.find(std::string(token));
    return it == impl_->token_to_id.end() ? -1 : it->second;
#endif
}

int32_t HfTokenizer::vocab_size() const {
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    return impl_->v_size;
#else
    return impl_->vocab_count;
#endif
}

int32_t HfTokenizer::bos_id() const {
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    return impl_->bos;
#else
    return impl_->bos_id;
#endif
}

int32_t HfTokenizer::eos_id() const {
#ifdef PROMETHEVS_HAS_TOKENIZERS_CPP
    return impl_->eos;
#else
    return impl_->eos_id;
#endif
}

std::size_t HfTokenizer::utf8_complete_prefix(std::string_view s) {
    if (s.empty()) {
        return 0;
    }
    std::size_t cont = 0;
    std::size_t idx = s.size();
    while (idx > 0 && cont < 3 && (static_cast<uint8_t>(s[idx - 1]) & 0xC0u) == 0x80u) {
        --idx;
        ++cont;
    }
    if (idx == 0) {
        // String begins with continuation bytes only; do not stall caller.
        return s.size();
    }
    const std::size_t lead_pos = idx - 1;
    const uint8_t lead = static_cast<uint8_t>(s[lead_pos]);
    std::size_t expected_len = 1;
    if ((lead & 0x80u) == 0) {
        expected_len = 1;
    } else if ((lead & 0xE0u) == 0xC0u) {
        expected_len = 2;
    } else if ((lead & 0xF0u) == 0xE0u) {
        expected_len = 3;
    } else if ((lead & 0xF8u) == 0xF0u) {
        expected_len = 4;
    } else {
        return s.size();
    }
    const std::size_t actual_len = s.size() - lead_pos;
    if (actual_len >= expected_len) {
        return s.size();
    }
    return lead_pos;
}

}  // namespace promethevs::tokenizer
