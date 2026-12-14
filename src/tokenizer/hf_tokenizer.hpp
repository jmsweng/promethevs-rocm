#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace promethevs::tokenizer {

/**
 * Hybrid HuggingFace tokenizer wrapper.
 *
 * When built with PROMETHEVS_HAS_TOKENIZERS_CPP, delegates to tokenizers-cpp.
 * Otherwise, uses a built-in zero-dependency C++20 ByteLevel-BPE engine
 * compatible with DeepSeek / GPT-2 tokenizer.json files.
 */
class HfTokenizer {
public:
    HfTokenizer();
    ~HfTokenizer();

    HfTokenizer(HfTokenizer&&) noexcept;
    HfTokenizer& operator=(HfTokenizer&&) noexcept;
    HfTokenizer(const HfTokenizer&) = delete;
    HfTokenizer& operator=(const HfTokenizer&) = delete;

    bool load_file(const std::string& tokenizer_json_path);
    bool load_json_blob(const std::string& json_blob);

    std::vector<int32_t> encode(std::string_view text, bool add_special_tokens = false) const;

    std::string decode(const int32_t* ids, std::size_t n, bool skip_special_tokens = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;

    std::string id_to_piece(int32_t id) const;
    int32_t token_to_id(std::string_view token) const;
    int32_t vocab_size() const;

    int32_t bos_id() const;
    int32_t eos_id() const;

    /**
     * Returns the byte length of the longest prefix of `s` that ends on a
     * complete UTF-8 codepoint boundary (useful for streaming decode).
     */
    static std::size_t utf8_complete_prefix(std::string_view s);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace promethevs::tokenizer
