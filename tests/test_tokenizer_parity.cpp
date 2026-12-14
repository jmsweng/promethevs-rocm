#include "tokenizer/hf_tokenizer.hpp"

#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using promethevs::tokenizer::HfTokenizer;

namespace {

[[maybe_unused]] std::string make_bytelevel_vocab_json(const std::string& merges_json) {
    // Build a complete 256-byte ByteLevel initial alphabet + merged tokens + DeepSeek special tokens.
    auto append_utf8 = [](uint32_t cp, std::string& out) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    };
    auto json_escape = [](const std::string& s) {
        std::string out;
        for (unsigned char c : s) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else out.push_back(static_cast<char>(c));
        }
        return out;
    };

    bool is_direct[256]{};
    for (int b = 0x21; b <= 0x7E; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

    std::ostringstream oss;
    oss << "{\n"
        << "  \"added_tokens\": [\n"
        << "    {\"id\": 300, \"content\": \"<｜begin▁of▁sentence｜>\", \"special\": true},\n"
        << "    {\"id\": 301, \"content\": \"<｜end▁of▁sentence｜>\", \"special\": true},\n"
        << "    {\"id\": 302, \"content\": \"<｜User｜>\", \"special\": true},\n"
        << "    {\"id\": 303, \"content\": \"<｜Assistant｜>\", \"special\": true},\n"
        << "    {\"id\": 304, \"content\": \"</think>\", \"special\": true},\n"
        << "    {\"id\": 305, \"content\": \"<｜DSML｜>\", \"special\": true}\n"
        << "  ],\n"
        << "  \"model\": {\n"
        << "    \"type\": \"BPE\",\n"
        << "    \"vocab\": {\n";

    uint32_t extra_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra_cp++;
        std::string sym;
        append_utf8(cp, sym);
        oss << "      \"" << json_escape(sym) << "\": " << b << ",\n";
    }
    oss << "      \"he\": 256,\n"
        << "      \"hel\": 257,\n"
        << "      \"hell\": 258,\n"
        << "      \"hello\": 259,\n"
        << "      \"Ġw\": 260,\n"
        << "      \"Ġwo\": 261,\n"
        << "      \"Ġwor\": 262,\n"
        << "      \"Ġworl\": 263,\n"
        << "      \"Ġworld\": 264\n"
        << "    },\n"
        << "    \"merges\": " << merges_json << "\n"
        << "  }\n"
        << "}\n";
    return oss.str();
}

void test_utf8_complete_prefix() {
    assert(HfTokenizer::utf8_complete_prefix("") == 0);
    assert(HfTokenizer::utf8_complete_prefix("abc") == 3);

    // 2-byte 'é' (C3 A9)
    const std::string two = "\xC3\xA9";
    assert(HfTokenizer::utf8_complete_prefix(two) == 2);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(two.data(), 1)) == 0);

    // 3-byte '你' (E4 BD A0)
    const std::string three = "你";
    assert(three.size() == 3);
    assert(HfTokenizer::utf8_complete_prefix(three) == 3);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(three.data(), 2)) == 0);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(three.data(), 1)) == 0);

    // 4-byte '🚀' (F0 9F 9A 80)
    const std::string four = "🚀";
    assert(four.size() == 4);
    assert(HfTokenizer::utf8_complete_prefix(four) == 4);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(four.data(), 3)) == 0);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(four.data(), 2)) == 0);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(four.data(), 1)) == 0);

    // Mixed: "a你好🚀" (1 + 3 + 3 + 4 = 11 bytes)
    const std::string mixed = "a你好🚀";
    assert(mixed.size() == 11);
    assert(HfTokenizer::utf8_complete_prefix(mixed) == 11);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(mixed.data(), 10)) == 7);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(mixed.data(), 8)) == 7);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(mixed.data(), 7)) == 7);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(mixed.data(), 6)) == 4);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(mixed.data(), 5)) == 4);
    assert(HfTokenizer::utf8_complete_prefix(std::string_view(mixed.data(), 4)) == 4);
}

void run_roundtrip_suite(const HfTokenizer& tok) {
    assert(tok.vocab_size() == 306);
    assert(tok.bos_id() == 300);
    assert(tok.eos_id() == 301);
    assert(tok.token_to_id("<｜User｜>") == 302);
    assert(tok.token_to_id("<｜Assistant｜>") == 303);
    assert(tok.token_to_id("</think>") == 304);
    assert(tok.token_to_id("<｜DSML｜>") == 305);
    assert(tok.id_to_piece(302) == "<｜User｜>");
    assert(tok.id_to_piece(259) == "hello");

    // "hello world" -> [259, 264]
    {
        auto ids = tok.encode("hello world", false);
        assert(ids.size() == 2);
        assert(ids[0] == 259 && ids[1] == 264);
        assert(tok.decode(ids, false) == "hello world");

        auto ids_bos = tok.encode("hello world", true);
        assert(ids_bos.size() == 3);
        assert(ids_bos[0] == 300 && ids_bos[1] == 259 && ids_bos[2] == 264);
        assert(tok.decode(ids_bos, true) == "hello world");
    }

    // Round-trip across code, Unicode/CJK, emoji, and DeepSeek special tokens.
    const std::vector<std::string> samples = {
        "",
        "int main() { return x + 42; } // a->b",
        "你好世界",
        "🚀🌟",
        "<｜begin▁of▁sentence｜><｜User｜>hello world<｜Assistant｜></think><｜DSML｜><｜end▁of▁sentence｜>",
        "   multiple\t\tspaces\n\n你好世界 🚀 ",
    };
    for (const auto& s : samples) {
        auto ids = tok.encode(s, false);
        std::string dec = tok.decode(ids, false);
        assert(dec == s);
    }

    // Atomic special token verification.
    {
        auto ids = tok.encode("<｜User｜>hello</think>", false);
        assert(ids.size() == 3);
        assert(ids[0] == 302 && ids[1] == 259 && ids[2] == 304);
        assert(tok.decode(ids, true) == "hello");
    }
}

int run_self_test() {
    test_utf8_complete_prefix();

    // 1. String merges format
    {
        const std::string merges_str =
            "[\"h e\", \"he l\", \"hel l\", \"hell o\", "
            "\"Ġ w\", \"Ġw o\", \"Ġwo r\", \"Ġwor l\", \"Ġworl d\"]";
        HfTokenizer tok;
        assert(tok.load_json_blob(make_bytelevel_vocab_json(merges_str)));
        run_roundtrip_suite(tok);
    }

    // 2. 2-element array merges format
    {
        const std::string merges_arr =
            "[[\"h\", \"e\"], [\"he\", \"l\"], [\"hel\", \"l\"], [\"hell\", \"o\"], "
            "[\"Ġ\", \"w\"], [\"Ġw\", \"o\"], [\"Ġwo\", \"r\"], [\"Ġwor\", \"l\"], [\"Ġworl\", \"d\"]]";
        HfTokenizer tok;
        assert(tok.load_json_blob(make_bytelevel_vocab_json(merges_arr)));
        run_roundtrip_suite(tok);
    }

    std::cout << "[PASS] test_tokenizer_parity self-test passed\n";
    return 0;
}

std::string hex_decode(const std::string& hex) {
    std::string out;
    out.reserve(hex.size() / 2);
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
        auto nibble = [](char c) -> uint8_t {
            if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
            if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
            if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
            return 0;
        };
        out.push_back(static_cast<char>((nibble(hex[i]) << 4) | nibble(hex[i + 1])));
    }
    return out;
}

std::vector<int32_t> parse_id_list(const std::string& s) {
    std::vector<int32_t> ids;
    if (s.empty()) {
        return ids;
    }
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            ids.push_back(static_cast<int32_t>(std::stol(item)));
        }
    }
    return ids;
}

int run_compare(const std::string& tok_path, const std::string& cases_path) {
    HfTokenizer tok;
    if (!tok.load_file(tok_path)) {
        std::cerr << "[FAIL] Could not load tokenizer: " << tok_path << "\n";
        return 1;
    }

    std::ifstream ifs(cases_path);
    if (!ifs.is_open()) {
        std::cerr << "[FAIL] Could not open cases file: " << cases_path << "\n";
        return 1;
    }

    std::string line;
    int case_idx = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) {
            continue;
        }
        const std::size_t t1 = line.find('\t');
        const std::size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos) {
            std::cerr << "[FAIL] Malformed line " << case_idx << "\n";
            return 1;
        }
        const std::string input = hex_decode(line.substr(0, t1));
        const std::vector<int32_t> expected_ids = parse_id_list(line.substr(t1 + 1, t2 - t1 - 1));
        const std::string expected_dec = hex_decode(line.substr(t2 + 1));

        const std::vector<int32_t> got_ids = tok.encode(input, false);
        if (got_ids != expected_ids) {
            std::cerr << "[FAIL] Case " << case_idx << " encode mismatch for input: " << input << "\n";
            std::cerr << "  expected (" << expected_ids.size() << "):";
            for (int32_t id : expected_ids) std::cerr << " " << id;
            std::cerr << "\n  got      (" << got_ids.size() << "):";
            for (int32_t id : got_ids) std::cerr << " " << id;
            std::cerr << "\n";
            return 1;
        }

        const std::string got_dec = tok.decode(got_ids, false);
        if (got_dec != expected_dec) {
            std::cerr << "[FAIL] Case " << case_idx << " decode mismatch\n";
            std::cerr << "  expected: [" << expected_dec << "]\n";
            std::cerr << "  got     : [" << got_dec << "]\n";
            return 1;
        }
        ++case_idx;
    }

    std::cout << "[PASS] HuggingFace tokenizers parity verified across " << case_idx << " cases\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        return run_self_test();
    }
    if (argc == 4 && std::string_view(argv[1]) == "--compare") {
        return run_compare(argv[2], argv[3]);
    }
    std::cerr << "Usage: " << argv[0] << " [--compare <tokenizer.json> <cases.txt>]\n";
    return 1;
}
