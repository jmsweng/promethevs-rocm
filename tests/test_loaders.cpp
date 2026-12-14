// test_loaders.cpp -- Unit tests for SafetensorsShard, SafetensorsIndex, and GGUFReader.

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "formats/gguf_reader.hpp"
#include "formats/safetensors.hpp"

namespace fs = std::filesystem;
using namespace promethevs::fmt;

namespace {

void write_safetensors_file(const std::string& path, const std::string& header_json,
                            const std::vector<uint8_t>& payload) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    uint64_t hlen = header_json.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(header_json.data(), static_cast<std::streamsize>(hlen));
    f.write(reinterpret_cast<const char*>(payload.data()),
            static_cast<std::streamsize>(payload.size()));
    assert(f.good());
}

void test_safetensors() {
    const fs::path base = "/tmp/promethevs_test_st";
    fs::remove_all(base);
    const fs::path dir_a = base / "dir_a";
    const fs::path dir_b = base / "dir_b";
    fs::create_directories(dir_a);
    fs::create_directories(dir_b);

    // Shard 1 in dir_a: weight_fp4 (64B) + scale_e8m0 (8B)
    std::vector<uint8_t> s1_data(72);
    for (size_t i = 0; i < 64; ++i) s1_data[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    for (size_t i = 0; i < 8; ++i) s1_data[64 + i] = static_cast<uint8_t>(120 + i);

    const std::string s1_hdr =
        "{"
        "\"__metadata__\":{\"format\":\"pt\",\"nested\":{\"a\":1,\"b\":[true,false,null]}},"
        "\"weight_fp4\":{\"dtype\":\"F4_E2M1\",\"shape\":[8,16],\"data_offsets\":[0,64]},"
        "\"scale_e8m0\":{\"dtype\":\"F8_E8M0\",\"shape\":[8,1],\"data_offsets\":[64,72]}"
        "}";
    write_safetensors_file((dir_a / "shard-00001.safetensors").string(), s1_hdr, s1_data);

    // Shard 2 in dir_b: bias_bf16 (8B) + act_f32 (16B) + gate_e4m3 (16B)
    std::vector<uint8_t> s2_data(40);
    for (size_t i = 0; i < s2_data.size(); ++i) s2_data[i] = static_cast<uint8_t>(0xA0 ^ i);

    const std::string s2_hdr =
        "{"
        "\"bias_bf16\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},"
        "\"act_f32\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[8,24]},"
        "\"gate_e4m3\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,4],\"data_offsets\":[24,40]}"
        "}";
    write_safetensors_file((dir_b / "shard-00002.safetensors").string(), s2_hdr, s2_data);

    // Write model.safetensors.index.json in dir_a
    {
        std::ofstream idx(dir_a / "model.safetensors.index.json", std::ios::trunc);
        idx << "{\n"
            << "  \"metadata\": {\"total_size\": 112},\n"
            << "  \"weight_map\": {\n"
            << "    \"weight_fp4\": \"shard-00001.safetensors\",\n"
            << "    \"scale_e8m0\": \"shard-00001.safetensors\",\n"
            << "    \"bias_bf16\": \"shard-00002.safetensors\",\n"
            << "    \"act_f32\": \"shard-00002.safetensors\",\n"
            << "    \"gate_e4m3\": \"shard-00002.safetensors\"\n"
            << "  }\n"
            << "}\n";
    }

    SafetensorsIndex index;
    std::string err;
    assert(index.open(dir_a.string() + ";" + dir_b.string(), "model.safetensors.index.json", &err));
    assert(index.tensor_count() == 5);
    assert(index.has_tensor("weight_fp4"));
    assert(!index.has_tensor("nonexistent"));

    auto v1 = index.get_tensor("weight_fp4");
    assert(v1.valid());
    assert(v1.dtype == DType::F4_E2M1);
    assert((v1.shape == std::vector<int64_t>{8, 16}));
    assert(v1.nbytes == 64);
    assert(std::memcmp(v1.ptr, s1_data.data(), 64) == 0);

    auto v2 = index.get_tensor("scale_e8m0");
    assert(v2.valid());
    assert(v2.dtype == DType::F8_E8M0);
    assert((v2.shape == std::vector<int64_t>{8, 1}));
    assert(v2.nbytes == 8);
    assert(std::memcmp(v2.ptr, s1_data.data() + 64, 8) == 0);

    auto v3 = index.get_tensor("bias_bf16");
    assert(v3.valid());
    assert(v3.dtype == DType::BF16);
    assert((v3.shape == std::vector<int64_t>{4}));
    assert(v3.nbytes == 8);
    assert(std::memcmp(v3.ptr, s2_data.data(), 8) == 0);

    auto v4 = index.get_tensor("act_f32");
    assert(v4.valid());
    assert(v4.dtype == DType::F32);
    assert((v4.shape == std::vector<int64_t>{2, 2}));
    assert(v4.nbytes == 16);
    assert(std::memcmp(v4.ptr, s2_data.data() + 8, 16) == 0);

    auto v5 = index.get_tensor("gate_e4m3");
    assert(v5.valid());
    assert(v5.dtype == DType::F8_E4M3);
    assert((v5.shape == std::vector<int64_t>{4, 4}));
    assert(v5.nbytes == 16);
    assert(std::memcmp(v5.ptr, s2_data.data() + 24, 16) == 0);

    assert(!index.get_tensor("missing").valid());

    fs::remove_all(base);
    std::printf("[PASS] test_safetensors\n");
}

void append_pod(std::vector<uint8_t>& buf, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
}

template <typename T>
void append_val(std::vector<uint8_t>& buf, T v) {
    append_pod(buf, &v, sizeof(T));
}

void append_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
    uint64_t len = s.size();
    append_val(buf, len);
    append_pod(buf, s.data(), s.size());
}

void test_gguf() {
    const std::string path = "/tmp/promethevs_test_model.gguf";
    std::remove(path.c_str());

    std::vector<uint8_t> buf;
    append_pod(buf, "GGUF", 4);
    append_val<uint32_t>(buf, 3);  // version
    append_val<uint64_t>(buf, 2);  // tensor_count
    append_val<uint64_t>(buf, 7);  // kv_count

    // 1. general.architecture (STRING)
    append_gguf_str(buf, "general.architecture");
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::STRING));
    append_gguf_str(buf, "deepseek2");

    // 2. general.alignment (UINT32)
    append_gguf_str(buf, "general.alignment");
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::UINT32));
    append_val<uint32_t>(buf, 32);

    // 3. block_count (INT32)
    append_gguf_str(buf, "block_count");
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::INT32));
    append_val<int32_t>(buf, -61);

    // 4. rope.freq_base (FLOAT32)
    append_gguf_str(buf, "rope.freq_base");
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::FLOAT32));
    append_val<float>(buf, 10000.5f);

    // 5. is_moe (BOOL)
    append_gguf_str(buf, "is_moe");
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::BOOL));
    append_val<uint8_t>(buf, 1);

    // 6. expert_ids (ARRAY of UINT32)
    append_gguf_str(buf, "expert_ids");
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::ARRAY));
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::UINT32));
    append_val<uint64_t>(buf, 4);
    append_val<uint32_t>(buf, 0);
    append_val<uint32_t>(buf, 1);
    append_val<uint32_t>(buf, 2);
    append_val<uint32_t>(buf, 255);

    // 7. layer_names (ARRAY of STRING)
    append_gguf_str(buf, "layer_names");
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::ARRAY));
    append_val<uint32_t>(buf, static_cast<uint32_t>(GGUFType::STRING));
    append_val<uint64_t>(buf, 2);
    append_gguf_str(buf, "l0");
    append_gguf_str(buf, "l1");

    // Tensor 0: blk.0.attn_q.weight
    append_gguf_str(buf, "blk.0.attn_q.weight");
    append_val<uint32_t>(buf, 2);
    append_val<uint64_t>(buf, 64);
    append_val<uint64_t>(buf, 32);
    append_val<uint32_t>(buf, 1);   // ggml_type
    append_val<uint64_t>(buf, 0);   // offset

    // Tensor 1: blk.0.ffn_gate.weight
    append_gguf_str(buf, "blk.0.ffn_gate.weight");
    append_val<uint32_t>(buf, 3);
    append_val<uint64_t>(buf, 4);
    append_val<uint64_t>(buf, 8);
    append_val<uint64_t>(buf, 16);
    append_val<uint32_t>(buf, 0);   // ggml_type
    append_val<uint64_t>(buf, 64);  // offset

    // Pad to 32-byte alignment
    while (buf.size() % 32 != 0) buf.push_back(0);
    [[maybe_unused]] const size_t expected_data_offset = buf.size();

    std::vector<uint8_t> t0(64);
    std::vector<uint8_t> t1(128);
    for (size_t i = 0; i < t0.size(); ++i) t0[i] = static_cast<uint8_t>(i + 11);
    for (size_t i = 0; i < t1.size(); ++i) t1[i] = static_cast<uint8_t>(255 - i);
    append_pod(buf, t0.data(), t0.size());
    append_pod(buf, t1.data(), t1.size());

    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(buf.data()),
                static_cast<std::streamsize>(buf.size()));
        assert(f.good());
    }

    GGUFReader reader;
    std::string err;
    assert(reader.open(path, &err));
    assert(reader.data_offset() == expected_data_offset);
    assert(reader.data_offset() % 32 == 0);
    assert(reader.alignment() == 32);
    assert(reader.kv_count() == 7);
    assert(reader.tensor_count() == 2);

    assert(reader.get_kv("general.architecture")->as_str() == "deepseek2");
    assert(reader.get_kv("general.alignment")->as_u64() == 32);
    assert(reader.get_kv("block_count")->as_i64() == -61);
    assert(std::fabs(reader.get_kv("rope.freq_base")->as_f64() - 10000.5) < 1e-4);
    assert(reader.get_kv("is_moe")->as_bool() == true);

    [[maybe_unused]] const auto* eids = reader.get_kv("expert_ids");
    assert(eids && eids->arr.size() == 4);
    assert(eids->arr[0].as_u64() == 0);
    assert(eids->arr[3].as_u64() == 255);

    [[maybe_unused]] const auto* lnames = reader.get_kv("layer_names");
    assert(lnames && lnames->arr.size() == 2);
    assert(lnames->arr[0].as_str() == "l0");
    assert(lnames->arr[1].as_str() == "l1");

    [[maybe_unused]] const auto* gt0 = reader.find_tensor("blk.0.attn_q.weight");
    assert(gt0 != nullptr);
    assert(gt0->ndim == 2 && gt0->dims[0] == 64 && gt0->dims[1] == 32);
    assert(gt0->ggml_type == 1 && gt0->offset == 0);
    assert(std::memcmp(gt0->ptr, t0.data(), t0.size()) == 0);

    [[maybe_unused]] const auto* gt1 = reader.find_tensor("blk.0.ffn_gate.weight");
    assert(gt1 != nullptr);
    assert(gt1->ndim == 3 && gt1->dims[0] == 4 && gt1->dims[1] == 8 && gt1->dims[2] == 16);
    assert(gt1->ggml_type == 0 && gt1->offset == 64);
    assert(std::memcmp(gt1->ptr, t1.data(), t1.size()) == 0);

    assert(reader.find_tensor("does_not_exist") == nullptr);

    reader.close();
    std::remove(path.c_str());
    std::printf("[PASS] test_gguf\n");
}

}  // namespace

int main() {
    test_safetensors();
    test_gguf();
    std::printf("All loader tests passed.\n");
    return 0;
}
