# Promethevs-ROCm

A standalone Linux + AMD ROCm/HIP C++20 implementation of **Compress-then-Correct** Mixture-of-Experts (MoE) inference, with zero `llama.cpp` or `ggml` dependencies.

Targets the **AMD Radeon AI PRO R9700 (`gfx1201`)** with RDNA 4 FP8 WMMA kernels and includes multi-arch fallbacks for other ROCm GPUs (`gfx11xx`, `gfx1151`, `gfx90a`, `gfx942`), plus an AVX2 CPU backend and raw Linux `io_uring` (`O_DIRECT`) expert streaming.

## Key Features

- **Model Support:** `DeepSeek-V4.1-Flash-1214` (and `1017` compatibility) behind modular `MoEModel` traits (`src/model/moe_traits.hpp`).
- **Contract E1 Bit-Exact Stores:**
  - `b2v1` (`HV41B2PK` / `HV41B2S1`): 2-bit-per-weight routed expert store (8×32-K tiles, 83 B/tile, 4 KiB-aligned sections) for fast speculative drafting.
  - `plv1` (`HV41PLPK` / `HV41PLS1`): lossless correction planes with `HV41CB02` margin-indexed 15×15×7 codebooks that restore exact original FP4 E2M1 codes (including `-0` nibble `8`) and E8M0 scales bit-for-bit.
- **Zero-Copy Large Tables & Async I/O:** Memory-mapped Engram tables (`layers.{1,14}.engram.embed.*`, ~189 GiB) and `io_uring` `O_DIRECT` expert cache (`ExpertCache`) with single-flight coalescing, DC32 eviction, and `keep-3` substitution.
- **5-Lane SCF Speculative Runtime:** Self-correcting verification loop, `.hvst` state snapshots, and margin-gated audit endpoint.
- **Hybrid Tokenizer & OpenAI Proxy:** Built-in zero-dependency C++20 HuggingFace ByteLevel-BPE tokenizer (`HfTokenizer`, with optional `tokenizers-cpp`), paired with `proxy/proxy.py` for OpenAI-compatible chat/streaming/tools endpoints.

## Repository Layout

| Path | Description |
| --- | --- |
| `src/formats/` | `e2m1_e4m3`, `requant_dp`, `b2v1`, `plv1`, zero-dependency `safetensors` & `gguf` readers |
| `src/storage/` | Raw `<linux/io_uring.h>` reader and `ExpertCache` |
| `src/cpu/` | AVX2 `b2` / FP4 kernels |
| `src/gpu/` | `ComputeBackend`, `CpuRefBackend`, ROCm/HIP kernels (`gfx1201` WMMA + fallbacks) |
| `src/model/` | `MoEModelConfig` (`from_json` with nested `text_config` / `rope_scaling`) & `DeepSeekV41Model` |
| `src/tokenizer/` | `HfTokenizer` (built-in ByteLevel-BPE + optional `tokenizers-cpp`) |
| `src/runtime/` | 5-lane speculative scheduler, SCF corrector, `.hvst` state store |
| `src/server/` | Loopback HTTP/SSE server (`promethevs-server`) |
| `tools/` | `b2pack`, `plane_stats`, `planepack`, `build_stores.py`, `gen_engram_meta.py` |
| `proxy/` | OpenAI-compatible proxy (`proxy.py`) |
| `scripts/` | `check_hardware.sh`, `start_engine.sh`, `stop_engine.sh`, `verify_install.py` |
| `tests/` | Format, restore, loader, `io_uring`, kernel parity, model parity, tokenizer, SCF, HTTP, and 1214 compatibility tests |

## Build & Test

### CPU Build
```bash
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DPROMETHEVS_ENABLE_HIP=OFF \
  -DPROMETHEVS_ENABLE_TOKENIZERS_CPP=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

### ROCm / HIP Build (Linux with ROCm)
```bash
cmake -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPROMETHEVS_ENABLE_HIP=ON \
  -DPROMETHEVS_ENABLE_TOKENIZERS_CPP=OFF
cmake --build build-hip -j
ctest --test-dir build-hip --output-on-failure
```

## Quick Start (`DeepSeek-V4.1-Flash-1214`)

1. **Generate Engram metadata** (requires Python `tokenizers` and `numpy`):
   ```bash
   python3 tools/gen_engram_meta.py \
     --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
     --out /path/to/stores/engram_meta.bin
   ```

2. **Build `b2v1` and `plv1` expert stores** (resumable; auto-detects dimensions from `config.json`):
   ```bash
   python3 tools/build_stores.py \
     --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
     --out-dir /path/to/stores
   ```

3. **Launch server + OpenAI proxy:**
   ```bash
   ulimit -l unlimited
   ./scripts/start_engine.sh \
     --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
     --b2-pack /path/to/stores/experts.b2pk \
     --plane-pack /path/to/stores/experts.plpk \
     --engram-meta /path/to/stores/engram_meta.bin \
     --cache-gb 16
   ```

For a quick smoke test without model weights:
```bash
./scripts/start_engine.sh --synthetic-smoke
```

## Credits & License

- Binary store formats (`b2v1`, `plv1`) and Compress-then-Correct architectural inspiration are based on [Magnvs7/Promethevs](https://github.com/Magnvs7/Promethevs) (Copyright (c) 2026 Ryan Flavell, MAGNVS Ltd).
- DeepSeek-V4.1 model architecture and tokenizer specifications: Copyright (c) DeepSeek-AI (MIT License).
- See [NOTICE](NOTICE) for full attributions.

This repository is licensed under the [MIT License](LICENSE).
