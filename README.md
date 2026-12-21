# Promethevs-ROCm

A standalone Linux + AMD ROCm/HIP C++20 implementation of **Compress-then-Correct** Mixture-of-Experts (MoE) inference, with zero `llama.cpp` or `ggml` dependencies.

Targets the **AMD Radeon AI PRO R9700 (`gfx1201`)** with RDNA 4 FP8 WMMA kernels and includes multi-arch fallbacks for other ROCm GPUs (`gfx11xx`, `gfx1151`, `gfx90a`, `gfx942`), plus an AVX2 CPU backend and raw Linux `io_uring` (`O_DIRECT`) expert streaming.

> **Expected Speed (`DeepSeek-V4.1-Flash-1214`, 510 GB MoE on R9700 32 GiB + 62 GiB RAM + dual NVMe ~6–7 GB/s):**
> - **Full FP4-equivalent precision (`--scf-margin 0.45`, default):** **~1.3–2.1 tok/s** typical/cold (up to **~3.1 tok/s** warm), bounded primarily by NVMe read throughput for `plv1` correction planes.
> - **Near-tie SCF (`--scf-margin 0.10`):** **~1.6–2.5 tok/s** (5/5 answer match vs `0.45` in multi-subject tests).
> - **Pure 2-bit `b2` only (`--scf-margin 0.00`, no FP4 checks):** **~2.4 tok/s** cold, **~4.0–6.2 tok/s** warm (up to **~20 tok/s** when fully VRAM-resident).
> - **Prefill (`--prompt-exact`, default):** **~2–3 tok/s** cold (`~9–13s` for ~25–30 prompt tokens), **~0.15–0.30s** on warm prefix-cache hits. Long prompts (thousands of tokens) trigger full `plv1` NVMe restoration (~60–90s+); pass `--no-prompt-exact` for faster 2-bit `b2` prefill.
>
> See [Benchmarks & Tuning](#benchmarks--tuning-deepseek-v41-flash-1214) below for full threshold sweeps and hardware bottleneck details.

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

## Benchmarks & Tuning (`DeepSeek-V4.1-Flash-1214`)

Measured on `DeepSeek-V4.1-Flash-1214` (510 GB total; 40 layers, `D=5120`, `FF=2304`, 384 routed experts, 6 active/token, ~165 GiB `b2v1` + ~160 GiB `plv1` + ~189 GiB mmap Engram) on the reference Pop!_OS workstation:

- **GPU:** AMD Radeon AI PRO R9700 32 GiB GDDR6 (`gfx1201`, RDNA 4) — ~30.3 GiB used (`~10.5 GiB` dense weights + `~19.8 GiB` 2-hit frequency-aware `b2` VRAM cache + 8-slot streaming ring)
- **CPU / RAM:** AMD Ryzen 9 5900XT (16C / 32T), 62 GiB DDR4 (`--cache-gb 32.0`, `OMP_NUM_THREADS=16`)
- **Storage (2/3 + 1/3 weighted dual-NVMe `io_uring` sharding):** Acer FA300 2 TB (PCIe Gen4, 2/3 of experts) + WD Blue SN550 1 TB (PCIe Gen3, 1/3 of experts) ≈ **6–7 GB/s** combined random read bandwidth

### Recommended Default Configuration

`scripts/run_container.sh` defaults to:

```bash
--scf-margin 0.45   # Full Promethevs FP4-equivalent fidelity (~99.5-99.9% exact FP4 agreement)
--lanes 3           # 3-lane MTP speculative decoding + non-blocking async SCF
--scf-hist-k 1      # Exact FP4 verification of the unsure token (cuts plv1 NVMe I/O ~35-45%)
--cache-gb 32.0     # Keeps 62 GiB host out of swap
OMP_NUM_THREADS=16  # Full 16-core AVX2 plv1 restore parallelism
```

### Runtime Thresholds Explained

- **`--scf-margin`** *(default `0.45`)*: Logit-gap gate (`top1_logit - top2_logit`) on the 2-bit `b2` pass. When the gap is `< scf_margin`, SCF restores the exact FP4 weights (`b2 + plv1`) and verifies the token.
  - `0.45`: Original Promethevs default ($e^{0.45} \approx 1.57\times$ probability ratio); functionally indistinguishable from pure FP4.
  - `0.10`: Checks tight ties ($e^{0.10} \approx 1.11\times$); matched `0.45` 5/5 in multi-subject testing and runs faster on prose/history.
  - `0.05`: Razor-thin tie-breaker only.
  - `0.00`: Pure 2-bit `b2` model with zero FP4 corrections (fastest, but can slip on exact arithmetic).
  - `∞` (`999.0`): Forces 100% exact FP4 on every token (`~0.17 tok/s` on dual NVMe).
- **`--scf-hist-k`** *(default `1` in `run_container.sh`, `2` in CLI)*: Number of trailing tokens (`[pos - k + 1 .. pos]`) re-evaluated in exact FP4 during an SCF check. `1` reads at most 240 `plv1` experts (~2.6 GB) per check vs. ~350–450 (~4.0–5.0 GB) for `2`, cutting per-check NVMe latency by ~15–33%.
- **`--lanes`** *(default `3` in `run_container.sh`)*: Number of speculative MTP lanes. `LANES=3` batches 2–3 tokens per step, saturating dual-NVMe `io_uring` queue depth on cold prompts (+37–75% faster cold decode), while `LANES=1` peaks higher on fully VRAM-warm repeated prompts.

### Measured Speed & Precision

#### 1. `scf_margin` Cutoff Sweep (`LANES=3`, `SCF_HIST_K=1`, `CACHE_GB=32.0`, 48 tokens)

| `scf_margin` | Math (`17*24+13`) | Math Exact vs `0.45` | Coding (`is_prime`) | Coding Exact vs `0.45` | Notes |
|---:|---:|:---:|---:|:---:|---|
| `0.00` *(2-bit only)* | 3.6–6.18 tok/s *(warm)* | No *(arithmetic slip)* | 1.78–2.57 tok/s | Valid alt | Pure 2-bit `b2`; no FP4 checks |
| `0.05` | **3.26 tok/s** (`ov=0`) | No *(correct: `421`)* | **1.69 tok/s** (`ov=0`) | **100% Exact** | Light tie-breaker only |
| `0.10` | 1.59 tok/s (`ov=2`) | **100% Exact** | 1.64 tok/s (`ov=0`) | **100% Exact** | Matched `0.45` 5/5 across subjects |
| `0.20` | 1.58 tok/s (`ov=2`) | **100% Exact** | 1.57 tok/s (`ov=0`) | **100% Exact** | Identical output to `0.45` |
| `0.30` | 1.58 tok/s (`ov=2`) | **100% Exact** | 1.54 tok/s (`ov=0`) | **100% Exact** | Identical output to `0.45` |
| **`0.45` *(default)*** | **1.58 tok/s** (`ov=2`) | **Ref (`408+13=421`)** | **1.54 tok/s** (`ov=0`) | **Ref** | Full Promethevs FP4-equivalent fidelity |
| `999.0` *(100% FP4)* | ~0.17 tok/s | — | ~0.17 tok/s | — | Every token restored from NVMe `plv1` |

#### 2. Multi-Lane MTP Comparison (`CACHE_GB=32.0`, `OMP_NUM_THREADS=16`, nonzero SCF)

| Benchmark | `LANES=1` | `LANES=2` | `LANES=3` |
|---|---:|---:|---:|
| **Science COLD `0.45`** (48 tok) | 0.99 tok/s | 1.17 tok/s | **1.36 tok/s** |
| **Science WARM `0.45`** (48 tok) | **3.06 tok/s** | 1.47 tok/s | 1.34 tok/s |
| **History COLD `0.10`** (48 tok) | 1.43 tok/s | **2.50 tok/s** | 2.46 tok/s |
| **History WARM `0.10`** (48 tok) | 2.05 tok/s | 1.91 tok/s | **2.48 tok/s** |
| **Science WARM `0.00`** *(2-bit ref)* | **6.18 tok/s** *(up to 20.9 tok/s on 16-tok VRAM-resident)* | 4.31 tok/s | 3.96 tok/s |

#### 3. `scf_hist_k` Comparison (`LANES=3`, `scf_margin=0.45`, COLD)

| Prompt | `scf_hist_k = 2` | `scf_hist_k = 1` | Notes |
|---|---:|---:|---|
| **Math** (`17 * 24 + 13`) | 1.15 tok/s (`41.9s`) | **1.53 tok/s** (`31.3s`) | **+33%** faster; identical arithmetic (`408`) |
| **Science** (*"Why is the sky blue?"*) | 1.21 tok/s (`39.6s`) | **1.28 tok/s** (`37.4s`) | **+6%** faster; clean `</think>` |
| **History** (Apollo 11) | **2.12 tok/s** (`ov=0`, 48 tok) | 1.33 tok/s (`ov=2`, 36 tok) | Both right (`1969; Neil Armstrong.`) |

#### 4. Prefill Latency (`--prompt-exact` FP4 prefill, dual NVMe)

| Scenario | Prompt Length | Prefill Time | Effective Rate | Notes |
|---|---:|---:|---:|---|
| **Cold short prompt** (e.g. Science / History / Math) | ~20–30 tok | `9.0–13.0s` | **~2–3 tok/s** | Restores `plv1` from NVMe for prompt tokens |
| **Warm prefix-cache hit** (multi-turn / shared prefix) | ~20–30 tok | `0.15–0.30s` | **~100+ tok/s** | Reuses cached KV + `comp_kv` state |
| **Very long prompt** (e.g. Open WebUI w/ tools) | ~4,000+ tok | `60–90s+` | — | Touches most of the 160 GiB `plv1` store; use `--no-prompt-exact` to prefill in 2-bit `b2` |

### Hardware Bottleneck Summary

Each token touches `240 × 11.48 MB = 2.75 GB` of `b2` weights, and each SCF check reads `2.6–5.0 GB` of `plv1` patch planes from NVMe. On this dual-NVMe setup (~6–7 GB/s combined random read), cold decode at `~2.45 tok/s` operates at ~95% of NVMe bandwidth, and sustained `scf_margin=0.45` decode (`1.3–3.1 tok/s`) is bounded primarily by NVMe read throughput and 62 GiB host RAM capacity.

## Credits & License

- Binary store formats (`b2v1`, `plv1`) and Compress-then-Correct architectural inspiration are based on [Magnvs7/Promethevs](https://github.com/Magnvs7/Promethevs) (Copyright (c) 2026 Ryan Flavell, MAGNVS Ltd).
- DeepSeek-V4.1 model architecture and tokenizer specifications: Copyright (c) DeepSeek-AI (MIT License).
- See [NOTICE](NOTICE) for full attributions.

This repository is licensed under the [MIT License](LICENSE).
