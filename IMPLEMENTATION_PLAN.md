# Promethevs-ROCm Implementation Plan

## Goal
Standalone C++20 + HIP/ROCm + AVX2 + Linux `io_uring` implementation of Compress-then-Correct MoE decoding for AMD Radeon AI PRO R9700 (32 GB GDDR6, `gfx1201`) and other ROCm AMD GPUs (`gfx11xx`, `gfx1151`, `gfx90a`, `gfx942`). Targets DeepSeek-V4.1-Flash-1017 first with modular MoE traits for future MoEs.

## Milestones
- **M1 (Current):** CMake/ROCm skeleton, `e2m1_e4m3.hpp`, `requant_dp.hpp`, `b2_format.hpp`, `plane_format.hpp`, `safetensors.hpp`, `gguf_reader.hpp`, `b2pack`, `planepack`, `plane_stats`, `check_hardware.sh`, `test_b2_format`, `test_plane_restore`.
- **M2:** Linux `io_uring` `O_DIRECT` + 3-tier `DC32` expert cache.
- **M3:** HIP/ROCm kernels (`gfx1201` FP8 WMMA, GPU `b2`, GPU FP4 correction, sparse attention, ops) + Contract E1 parity.
- **M4:** Modular MoE traits + DeepSeek-V4.1-Flash model + `tokenizers-cpp`.
- **M5:** 5-lane speculative scheduler + SCF margin/near-tie/overturn corrector + `.hvst` state store.
- **M6:** HTTP server, OpenAI `proxy.py`, and end-to-end R9700 benchmarks.
