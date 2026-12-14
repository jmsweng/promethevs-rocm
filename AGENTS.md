# Promethevs-ROCm Agent Guidelines

- **Language & Standard:** C++20 (`-std=c++20`), `-O3 -mavx2 -mfma -mbmi2 -mf16c` on x86-64.
- **Zero `llama.cpp` / `ggml` dependency:** Standalone C++20 + HIP/ROCm + AVX2 + Linux `io_uring`.
- **Contract E1 & Bit-Exactness:**
  - FP4 E2M1 half-units `GV[15] = {-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12}`.
  - `b2v1`: 8-row x 32-K tiles = 64 B `[even|odd]` codes + 19 B meta (11-bit lexicographic rank among C(15,4)=1365 + 8 E8M0 scales) = 83 B/tile; 4 KiB-aligned sections + 256 B `HV41B2S1` trailer; 3 sections (`w1`, `w2`, `w3`) per expert record (`11,476,992` B for DeepSeek-V4.1-Flash D=5120, FF=2304).
  - `plv1`: 256 B `HV41PLS1` header + 2-bit field stream (`ntiles * 64` B) + 64 B-aligned `(N/8 + 1) * uint32` chunk table + LSB-first patch stream (4-bit escape nibbles, optional 1-bit `-0` sign bits) + 16 B slack, padded to 4096 B. Must restore exact original FP4 codes (including `-0` nibble `8`) and scales bit-for-bit.
- **Verification Gate:** Before finishing any task, ALWAYS configure, build, and run tests:
  ```bash
  cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DPROMETHEVS_ENABLE_HIP=OFF -DPROMETHEVS_ENABLE_TOKENIZERS_CPP=OFF
  cmake --build build-cpu -j
  ctest --test-dir build-cpu --output-on-failure
  ```
- **Code Quality:** Keep headers clean, self-contained, warning-free (`-Wall -Wextra`), and well-commented. Do not touch running Docker containers.
