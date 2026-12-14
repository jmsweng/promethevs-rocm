# Milestone 1a plan (b2v1 + optimal 4-level DP requantizer)

- [x] Baseline commit of existing skeleton (CMakeLists, AGENTS, plan docs)
- [ ] src/formats/e2m1_e4m3.hpp — E2M1/GV/GCODE/CGIDX, E4M3+E8M0 decode tables, pow2_ceil_ue8m0, ties_to_even_e2m1_round
- [ ] src/formats/requant_dp.hpp — histogram exact 4-level DP requantizer; requant_block, requant_expert (OpenMP)
- [ ] src/formats/b2_format.hpp — NSUB=1365 rank/unrank tables (padded 2048, alignas(64)), tile code/meta bit layout, 256B trailer HV41B2S1, hash64, canon, encode_matrix/decode_matrix/trailer_of/trailer_ok
- [ ] tests/test_b2_format.cpp — rank/unrank round-trip; 200k random blocks vs brute force + canon round-trip; matrix encode/decode/trailer_ok + corruption detection
- [ ] Build (build-cpu, Release, HIP off) + ctest green
- [ ] Final commit