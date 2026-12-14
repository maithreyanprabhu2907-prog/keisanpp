# Pin Linux, Compiler, libm, and CPU Release Matrix

**Label:** `wayfinder:grilling` (HITL)  
**Part of:** [formal-assurance-map.md](../formal-assurance-map.md)  
**Blocked by:** None  
**Status:** Closed  
**Assignee:** Resolved

## Question

Which exact Linux distribution/container, `glibc`/`libm` version, Clang and GCC releases, C++ standard library, OpenMP runtime (`libomp` vs `libgomp`), CPU target ISAs (e.g., Skylake-Server AVX-512, Haswell AVX2, ARM64 NEON), and floating-point flags (`-fno-fast-math`, FMA contraction) are in the pinned initial assurance matrix?

## Resolution

- **OS & `glibc`/`libm`:** Arch Linux (`archlinux` pinned by immutable container digest / release snapshot; current baseline `glibc 2.44`, `GCC 16.2.1`, `Clang 23.1.4`).
- **Compilers & Stdlib:** `clang++` (`libstdc++` and `libc++` + `libomp`) is the primary deductively IR-checked compiler (SeaHorn/Alive2/SAW). `g++` (`libstdc++` + `libgomp`) is covered at the **Tested** tier (differential `-O0`/`-O3`/`-fno-strict-aliasing`, Eigen3, MPFR, sanitizers).
- **CPU Target ISAs:** x86-64 scalar (`KEISAN_NO_INTRINSICS`), SSE2, and AVX2+FMA are required runtime-tested targets. AVX-512F and ARM64 NEON are equivalence-checked in LLVM IR and fail closed (marked *Uncovered* at runtime) when hardware execution is unavailable.
- **Floating-Point Mode:** `-fno-fast-math` and `-ffp-contract=off` (no implicit FMA contraction; explicit `OpFma` semantics only), IEEE-754 round-to-nearest-even, and no FTZ/DAZ.
