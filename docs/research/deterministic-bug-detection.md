# Deterministic Bug Detection Research Report for `keisanpp`

## 1. Executive Summary & Current Baseline Audit

`keisanpp` already has a strong deterministic foundation, with specific blind spots identified in the current repository configuration:

- **Pre-commit (`.githooks/pre-commit`)**:
  - Gate 1 (`:61-70`): Merge conflict markers.
  - Gate 2 (`:90-118`): Incremental Ninja ASan+UBSan+LSan (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1`) on tests + 5 examples.
  - Gate 3 (`:121-143`): Clang `-fsanitize=implicit-conversion,bounds` on tests.
  - Gate 4 (`:145-169`): Clang TSan (`-fsanitize=thread -O1 -g`) on `examples/` **only** (`-DKEISAN_BUILD_TESTS=OFF`) with `TSAN_OPTIONS=ignore_noninstrumented_modules=1`. Unit tests are skipped under TSan because `tests/test_harness.hpp:101-183` overrides global `operator new`/`delete` and `ZeroMallocGuard` (`:38-59`) uses `memory_order_relaxed` atomics (`:78-87`).
  - Gate 5 (`:172-199`): 5 macro-matrix test targets (`STRICT_ZERO_MALLOC`, `NO_EXCEPTIONS`, `NO_CHECKS`, `NO_INTRINSICS`, `NO_EXCEPTIONS + NO_CHECKS`).
- **CI (`.github/workflows/ci.yml`)**:
  - `matrix-build` (`:10-155`): GCC 16 (C++26/C++20) and Clang (C++26/C++20), including `Linux GCC 16 ASan+UBSan` (`:50-56`) and `Linux GCC 16 TSan` (`:57-64`, which disables OpenMP via `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=TRUE`).
  - `edge-cases-matrix` (`:156-258`): 12 macro-matrix jobs across GCC 16 and Clang.
- **Key Remaining Blind Spots**:
  1. **`KEISAN_RESTRICT` (`__restrict__`) & `KEISAN_PRAGMA_SIMD` (`assume_safety` / `ivdep`)**: `include/keisan/ksimd.hpp:98,104,106` and ~60 pointer parameters across `kcore.hpp`, `kreduce.hpp`, `ktensor.hpp`, `sparse.hpp`. Neither ASan nor UBSan detects `restrict` aliasing violations at runtime.
  2. **Coverage & Oracle Gaps**: No libFuzzer corpus replay, no `llvm-cov` branch coverage gate, `tools/` Eigen oracle (`tools/CMakeLists.txt:63-80`) is not wired into CTest/CI, and AVX-512F (`CMakeLists.txt:57,67-68`) is not exercised on AVX2-only runners.
  3. **Missing Hardening & Sanitizers**: No `-D_GLIBCXX_ASSERTIONS` / `_LIBCPP_HARDENING_MODE_EXTENSIVE`, no `pointer-compare,pointer-subtract`, no `local-bounds`/`nullability`, no `TypeSanitizer` (`-fsanitize=type`), no `MemorySanitizer` (`-fsanitize=memory`), and no `clang-tidy` / static analyzer gate.

---

## 2. Closing the `KEISAN_RESTRICT` (`__restrict__`) & `KEISAN_PRAGMA_SIMD` Blind Spot

### Why Sanitizers Alone Miss This
- **ASan/UBSan** do not track `restrict` / `__restrict__` provenance or `ivdep`/`assume_safety` loop-dependence contracts.
- **TypeSanitizer (`-fsanitize=type`)** only checks **Type-Based Alias Analysis (TBAA)** strict-aliasing rules (accessing an object through an incompatible type), **not** same-type `restrict` pointer overlap ([Clang TypeSanitizer Docs](https://clang.llvm.org/docs/TypeSanitizer.html)).

### Deterministic Mitigations
1. **Debug-Mode Runtime Overlap Assertions on Every `KEISAN_RESTRICT` Kernel**:
   - `keisanpp` already has `detail::memory_ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes)` (`include/keisan/kcore.hpp:1112-1120`) and checks it in public wrappers (`views.hpp:629-630,684-685,1013-1014`, `ktensor.hpp:255-256,530-531`, `sparse.hpp:345-352`).
   - **Gap**: Internal `detail::` kernels (e.g., `detail::matvec_noalias` at `ktensor.hpp:33-36`, `apply_scalar_inplace_ptr` at `kcore.hpp:1518`, `RestrictDst` template paths at `kcore.hpp:1355,1575,1821,2470` and `sparse.hpp:517-518,718-719`) assume non-aliasing without asserting it when `KEISAN_NO_CHECKS` is off.
   - **Fix**: Introduce `KEISAN_ASSERT_NO_ALIAS(p1, bytes1, p2, bytes2)` (active in Debug/sanitizer builds unless `KEISAN_NO_CHECKS` is defined) at the entry of every `detail::` function taking `KEISAN_RESTRICT` pointers, and test both `Restrict=true` and `Restrict=false` instantiations.
2. **Compiler Aliasing Diagnostics**:
   - **`-Wrestrict`** (enabled by `-Wall` in GCC): Warns when `restrict`-qualified parameters or memory-copy intrinsics provably overlap statically ([GCC Warning Options](https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html)).
   - **`-Wstrict-aliasing=3`** (enabled by `-Wall`): Flow-sensitive backend TBAA warning with low false-positive rate ([GCC Warning Options](https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html)).
3. **Differential Compilation Testing (`-O3` vs `-fno-strict-aliasing` vs `-DKEISAN_RESTRICT=`)**:
   - Run the full test + property suite in three modes and compare outputs bit-for-bit (or within ULP tolerance):
     1. `-O3 -fstrict-aliasing` (with `KEISAN_RESTRICT` and `KEISAN_PRAGMA_SIMD` active)
     2. `-O3 -fno-strict-aliasing -DKEISAN_RESTRICT= -DKEISAN_PRAGMA_SIMD=` (aliasing/dependence assumptions disabled)
     3. `-O0` (unoptimized reference)
   - Any divergence between (1) and (2)/(3) deterministically exposes an optimizer miscompilation caused by an invalid `restrict`, `assume_safety`, `ivdep`, or strict-aliasing violation.
4. **Clang `TypeSanitizer` (`-fsanitize=type`, Clang 19+)**:
   - Dynamically tracks TBAA type descriptors at runtime to catch strict-aliasing UB ([Clang TypeSanitizer Docs](https://clang.llvm.org/docs/TypeSanitizer.html)).
   - **Caveats from primary docs**: ~8x shadow memory overhead (8 bytes shadow per 1 byte user memory), ~2–3x CPU slowdown, does not instrument all union/struct-initializer patterns reliably, and misses violations eliminated by earlier optimization passes. Run at `-O1 -g` in CI (not pre-commit).

---

## 3. Closing the Coverage Blind Spot Deterministically

### A. libFuzzer Deterministic Corpus Replay & Continuous Feedback
- **Structure-Aware Fuzzing**: Use LLVM's `FuzzedDataProvider` (`#include <fuzzer/FuzzedDataProvider.h>`) to turn raw fuzz bytes into valid/edge-case `keisan` inputs: vector/matrix dimensions, strides, CSR `row_ptr`/`col_idx` topologies, `NaN`/`Inf`/denormals, and aliasing configurations ([LLVM libFuzzer Docs](https://llvm.org/docs/LibFuzzer.html)).
- **Deterministic Replay in Pre-Commit / CI (`-runs=1`)**: Passing a committed corpus directory to a libFuzzer binary with `-runs=1` executes every seed once without mutation—making it a 100% deterministic, sub-second regression suite ([LLVM libFuzzer Docs](https://llvm.org/docs/LibFuzzer.html)).
  ```bash
  ./fuzz_keisan_sparse tests/fuzz_corpus/sparse/ -runs=1
  ```
- **Continuous CI Fuzzing + Corpus Minimization (`-merge=1`)**: Nightly/scheduled CI runs fuzzers with `-max_total_time=300` under ASan+UBSan, then minimizes new coverage-expanding inputs back into the committed corpus:
  ```bash
  ./fuzz_keisan_sparse -merge=1 minimized_corpus/ old_corpus/ new_findings/
  ```

### B. Property-Based & Differential Oracle Testing
Extend `tests/property_test.cpp` and `tools/CMakeLists.txt` (`keisan_eigen_compare`):
1. **SIMD vs Scalar Differential Oracle**: Compare `KEISAN_NO_INTRINSICS` scalar execution against AVX2 (`-mavx2 -mfma`) and AVX-512F (`-mavx512f -mfma`) on identical seeded inputs (`tests/property_test.cpp:19-20`).
2. **AVX-512F Emulation in CI**: Runners without AVX-512F hardware can execute `KEISAN_ENABLE_AVX512=ON` binaries deterministically via `qemu-x86_64 -cpu Skylake-Server` or Intel SDE.
3. **In-Place vs Out-of-Place Invariant**: Assert `op(a, out)` == `op_inplace(a)` across all kernels and prime/odd lengths (`kPrimeOddLengths` in `property_test.cpp:20`).
4. **Eigen3 Oracle in CI**: Wire `tools/` (`tools/CMakeLists.txt:63-80`, `test_kcore.cpp`, `test_kreduce.cpp`, `test_ktensor.cpp`, `test_views.cpp`, `test_sparse.cpp`) into CI as a mandatory CTest job.

### C. Source-Based Branch Coverage Gating (`llvm-cov`)
Compile with Clang source-based coverage ([Clang Source-based Code Coverage](https://clang.llvm.org/docs/SourceBasedCodeCoverage.html), [llvm-cov Docs](https://llvm.org/docs/CommandGuide/llvm-cov.html)):
```bash
clang++ -fprofile-instr-generate -fcoverage-mapping -O0 -g ...
LLVM_PROFILE_FILE="keisan-%p.profraw" ctest --output-on-failure
llvm-profdata merge -sparse keisan-*.profraw -o keisan.profdata
llvm-cov report ./vector_math_test -instr-profile=keisan.profdata --ignore-filename-regex='tests/.*'
llvm-cov show ./vector_math_test -instr-profile=keisan.profdata --show-branches=count include/keisan/
llvm-cov export ./vector_math_test -instr-profile=keisan.profdata -format=lcov > coverage.lcov
```
Gate CI on minimum **branch coverage** (`--show-branches=count` tracks both `True` and `False` evaluations of every sub-expression) on `include/keisan/*.hpp`.

---

## 4. Static Analysis & Compiler-Level Hardening

### A. Static Analyzers & Linters
| Tool | Role & Configuration | Primary Source & Caveats |
| :--- | :--- | :--- |
| **`clang-tidy`** | `Checks: 'bugprone-*,clang-analyzer-*,cppcoreguidelines-*,cert-*,concurrency-*'` via `.clang-tidy` + `CMAKE_EXPORT_COMPILE_COMMANDS=ON`. | [Clang-Tidy Docs](https://clang.llvm.org/extra/clang-tidy/). |
| **`clang-tidy-diff.py`** | Filter diagnostics to staged/changed lines only (`git diff -U0 --cached \| clang-tidy-diff.py -p1`). Note: still parses the full TU, only filters output. | [clang-tidy-diff.py](https://clang.llvm.org/extra/clang-tidy/#clang-tidy-diff). |
| **Clang Static Analyzer** | `scan-build cmake --build build` or `clang++ --analyze --analyzer-output=sarif` for path-sensitive symbolic execution. | [Clang Static Analyzer](https://clang-analyzer.llvm.org/scan-build.html). |
| **GCC `-fanalyzer`** | Experimental/non-blocking CI job on GCC 16. GCC 10–15 `-fanalyzer` targets C only; GCC 16 adds foundational C++ control-flow/exception support, but heavy C++ templates/STL can still hit `-Wanalyzer-too-complex` state-space throttling. | [GCC Static Analyzer](https://gcc.gnu.org/onlinedocs/gcc/Static-Analyzer-Options.html), [GCC Analyzer Wiki](https://gcc.gnu.org/wiki/DavidMalcolm/StaticAnalyzer). |

### B. Hardened Standard Libraries
- **`libstdc++` (`-D_GLIBCXX_ASSERTIONS`)**: Enables $O(1)$ bounds/range/null assertions (`std::vector::operator[]`, `std::span`, etc.). **ABI-compatible** with unhardened TUs and preserves Big-O complexity ([libstdc++ Using Macros](https://gcc.gnu.org/onlinedocs/libstdc++/manual/using_macros.html)). Safe for both pre-commit and release-like CI.
- **`libc++` (`-D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE`)**: Enables `valid-element-access`, `valid-input-range`, `non-null`, `non-overlapping-ranges`, `valid-deallocation`, `pedantic` checks using `__builtin_trap()` ([libc++ Hardening](https://libcxx.llvm.org/Hardening.html)). Must be defined consistently across all TUs to avoid ODR violations.

### C. Additional Sanitizers
1. **ASan Pointer Comparison & Subtraction**:
   `-fsanitize=address,pointer-compare,pointer-subtract` with `ASAN_OPTIONS=detect_leaks=1:detect_invalid_pointer_pairs=2`. Note: `pointer-compare` and `pointer-subtract` are **ASan** options (require `-fsanitize=address`), not UBSan ([Clang AddressSanitizer Docs](https://clang.llvm.org/docs/AddressSanitizer.html)).
2. **UBSan Extended Checks (excluded from `-fsanitize=undefined`)**:
   `-fsanitize=undefined,implicit-conversion,bounds,local-bounds,nullability` (`local-bounds` and `implicit-conversion` are explicitly omitted from `-fsanitize=undefined`; [Clang UBSan Docs](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html)).
3. **MemorySanitizer (`-fsanitize=memory`)**:
   Detects uninitialized reads (`-fsanitize=memory -fsanitize-memory-track-origins=2 -O2 -g`). **Requirement**: *All* linked code—including `libc++` and `libc++abi`—must be instrumented with MSan ([Clang MemorySanitizer Docs](https://clang.llvm.org/docs/MemorySanitizer.html)). Run in a dedicated CI container with MSan-instrumented `libc++`.
4. **ThreadSanitizer (`-fsanitize=thread`) + OpenMP (Archer/OMPT)**:
   - **Why `ci.yml:64` currently disables OpenMP**: Standard TSan flags OpenMP barriers/tasks as false-positive races unless linked against LLVM `libomp` with OMPT/Archer support ([LLVM/OpenMP Archer Docs](https://openmp.llvm.org/docs/SupportAndFAQ.html)).
   - **Fix**: Use Clang + `libomp` (`TSAN_OPTIONS=ignore_noninstrumented_modules=1`, `ARCHER_OPTIONS=flush_shadow=1`) instead of disabling OpenMP, and guard `tests/test_harness.hpp:101-183` (global `operator new`/`delete` overrides) with `#if !defined(__has_feature) || !__has_feature(thread_sanitizer)` (or equivalent `__SANITIZE_THREAD__`) so **unit tests** (not just `examples/`) run under TSan.

---

## 5. Two-Tier Architecture: Fast Pre-Commit (<10s) vs Deep CI + Agent Notification

| Tier | Trigger & Budget | Checks Included | Failure Contract |
| :--- | :--- | :--- | :--- |
| **Tier 1: Pre-Commit** (`.githooks/pre-commit`) | `git commit` on staged C++/CMake files (**<10s** via incremental Ninja cache in `.git/keisan-precommit-cache`) | 1. Conflict markers<br>2. ASan+UBSan+LSan + `pointer-compare,pointer-subtract` (`detect_invalid_pointer_pairs=2`) + `_GLIBCXX_ASSERTIONS` + `KEISAN_DEBUG_ALIAS_CHECKS`<br>3. Clang `implicit-conversion,bounds,local-bounds`<br>4. Clang TSan (OpenMP Archer) on examples + TSan-safe unit tests<br>5. libFuzzer deterministic corpus replay (`-runs=1`)<br>6. `clang-tidy-diff.py` on staged diff (`bugprone-*,clang-analyzer-*,concurrency-*`)<br>7. Core 5 macro-matrix targets | Emit `[AGENT_ACTION_REQUIRED]` + exact repro command + `.git/keisan-precommit-last-report.md` (already implemented in `.githooks/pre-commit:22-58`). Never `--no-verify`. |
| **Tier 2: Deep CI / Pre-Push** (`.github/workflows/ci.yml`) | Push / PR / Nightly | 1. Full 12+ macro-matrix (GCC 16 & Clang, C++20 & C++26)<br>2. Differential `-O3` vs `-O3 -fno-strict-aliasing -DKEISAN_RESTRICT= -DKEISAN_PRAGMA_SIMD=` vs `-O0` & `KEISAN_NO_INTRINSICS` vs AVX2 vs AVX-512F (`qemu-x86_64 -cpu Skylake-Server`)<br>3. Eigen3 oracle (`tools/keisan_eigen_compare`)<br>4. Clang `TypeSanitizer` (`-fsanitize=type -O1 -g`)<br>5. Clang `MemorySanitizer` (`-fsanitize=memory -stdlib=libc++`)<br>6. `libc++` `_LIBCPP_HARDENING_MODE_EXTENSIVE`<br>7. Clang Static Analyzer (`scan-build` / SARIF) + full `clang-tidy` + experimental GCC 16 `-fanalyzer`<br>8. `llvm-cov` branch coverage threshold gate<br>9. Nightly libFuzzer (`-max_total_time=300`) + `-merge=1` corpus PR | Fail PR check with SARIF/artifact upload (coverage HTML, minimized fuzz seeds, sanitizer traces). |
