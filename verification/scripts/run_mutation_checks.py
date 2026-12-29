#!/usr/bin/env python3
"""Run a compact, deterministic Tier-1 header mutation catalog.

Copies only include/ to a temp directory, applies each single-line mutant,
compiles the single paired GoogleTest target against the mutated headers, and
requires the test binary to fail (mutant killed).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Mutant:
    name: str
    header: str
    target: str
    replacement: str
    test_src: str
    gtest_filter: str


MUTANTS: list[Mutant] = [
    Mutant(
        name="strided_span_stride_guard",
        header="include/keisan/mem/strided_span.hpp",
        target='KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: StridedSpan stride must be > 0 when size > 0");',
        replacement="(void)stride_;",
        test_src="tests/contracts/views_kmem_contract_test.cpp",
        gtest_filter="*",
    ),
    Mutant(
        name="soa_batch_view_null_guard",
        header="include/keisan/tensor/batched_soa.hpp",
        target='KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView null data pointer");',
        replacement="(void)data_;",
        test_src="tests/contracts/views_kmem_contract_test.cpp",
        gtest_filter="*",
    ),
    Mutant(
        name="spmv_alias_guard",
        header="include/keisan/sparse/spmv.hpp",
        target='KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: spmv input_vec and output_vec must not alias");',
        replacement="(void)x_bytes;",
        test_src="tests/contracts/sparse_contract_test.cpp",
        gtest_filter="SparseContract.ValidationMetadataIndicesAliasingAndOverflow",
    ),
    Mutant(
        name="csr_row_ptr_base_guard",
        header="include/keisan/sparse/validation.hpp",
        target="if (row_ptr[0] != IndexT{0}) {",
        replacement="if (false) {",
        test_src="tests/contracts/sparse_contract_test.cpp",
        gtest_filter="SparseContract.ValidationMetadataIndicesAliasingAndOverflow",
    ),
    Mutant(
        name="cg_scratch_overflow_guard",
        header="include/keisan/sparse/krylov/cg_gmres.hpp",
        target='return detail::checked_mul_size(3, n, "keisan: cg_scratch_size overflow");',
        replacement="return 3 * n;",
        test_src="tests/contracts/sparse_contract_test.cpp",
        gtest_filter="SparseContract.ValidationMetadataIndicesAliasingAndOverflow",
    ),
    Mutant(
        name="batched_lu_pivot_singularity_guard",
        header="include/keisan/tensor/batched_soa.hpp",
        target="const M is_sing = is_sing_base || inv_ovf;",
        replacement="const M is_sing = is_sing_base;",
        test_src="tests/contracts/tensor_contract_test.cpp",
        gtest_filter="TensorContract.BatchedSoaSingularity",
    ),
    Mutant(
        name="ilu0_stale_pattern_guard",
        header="include/keisan/sparse/preconditioners.hpp",
        target='KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize matrix sparsity pattern does not match analyzed pattern");',
        replacement="(void)a_col_idx;",
        test_src="tests/contracts/sparse_contract_test.cpp",
        gtest_filter="SparseContract.PreconditionerContractsAndStatus",
    ),
    Mutant(
        name="gather_negative_index_guard",
        header="include/keisan/tensor/gather_scatter.hpp",
        target='KEISAN_THROW_OR_ABORT(std::out_of_range, neg_msg);\n                        return false;',
        replacement="(void)neg_msg;",
        test_src="tests/contracts/tensor_contract_test.cpp",
        gtest_filter="TensorContract.GatherScatterReference",
    ),
    Mutant(
        name="workspace_arena_commit_order_guard",
        header="include/keisan/mem/workspace_arena.hpp",
        target="T* ptr = ::new (static_cast<void*>(buffer_ + aligned_offset)) T[count];\n#endif\n            // Commit the bump offset only after element lifetime/construction succeeds.\n            offset_ = plan.next_offset;",
        replacement="offset_ = plan.next_offset;\n            T* ptr = ::new (static_cast<void*>(buffer_ + aligned_offset)) T[count];\n#endif",
        test_src="tests/contracts/views_kmem_contract_ext_test.cpp",
        gtest_filter="ViewsKmemContractExt.ArenaAllocateRollbackOnCtorThrow",
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=pathlib.Path, default=ROOT / "build")
    parser.add_argument("--compiler", default=os.environ.get("CXX", "clang++"))
    args = parser.parse_args()

    gtest_inc = args.build_dir / "_deps/googletest-src/googletest/include"
    lib_dir = args.build_dir / "lib"
    support_lib = args.build_dir / "tests/support/libkeisan_test_support.a"
    support_obj = args.build_dir / "tests/support/CMakeFiles/keisan_test_support.dir/zero_malloc.cpp.o"
    if support_lib.exists():
        support_artifact = support_lib
    elif support_obj.exists():
        support_artifact = support_obj
    else:
        print(f"error: missing build artifact {support_lib} or {support_obj}; build keisan_gtest_targets first", flush=True)
        return 2
    for req in (gtest_inc, lib_dir / "libgtest.a", lib_dir / "libgtest_main.a"):
        if not req.exists():
            print(f"error: missing build artifact {req}; build keisan_gtest_targets first", flush=True)
            return 2

    survivors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="keisan-mutants-") as tmp:
        tmp_path = pathlib.Path(tmp)
        for mutant in MUTANTS:
            inc_copy = tmp_path / mutant.name / "include"
            shutil.copytree(ROOT / "include", inc_copy)
            rel_header = pathlib.Path(mutant.header).relative_to("include")
            header_path = inc_copy / rel_header
            text = header_path.read_text()
            if mutant.target not in text:
                print(f"[ERROR] {mutant.name}: target snippet not found in {mutant.header}")
                return 2
            header_path.write_text(text.replace(mutant.target, mutant.replacement, 1))

            exe = tmp_path / mutant.name / "runner"
            cmd = [
                args.compiler,
                "-std=c++20",
                "-O1",
                f"-I{inc_copy}",
                f"-I{ROOT / 'tests'}",
                f"-isystem{gtest_inc}",
                str(ROOT / mutant.test_src),
                str(support_artifact),
                str(lib_dir / "libgtest_main.a"),
                str(lib_dir / "libgtest.a"),
                "-fopenmp",
                "-pthread",
                "-o",
                str(exe),
            ]
            build = subprocess.run(cmd, capture_output=True, text=True)
            if build.returncode != 0:
                print(f"[ERROR] {mutant.name}: mutant failed to compile:\n{build.stderr}")
                return 2

            run = subprocess.run(
                [str(exe), f"--gtest_filter={mutant.gtest_filter}"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if run.returncode == 0:
                print(f"[SURVIVED] {mutant.name}")
                survivors.append(mutant.name)
            else:
                print(f"[KILLED]   {mutant.name}")

    if survivors:
        print(f"\nmutation check failed: {len(survivors)}/{len(MUTANTS)} survived: {', '.join(survivors)}")
        return 1
    print(f"\nOK: {len(MUTANTS)}/{len(MUTANTS)} Tier-1 mutants killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
