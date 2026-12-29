#!/usr/bin/env python3
"""Enforce global and per-module sticky LLVM coverage ratchets."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "verification/manifest/coverage.yaml"
HEADERS_DIR = ROOT / "include/keisan"
MARKER = "include/keisan/"
VALID_SCOPES = {"file", "branches"}

# Map post-split internal header subdirectories onto their public umbrella header.
SUBDIR_TO_UMBRELLA = {
    "config": "include/keisan/ksimd.hpp",
    "core": "include/keisan/kcore.hpp",
    "mem": "include/keisan/kmem.hpp",
    "reduce": "include/keisan/kreduce.hpp",
    "simd": "include/keisan/ksimd.hpp",
    "sparse": "include/keisan/sparse.hpp",
    "tensor": "include/keisan/ktensor.hpp",
    "views": "include/keisan/views.hpp",
}
# Subdirectories whose umbrella headers are currently file-excluded pending §3.3 coverage baselines.
EXCLUDED_SUBDIRS = {"gemm", "matrix_free"}


def fail(msg: str) -> None:
    raise SystemExit(f"coverage check failed: {msg}")


def normalize_header_path(raw: str) -> str | None:
    normalized = raw.replace("\\", "/")
    idx = normalized.find(MARKER)
    if idx < 0:
        return None
    rel = normalized[idx:]
    if not rel.endswith(".hpp"):
        return None
    parts = rel.split("/")
    if len(parts) >= 4:
        subdir = parts[2]
        if subdir in EXCLUDED_SUBDIRS:
            return None
        return SUBDIR_TO_UMBRELLA.get(subdir, rel)
    return rel


def as_nonneg_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        fail(f"{label} must be a non-negative integer, got {value!r}")
    return value


def as_pct(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(f"{label} must be a number in [0, 100], got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 100.0:
        fail(f"{label} must be finite and in [0, 100], got {value!r}")
    return num


def extract_metric(summary: dict[str, Any], key: str, label: str) -> tuple[int, int]:
    metric = summary.get(key)
    if not isinstance(metric, dict):
        fail(f"{label} missing '{key}' summary object")
    count = as_nonneg_int(metric.get("count"), f"{label}.{key}.count")
    covered = as_nonneg_int(metric.get("covered"), f"{label}.{key}.covered")
    if covered > count:
        fail(f"{label}.{key}: covered ({covered}) exceeds count ({count})")
    return covered, count


def pct_of(covered: int, count: int) -> float | None:
    if count == 0:
        return None
    return (100.0 * covered) / count


def format_pct(value: float | None, covered: int, count: int) -> str:
    if value is None:
        return f"n/a ({covered}/{count})"
    return f"{value:6.2f}% ({covered}/{count})"


def load_manifest(manifest_path: pathlib.Path, root: pathlib.Path) -> tuple[
    float, float, dict[str, tuple[float, float | None]], dict[str, dict[str, str]], list[dict[str, str]]
]:
    if not manifest_path.is_file():
        fail(f"manifest not found: {manifest_path}")
    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        fail(f"unable to parse manifest {manifest_path}: {exc}")
    if not isinstance(raw, dict):
        fail("manifest root must be a YAML mapping")

    numeric = raw.get("numeric_coverage")
    if not isinstance(numeric, dict):
        fail("manifest missing 'numeric_coverage' mapping")

    global_floor = numeric.get("global_floor")
    if not isinstance(global_floor, dict):
        fail("numeric_coverage missing 'global_floor' mapping")
    global_line_floor = as_pct(global_floor.get("lines"), "global_floor.lines")
    global_branch_floor = as_pct(global_floor.get("branches"), "global_floor.branches")

    raw_modules = numeric.get("modules")
    if not isinstance(raw_modules, dict) or not raw_modules:
        fail("numeric_coverage.modules must be a non-empty mapping")
    modules: dict[str, tuple[float, float | None]] = {}
    for mod_path, cfg in raw_modules.items():
        if not isinstance(mod_path, str):
            fail(f"numeric_coverage.modules key must be a string, got {mod_path!r}")
        rel = normalize_header_path(mod_path)
        if rel != mod_path:
            fail(f"numeric_coverage.modules key must be normalized 'include/keisan/*.hpp', got {mod_path!r}")
        if not (root / rel).is_file():
            fail(f"numeric_coverage.modules references missing header {rel}")
        if not isinstance(cfg, dict):
            fail(f"numeric_coverage.modules[{rel}] must be a mapping")
        line_floor = as_pct(cfg.get("lines"), f"modules[{rel}].lines")
        raw_branch = cfg.get("branches")
        branch_floor = None if raw_branch is None else as_pct(raw_branch, f"modules[{rel}].branches")
        modules[rel] = (line_floor, branch_floor)

    raw_exclusions = numeric.get("exclusions")
    if raw_exclusions is None or not isinstance(raw_exclusions, list):
        fail("numeric_coverage.exclusions must be a list")
    file_exclusions: dict[str, dict[str, str]] = {}
    branch_exclusions: list[dict[str, str]] = []
    for idx, entry in enumerate(raw_exclusions):
        label = f"numeric_coverage.exclusions[{idx}]"
        if not isinstance(entry, dict):
            fail(f"{label} must be a mapping")
        for req in ("path", "owner", "reason"):
            if not isinstance(entry.get(req), str) or not entry[req].strip():
                fail(f"{label} missing non-empty '{req}'")
        rel = normalize_header_path(entry["path"])
        if rel != entry["path"]:
            fail(f"{label}.path must be normalized 'include/keisan/*.hpp', got {entry['path']!r}")
        if not (root / rel).is_file():
            fail(f"{label}.path does not exist: {rel}")
        scope = entry.get("scope", "file")
        if not isinstance(scope, str) or scope not in VALID_SCOPES:
            fail(f"{label}.scope must be one of {sorted(VALID_SCOPES)}, got {scope!r}")
        record = {
            "path": rel,
            "scope": scope,
            "owner": entry["owner"].strip(),
            "reason": entry["reason"].strip(),
        }
        if scope == "file":
            if rel in file_exclusions:
                fail(f"duplicate file exclusion for {rel}")
            if rel in modules:
                fail(f"{rel} cannot appear in both numeric_coverage.modules and file exclusions")
            file_exclusions[rel] = record
        else:
            if rel not in modules:
                fail(f"branch exclusion for {rel} requires {rel} in numeric_coverage.modules")
            branch_exclusions.append(record)

    return global_line_floor, global_branch_floor, modules, file_exclusions, branch_exclusions


def load_llvm_cov_summary(json_path: pathlib.Path) -> dict[str, tuple[int, int, int, int]]:
    if not json_path.is_file():
        fail(f"coverage JSON not found: {json_path}")
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"unable to parse coverage JSON {json_path}: {exc}")

    if not isinstance(payload, dict):
        fail("coverage JSON root must be an object")
    data = payload.get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        fail("coverage JSON missing non-empty 'data[0]' object")

    files = data[0].get("files")
    if not isinstance(files, list) or not files:
        fail("coverage JSON contains no file entries (empty coverage export)")

    headers: dict[str, tuple[int, int, int, int]] = {}
    for idx, fentry in enumerate(files):
        if not isinstance(fentry, dict):
            fail(f"data[0].files[{idx}] must be an object")
        filename = fentry.get("filename")
        if not isinstance(filename, str) or not filename:
            fail(f"data[0].files[{idx}] missing filename")
        rel = normalize_header_path(filename)
        if rel is None:
            continue
        summary = fentry.get("summary")
        if not isinstance(summary, dict):
            fail(f"data[0].files[{idx}] ({rel}) missing summary object")
        lcov, lcnt = extract_metric(summary, "lines", rel)
        bcov, bcnt = extract_metric(summary, "branches", rel)
        if rel in headers:
            prev_lc, prev_ln, prev_bc, prev_bn = headers[rel]
            headers[rel] = (prev_lc + lcov, prev_ln + lcnt, prev_bc + bcov, prev_bn + bcnt)
        else:
            headers[rel] = (lcov, lcnt, bcov, bcnt)

    if not headers:
        fail("coverage JSON contains no include/keisan/*.hpp entries")
    return headers


def check_coverage(
    json_path: pathlib.Path,
    manifest_path: pathlib.Path,
    root: pathlib.Path = ROOT,
) -> int:
    (
        global_line_floor,
        global_branch_floor,
        modules,
        file_exclusions,
        branch_exclusions,
    ) = load_manifest(manifest_path, root)
    measured = load_llvm_cov_summary(json_path)

    headers_dir = root / HEADERS_DIR.relative_to(ROOT)
    disk_headers = sorted(
        f"include/keisan/{p.name}" for p in headers_dir.glob("*.hpp") if p.is_file()
    )
    if not disk_headers:
        fail(f"no public headers found under {headers_dir}")

    unlisted_disk = sorted(
        h for h in disk_headers if h not in modules and h not in file_exclusions
    )
    if unlisted_disk:
        fail(
            "public headers missing from numeric_coverage.modules or file exclusions: "
            + ", ".join(unlisted_disk)
        )

    unlisted_export = sorted(
        h for h in measured if h not in modules and h not in file_exclusions
    )
    if unlisted_export:
        fail(
            "exported headers missing from numeric_coverage.modules or file exclusions: "
            + ", ".join(unlisted_export)
        )

    failures: list[str] = []
    rows: list[tuple[str, str, str, str, str, str]] = []
    total_lcov = 0
    total_lcnt = 0
    total_bcov = 0
    total_bcnt = 0

    for rel in disk_headers:
        if rel in file_exclusions:
            excl = file_exclusions[rel]
            lc, ln, bc, bn = measured.get(rel, (0, 0, 0, 0))
            if ln > 0:
                failures.append(
                    f"{rel}: file-excluded header has {ln} executable lines; remove exclusion or add baseline"
                )
                status = "FAIL"
            else:
                status = f"EXCLUDED ({excl['owner']})"
            rows.append((rel, format_pct(pct_of(lc, ln), lc, ln), "-", format_pct(pct_of(bc, bn), bc, bn), "-", status))
            continue

        line_floor, branch_floor = modules[rel]
        if rel not in measured:
            failures.append(f"{rel}: missing from coverage JSON export")
            rows.append((rel, "missing", f"{line_floor:.1f}%", "missing", "-" if branch_floor is None else f"{branch_floor:.1f}%", "FAIL"))
            continue

        lc, ln, bc, bn = measured[rel]
        total_lcov += lc
        total_lcnt += ln
        total_bcov += bc
        total_bcnt += bn

        lpct = pct_of(lc, ln)
        bpct = pct_of(bc, bn)
        mod_ok = True

        if lpct is None:
            failures.append(f"{rel}: 0 executable lines (add a reviewed file exclusion if intentional)")
            mod_ok = False
        elif lpct + 1e-9 < line_floor:
            failures.append(f"{rel}: line coverage {lpct:.2f}% dropped below sticky baseline {line_floor:.1f}%")
            mod_ok = False

        if branch_floor is not None:
            if bpct is None:
                failures.append(f"{rel}: 0 executable branches but branch baseline is {branch_floor:.1f}%")
                mod_ok = False
            elif bpct + 1e-9 < branch_floor:
                failures.append(f"{rel}: branch coverage {bpct:.2f}% dropped below sticky baseline {branch_floor:.1f}%")
                mod_ok = False
        elif bn > 0:
            failures.append(f"{rel}: {bn} executable branches present but manifest has no branch baseline")
            mod_ok = False

        rows.append((
            rel,
            format_pct(lpct, lc, ln),
            f"{line_floor:5.1f}%",
            format_pct(bpct, bc, bn),
            "  n/a" if branch_floor is None else f"{branch_floor:5.1f}%",
            "PASS" if mod_ok else "FAIL",
        ))

    if total_lcnt == 0:
        failures.append("global line count is 0 (empty or uninstrumented coverage run)")
    if total_bcnt == 0:
        failures.append("global branch count is 0 (missing -fcoverage-mapping or empty run)")

    global_lpct = pct_of(total_lcov, total_lcnt)
    global_bpct = pct_of(total_bcov, total_bcnt)
    global_ok = True
    if global_lpct is not None and global_lpct + 1e-9 < global_line_floor:
        failures.append(
            f"GLOBAL: line coverage {global_lpct:.2f}% is below global floor {global_line_floor:.1f}%"
        )
        global_ok = False
    if global_bpct is not None and global_bpct + 1e-9 < global_branch_floor:
        failures.append(
            f"GLOBAL: branch coverage {global_bpct:.2f}% is below global floor {global_branch_floor:.1f}%"
        )
        global_ok = False
    if global_lpct is None or global_bpct is None:
        global_ok = False

    col_w = max(len(r[0]) for r in rows + [("GLOBAL", "", "", "", "", "")])
    header = (
        f"{'Module':<{col_w}}  {'Lines':>19}  {'Floor':>6}  "
        f"{'Branches':>19}  {'Floor':>6}  Status"
    )
    print(header)
    print("-" * len(header))
    for mod, lstr, lfl, bstr, bfl, st in rows:
        print(f"{mod:<{col_w}}  {lstr:>19}  {lfl:>6}  {bstr:>19}  {bfl:>6}  {st}")
    print("-" * len(header))
    print(
        f"{'GLOBAL':<{col_w}}  {format_pct(global_lpct, total_lcov, total_lcnt):>19}  "
        f"{global_line_floor:5.1f}%  {format_pct(global_bpct, total_bcov, total_bcnt):>19}  "
        f"{global_branch_floor:5.1f}%  {'PASS' if global_ok else 'FAIL'}"
    )

    if branch_exclusions:
        print("\nReviewed branch exclusions (headers remain baseline-enforced):")
        for ex in branch_exclusions:
            print(f"  - {ex['path']} ({ex['owner']}): {ex['reason']}")

    if failures:
        print("\nCoverage ratchet failures:", file=sys.stderr)
        for msg in failures:
            print(f"  ERROR: {msg}", file=sys.stderr)
        return 1

    print("\nOK: global and per-module sticky coverage baselines satisfied.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "coverage_json",
        type=pathlib.Path,
        help="Path to `llvm-cov export --summary-only` JSON output",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to coverage manifest YAML (default: {DEFAULT_MANIFEST.relative_to(ROOT)})",
    )
    args = parser.parse_args()
    raise SystemExit(check_coverage(args.coverage_json, args.manifest))


if __name__ == "__main__":
    main()
