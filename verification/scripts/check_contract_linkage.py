#!/usr/bin/env python3
"""Validate GoogleTest JSON output against the behavioral contract manifest."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONTRACTS_PATH = ROOT / "verification/manifest/contracts.yaml"
MIGRATION_PATH = ROOT / "verification/manifest/migration-status.yaml"

GATE_ORDER = ["fast", "full", "nightly", "release"]


def fail(msg: str) -> None:
    raise SystemExit(f"contract linkage failed: {msg}")


def prop_of(test: dict, key: str) -> str | None:
    raw = test.get(key)
    if isinstance(raw, str):
        return raw
    for prop in test.get("properties") or []:
        if isinstance(prop, dict) and prop.get("name") == key:
            return str(prop.get("value", ""))
    return None


def build_mode_of(test: dict) -> str:
    return (prop_of(test, "build_mode") or "default").strip()


def contract_ids_of(test: dict) -> list[str]:
    raw = test.get("contract_ids")
    values = [raw] if isinstance(raw, str) else []
    for prop in test.get("properties") or []:
        if isinstance(prop, dict) and prop.get("name") == "contract_ids":
            values.append(str(prop.get("value", "")))
    ids: list[str] = []
    for value in values:
        for part in value.split(","):
            ident = part.strip()
            if not ident:
                fail(f"empty contract id in test {test.get('classname')}.{test.get('name')}")
            ids.append(ident)
    return ids


def iter_tests(path: pathlib.Path):
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        fail(f"{path}: invalid JSON ({exc})")
    suites = data.get("testsuites")
    if not isinstance(suites, list):
        fail(f"{path}: missing testsuites array")
    for suite in suites:
        for test in suite.get("testsuite") or []:
            suite_name = test.get("classname") or suite.get("name") or ""
            yield path, suite_name, test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", required=True, choices=GATE_ORDER)
    parser.add_argument(
        "--require-modes",
        default="",
        help="Comma-separated build_mode values that must execute mode-specific contracts "
             "(e.g. default,no_checks,no_exceptions).",
    )
    parser.add_argument("json", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    required_modes = {m.strip() for m in args.require_modes.split(",") if m.strip()}

    contracts_doc = yaml.safe_load(CONTRACTS_PATH.read_text())
    migration_doc = yaml.safe_load(MIGRATION_PATH.read_text())
    contracts = {c["id"]: c for c in contracts_doc.get("contracts") or []}
    infrastructure = set(contracts_doc.get("infrastructure_tests") or [])

    # A contract whose mapped legacy cases are still pending keeps legacy
    # coverage until Phase 4; once every case is ported/retired GoogleTest must
    # cover it. The release gate never accepts legacy coverage.
    legacy_pending: set[str] = set()
    for legacy in migration_doc.get("legacy_files") or []:
        for case in legacy.get("cases") or []:
            if case.get("status") == "pending":
                legacy_pending.update(case.get("target_contract_ids") or [])

    executed: set[str] = set()
    executed_modes: dict[str, set[str]] = {}
    errors: list[str] = []
    test_count = 0
    valid_modes = {"default", "no_checks", "no_exceptions"}
    unknown_modes = sorted(required_modes - valid_modes)
    if unknown_modes:
        fail(f"unknown --require-modes value(s): {', '.join(unknown_modes)}")

    saw_default_mode = False
    for path in args.json:
        if not path.is_file():
            fail(f"missing JSON report {path}")
        for source, suite_name, test in iter_tests(path):
            test_count += 1
            name = f"{suite_name}.{test.get('name', '')}"
            ids = contract_ids_of(test)
            mode = build_mode_of(test)
            ran = (
                test.get("status") == "RUN"
                and test.get("result") == "COMPLETED"
                and not test.get("failures")
                and not test.get("skipped")
            )
            if not ids:
                if name not in infrastructure:
                    errors.append(f"{name} ({source}) has no KEISAN_CONTRACT id")
                continue
            if ran and mode == "default":
                saw_default_mode = True
            for ident in ids:
                if ident not in contracts:
                    errors.append(f"{name} ({source}) references unknown contract {ident}")
                elif ran:
                    executed.add(ident)
                    executed_modes.setdefault(ident, set()).add(mode)

    if "default" in required_modes and not saw_default_mode:
        errors.append("no executed contract tests found in required build_mode default")

    mode_contract_map = {
        "api.config.no_checks": "no_checks",
        "api.config.no_exceptions": "no_exceptions",
    }
    for req_mode in sorted(required_modes):
        for cid, target_mode in mode_contract_map.items():
            if req_mode == target_mode:
                modes_seen = executed_modes.get(cid, set())
                if not any(target_mode in m.split("+") for m in modes_seen):
                    errors.append(
                        f"contract {cid} did not execute in required build_mode {target_mode} "
                        f"(saw: {sorted(modes_seen) or ['none']})"
                    )

    gate_index = GATE_ORDER.index(args.gate)
    required = {
        cid
        for cid, contract in contracts.items()
        if GATE_ORDER.index(contract["required_gate"]) <= gate_index
        and (args.gate == "release" or cid not in legacy_pending)
    }
    for cid in sorted(required - executed):
        errors.append(f"contract {cid} has no executed GoogleTest in gate {args.gate}")

    if errors:
        fail("\n  - ".join([""] + sorted(errors)))
    print(
        f"OK: {test_count} tests, {len(executed)} contracts executed, "
        f"{len(required)} required in gate {args.gate}"
    )


if __name__ == "__main__":
    main()
