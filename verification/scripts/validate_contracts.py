#!/usr/bin/env python3
"""Validate the public API and behavioral contract manifests."""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
API_PATH = ROOT / "verification/manifest/api.yaml"
CONTRACTS_PATH = ROOT / "verification/manifest/contracts.yaml"
MIGRATION_PATH = ROOT / "verification/manifest/migration-status.yaml"
BASELINE_PATH = ROOT / "verification/baseline/api-inventory.yaml"

STATUS = {"tested", "precondition_only", "excluded_unsupported", "known_gap"}
SWEEP = {"exhaustive", "boundary", "seeded_property"}
GATES = {"fast", "full", "nightly", "release"}


def fail(msg: str) -> None:
    raise SystemExit(f"manifest validation failed: {msg}")


def validate_known_gap(kind: str, ident: str, entry: dict) -> None:
    gap = entry.get("known_gap")
    if entry.get("status") != "known_gap" and not gap:
        return
    if not isinstance(gap, dict):
        fail(f"{kind} {ident}: known_gap must be a mapping")
    for key in ("owner", "issue", "expiry"):
        if not gap.get(key):
            fail(f"{kind} {ident}: known_gap missing {key}")
    issue = str(gap["issue"])
    if not (issue.startswith("http://") or issue.startswith("https://") or issue.startswith("#")):
        fail(f"{kind} {ident}: known_gap issue must be a URL or #issue reference")
    try:
        expiry = dt.date.fromisoformat(str(gap["expiry"]))
    except ValueError as exc:
        fail(f"{kind} {ident}: known_gap expiry must be YYYY-MM-DD ({exc})")
    if expiry < dt.date.today():
        fail(f"{kind} {ident}: known_gap expired on {expiry}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", action="store_true", help="fail on any active known_gap entry"
    )
    args = parser.parse_args()

    api = yaml.safe_load(API_PATH.read_text())
    contracts = yaml.safe_load(CONTRACTS_PATH.read_text())
    migration = yaml.safe_load(MIGRATION_PATH.read_text())
    baseline = yaml.safe_load(BASELINE_PATH.read_text())

    if api.get("schema_version") != 1 or api.get("kind") != "public-api-manifest":
        fail("api.yaml has unexpected schema_version/kind")
    if api.get("status_vocabulary") != ["tested", "precondition_only", "excluded_unsupported", "known_gap"]:
        fail("api.yaml status_vocabulary mismatch")

    headers = api.get("headers") or []
    header_paths = [h.get("path") for h in headers]
    if len(header_paths) != len(set(header_paths)):
        fail("api.yaml duplicate header paths")
    for h in headers:
        if not h.get("path") or not (ROOT / h["path"]).is_file():
            fail(f"api.yaml missing header file {h.get('path')}")
        if h.get("status") not in STATUS:
            fail(f"api.yaml header {h.get('path')} invalid status")
        if not h.get("owner") or not h.get("evidence"):
            fail(f"api.yaml header {h.get('path')} missing owner/evidence")

    symbols = {}
    for entry in api.get("symbols") or []:
        name = entry.get("symbol")
        if not name or name in symbols:
            fail(f"api.yaml duplicate/invalid symbol {name!r}")
        symbols[name] = entry
        if not entry.get("headers"):
            fail(f"api.yaml symbol {name} has no headers")
        for h in entry["headers"]:
            if h not in header_paths:
                fail(f"api.yaml symbol {name} references unlisted header {h}")
        if entry.get("status") not in STATUS:
            fail(f"api.yaml symbol {name} invalid status")
        if not entry.get("owner"):
            fail(f"api.yaml symbol {name} missing owner")
        if entry.get("status") == "excluded_unsupported" and not entry.get("reason"):
            fail(f"api.yaml symbol {name} excluded_unsupported requires reason")
        if entry.get("status") == "known_gap":
            validate_known_gap("api symbol", name, entry)
        if not entry.get("declarations"):
            fail(f"api.yaml symbol {name} has no declarations")

    macro_names = set()
    for section in ("configuration_macros", "public_macros"):
        for entry in api.get(section) or []:
            name = entry.get("name")
            if not name or name in macro_names:
                fail(f"api.yaml duplicate/invalid macro {name!r}")
            macro_names.add(name)
            if entry.get("status") not in STATUS:
                fail(f"api.yaml macro {name} invalid status")
            if not entry.get("owner"):
                fail(f"api.yaml macro {name} missing owner")
            if entry.get("status") == "excluded_unsupported" and not entry.get("reason"):
                fail(f"api.yaml macro {name} excluded_unsupported requires reason")

    baseline_headers = {h["path"] for h in baseline.get("headers", [])}
    baseline_macros = {m["name"] for m in baseline.get("public_macros", [])}
    baseline_symbols = {s["symbol"] for s in baseline.get("symbols", [])}
    if not baseline_headers <= set(header_paths):
        fail(f"api.yaml missing baseline headers: {sorted(baseline_headers - set(header_paths))}")
    if not baseline_macros <= macro_names:
        fail(f"api.yaml missing baseline macros: {sorted(baseline_macros - macro_names)}")
    if not baseline_symbols <= set(symbols):
        fail(f"api.yaml missing baseline symbols: {sorted(baseline_symbols - set(symbols))}")

    if contracts.get("schema_version") != 1 or contracts.get("kind") != "behavioral-contracts-manifest":
        fail("contracts.yaml has unexpected schema_version/kind")
    mode_vocab = set(contracts.get("supported_modes_vocabulary") or [])
    if not {"default", "no_checks", "no_exceptions", "no_intrinsics", "no_std_simd", "strict_zero_malloc"} <= mode_vocab:
        fail("contracts.yaml supported modes vocabulary incomplete")
    if contracts.get("sweep_mode_vocabulary") != ["exhaustive", "boundary", "seeded_property"]:
        fail("contracts.yaml sweep_mode_vocabulary mismatch")
    if set(contracts.get("gate_tier_vocabulary") or []) != GATES:
        fail("contracts.yaml gate_tier_vocabulary mismatch")
    infrastructure = contracts.get("infrastructure_tests") or []
    if not isinstance(infrastructure, list):
        fail("contracts.yaml infrastructure_tests must be a list")
    if not all(isinstance(n, str) and "." in n for n in infrastructure):
        fail("contracts.yaml infrastructure_tests entries must be Suite.Test names")
    if len(infrastructure) != len(set(infrastructure)):
        fail("contracts.yaml duplicate infrastructure_tests entry")

    migration_case_ids = set()
    migration_contract_ids = set()
    for legacy in migration.get("legacy_files", []):
        for case in legacy.get("cases", []):
            migration_case_ids.add(case["id"])
            migration_contract_ids.update(case.get("target_contract_ids", []))

    contract_ids = set()
    for c in contracts.get("contracts") or []:
        cid = c.get("id")
        if not cid or cid in contract_ids:
            fail(f"contracts.yaml duplicate/invalid id {cid!r}")
        contract_ids.add(cid)
        if not c.get("owner"):
            fail(f"contract {cid} missing owner")
        syms = c.get("symbols") or []
        if not syms:
            fail(f"contract {cid} has no symbols")
        for s in syms:
            if s not in symbols and s not in macro_names:
                fail(f"contract {cid} references unknown symbol/macro {s}")
        if not c.get("validation_semantics"):
            fail(f"contract {cid} missing validation_semantics")
        modes = c.get("supported_modes") or []
        if not modes or not set(modes) <= mode_vocab:
            fail(f"contract {cid} invalid supported_modes")
        if c.get("sweep_mode") not in SWEEP:
            fail(f"contract {cid} invalid sweep_mode")
        if c.get("required_gate") not in GATES:
            fail(f"contract {cid} invalid required_gate")
        if not c.get("test_mapping_expectation"):
            fail(f"contract {cid} missing test_mapping_expectation")
        legacy_tests = c.get("legacy_tests") or []
        if not legacy_tests:
            fail(f"contract {cid} has no legacy_tests")
        for tid in legacy_tests:
            if tid not in migration_case_ids:
                fail(f"contract {cid} references unknown migration case {tid}")
        if c.get("status") not in {"active", "known_gap"}:
            fail(f"contract {cid} invalid status")
        validate_known_gap("contract", cid, c)

    missing = migration_contract_ids - contract_ids
    if missing:
        fail(f"migration-status references contracts absent from contracts.yaml: {sorted(missing)}")
    unused = contract_ids - migration_contract_ids
    if unused:
        fail(f"contracts.yaml has contracts not mapped by migration-status: {sorted(unused)}")

    if args.release:
        active_gaps = []
        for section in ("headers", "symbols", "configuration_macros", "public_macros"):
            for entry in api.get(section) or []:
                if entry.get("status") == "known_gap" or entry.get("known_gap"):
                    active_gaps.append(
                        str(entry.get("symbol") or entry.get("name") or entry.get("path"))
                    )
        for contract in contracts.get("contracts") or []:
            if contract.get("status") == "known_gap" or contract.get("known_gap"):
                active_gaps.append(str(contract.get("id")))
        if active_gaps:
            fail(f"active known_gap blocks release: {sorted(active_gaps)}")

    print(
        f"OK: {len(headers)} headers, {len(symbols)} symbols, {len(macro_names)} macros, "
        f"{len(contract_ids)} contracts, {len(migration_case_ids)} legacy cases"
    )


if __name__ == "__main__":
    main()
