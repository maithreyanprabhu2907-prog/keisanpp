#!/usr/bin/env python3
"""Fail if public headers declare symbols or macros missing from api.yaml."""
from __future__ import annotations

import pathlib
import posixpath
import re
import subprocess

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
API_PATH = ROOT / "verification/manifest/api.yaml"
HEADERS_DIR = ROOT / "include/keisan"

SUBDIR_TO_UMBRELLA = {
    "config": "include/keisan/ksimd.hpp",
    "simd": "include/keisan/ksimd.hpp",
    "mem": "include/keisan/kmem.hpp",
    "core": "include/keisan/kcore.hpp",
    "reduce": "include/keisan/kreduce.hpp",
    "gemm": "include/keisan/gemm.hpp",
    "tensor": "include/keisan/ktensor.hpp",
    "views": "include/keisan/views.hpp",
    "matrix_free": "include/keisan/matrix_free.hpp",
    "sparse": "include/keisan/sparse.hpp",
}
FILE_TO_UMBRELLA = {
    "include/keisan/simd/complex.hpp": "include/keisan/kcore.hpp",
}


def canonical_umbrella(header_rel: str) -> str:
    norm = posixpath.normpath(header_rel.replace("\\", "/"))
    if norm in FILE_TO_UMBRELLA:
        return FILE_TO_UMBRELLA[norm]
    if norm.startswith("include/keisan/"):
        rest = norm[len("include/keisan/"):]
        parts = rest.split("/")
        if len(parts) > 1 and parts[0] in SUBDIR_TO_UMBRELLA:
            return SUBDIR_TO_UMBRELLA[parts[0]]
    return norm

SYMBOL_KINDS = {
    "FunctionTemplateDecl", "FunctionDecl", "ClassTemplateDecl", "CXXRecordDecl",
    "EnumDecl", "ConceptDecl", "TypeAliasTemplateDecl", "TypeAliasDecl",
    "VarTemplateDecl", "VarDecl",
}
NODE_MODIFIERS = {
    "referenced", "used", "hidden", "constexpr", "inline", "implicit-inline",
    "extern", "static", "virtual", "explicit", "definition", "class", "struct",
    "union", "enum", "nested", "external-linkage", "internal-linkage", "implicit",
    "constinit", "dllexport", "dllimport", "template", "final",
}


def fail(msg: str) -> None:
    raise SystemExit(f"api inventory check failed: {msg}")


def declaration_name(content: str) -> str | None:
    rest = re.sub(r"\s*<[^>]*>", "", content, count=1)
    tokens = rest.split()
    i = 1
    while i < len(tokens):
        token = tokens[i]
        if token.startswith(("0x", "line:", "col:")) or token in NODE_MODIFIERS or token in {"prev", "parent"}:
            i += 1
            continue
        if token.startswith(("'", "[", "<")):
            return None
        if not token.startswith("operator") and "<" in token:
            token = token.split("<", 1)[0]
        return token
    return None


def public_symbols(ast_text: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    stack: list[tuple[str, list[str] | None]] = []
    block_header = ""
    public_headers = {
        p.relative_to(ROOT).as_posix() for p in HEADERS_DIR.glob("*.hpp")
    }

    for line in ast_text.splitlines():
        if line.startswith("Dumping "):
            stack = []
            continue
        if line.startswith("NamespaceDecl "):
            match = re.search(r"<([^:>]+\.hpp):", line)
            block_header = match.group(1).replace("\\", "/") if match else ""
            marker = "include/keisan/"
            marker_idx = block_header.find(marker)
            if marker_idx >= 0:
                block_header = canonical_umbrella(block_header[marker_idx:])
            stack = [("NamespaceDecl", ["keisan"])]
            continue
        match = re.match(r"^(?:\| |  )*(?:\|-|`-)(.*)$", line)
        if not match:
            continue
        marker = min(
            i for i in (line.find("|-"), line.find("`-")) if i >= 0
        )
        depth = len(line[:marker]) // 2 + 1
        content = match.group(1)
        kind = content.split(" ", 1)[0]
        name = declaration_name(content)

        if kind == "NamespaceDecl":
            parent = stack[depth - 1] if len(stack) >= depth else None
            parent_ns = parent[1] if parent and parent[0] == "NamespaceDecl" else None
            if (
                parent_ns is not None
                and name
                and not name.startswith(("detail", "math_detail", "__", "(anonymous"))
            ):
                ns_path: list[str] | None = [*parent_ns, name]
            else:
                ns_path = None
            stack = stack[:depth] + [("NamespaceDecl", ns_path)]
            continue

        parent = stack[depth - 1] if len(stack) >= depth else None
        if (
            kind in SYMBOL_KINDS
            and parent
            and parent[0] == "NamespaceDecl"
            and parent[1] is not None
            and name
            and not name.startswith(("<", "__", "(anonymous"))
        ):
            symbol = "::".join([*parent[1], name])
            if block_header in public_headers:
                found.setdefault(symbol, set()).add(block_header)
        stack = stack[:depth] + [(kind, None)]

    return found


def macro_symbols() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    pattern = re.compile(r"^\s*#\s*define\s+(KEISAN_[A-Za-z0-9_]+)")
    for path in sorted(HEADERS_DIR.rglob("*.hpp")):
        rel = canonical_umbrella(path.relative_to(ROOT).as_posix())
        for line in path.read_text().splitlines():
            match = pattern.match(line)
            if match:
                found.setdefault(match.group(1), set()).add(rel)
    return found


def main() -> None:
    api = yaml.safe_load(API_PATH.read_text())
    listed_symbols = {
        s["symbol"]: set(s.get("headers") or []) for s in api.get("symbols") or []
    }
    listed_macros = {m["name"] for m in api.get("public_macros") or []}
    listed_headers = {h["path"] for h in api.get("headers") or []}

    actual_headers = {
        p.relative_to(ROOT).as_posix() for p in HEADERS_DIR.glob("*.hpp")
    }
    if actual_headers - listed_headers:
        fail(f"public headers missing from api.yaml: {sorted(actual_headers - listed_headers)}")

    cmd = [
        "clang++", "-std=c++26", "-I", str(ROOT / "include"), "-fsyntax-only",
        "-Xclang", "-ast-dump", "-Xclang", "-ast-dump-filter=keisan",
        str(ROOT / "include/keisan/keisan.hpp"),
    ]
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if result.returncode != 0:
        fail(f"clang AST scan failed ({result.returncode}): {result.stderr.strip()[:800]}")

    actual_symbols = public_symbols(result.stdout)
    if not actual_symbols:
        fail("clang AST scan produced no public symbols")

    unlisted = sorted(set(actual_symbols) - set(listed_symbols))
    if unlisted:
        fail(f"public declarations missing from api.yaml: {unlisted}")
    misplaced = []
    for symbol, headers in actual_symbols.items():
        if headers - listed_symbols[symbol]:
            misplaced.append(f"{symbol} ({sorted(headers)})")
    if misplaced:
        fail(f"api.yaml symbol headers do not cover scanned declaration: {misplaced}")

    actual_macros = macro_symbols()
    unlisted_macros = sorted(set(actual_macros) - listed_macros)
    if unlisted_macros:
        fail(f"public macros missing from api.yaml: {unlisted_macros}")

    print(
        f"OK: scanned {len(actual_symbols)} public symbols and {len(actual_macros)} public macros "
        f"across {len(actual_headers)} headers"
    )


if __name__ == "__main__":
    main()
