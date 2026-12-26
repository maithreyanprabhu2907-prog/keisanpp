#!/usr/bin/env python3
"""Verify polynomial & rational coefficients in include/keisan/simd/math/*.hpp
directly against 256-bit MPFR (via ctypes, zero extra dependencies).
"""
import ctypes
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MATH_DIR = ROOT / "include" / "keisan" / "simd" / "math"

MPFR_PREC = 256
MPFR_RNDN = 0


class MpfrLib:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libmpfr.so")
        self.lib.mpfr_init2.argtypes = [ctypes.c_void_p, ctypes.c_long]
        self.lib.mpfr_clear.argtypes = [ctypes.c_void_p]
        self.lib.mpfr_set_d.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_int]
        self.lib.mpfr_get_d.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.mpfr_get_d.restype = ctypes.c_double
        for fn in ("exp", "exp2", "expm1", "log", "log2", "log1p", "sin", "cos", "tan", "asin", "atan", "tanh", "erf", "erfc"):
            f = getattr(self.lib, f"mpfr_{fn}")
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self.lib.mpfr_mul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]

    def eval_fn(self, fn: str, x: float) -> float:
        a = (ctypes.c_byte * 64)()
        b = (ctypes.c_byte * 64)()
        self.lib.mpfr_init2(a, MPFR_PREC)
        self.lib.mpfr_init2(b, MPFR_PREC)
        try:
            self.lib.mpfr_set_d(a, x, MPFR_RNDN)
            if fn == "erfcx":
                c = (ctypes.c_byte * 64)()
                self.lib.mpfr_init2(c, MPFR_PREC)
                try:
                    self.lib.mpfr_mul(c, a, a, MPFR_RNDN)
                    self.lib.mpfr_exp(c, c, MPFR_RNDN)
                    self.lib.mpfr_erfc(b, a, MPFR_RNDN)
                    self.lib.mpfr_mul(b, b, c, MPFR_RNDN)
                    return float(self.lib.mpfr_get_d(b, MPFR_RNDN))
                finally:
                    self.lib.mpfr_clear(c)
            getattr(self.lib, f"mpfr_{fn}")(b, a, MPFR_RNDN)
            return float(self.lib.mpfr_get_d(b, MPFR_RNDN))
        finally:
            self.lib.mpfr_clear(a)
            self.lib.mpfr_clear(b)


_ARRAY_RE = re.compile(
    r"(?:inline\s+)?static\s+constexpr\s+(?:float|double)\s+(\w+)\s*\[\d+\]\s*=\s*\{([^}]*)\}|"
    r"inline\s+constexpr\s+(?:float|double)\s+(\w+)\s*\[\d+\]\s*=\s*\{([^}]*)\}",
    re.S,
)
_HEX_RE = re.compile(r"-?0x[0-9a-fA-F.]+p[+-]?\d+")


def parse_arrays(path: pathlib.Path) -> dict[str, list[float]]:
    text = path.read_text(encoding="utf-8")
    out: dict[str, list[float]] = {}
    for m in _ARRAY_RE.finditer(text):
        name = m.group(1) or m.group(3)
        body = m.group(2) or m.group(4)
        vals = [float.fromhex(h) for h in _HEX_RE.findall(body)]
        if vals:
            out[name] = vals
    return out


def horner(x: float, c: list[float]) -> float:
    acc = c[-1]
    for v in reversed(c[:-1]):
        acc = acc * x + v
    return acc


def main() -> int:
    mpfr = MpfrLib()
    arrays: dict[str, list[float]] = {}
    for hpp in ("exp_log.hpp", "trig.hpp", "special.hpp"):
        for k, v in parse_arrays(MATH_DIR / hpp).items():
            # Keep distinct names when float/double SpecialConstants share a field name.
            tag = k if k not in arrays else f"{k}_f64"
            arrays[tag] = v

    # (label, fn_name, lo, hi, tol_rel_or_ulp, evaluator)
    checks = [
        ("kExp2DirectF32", "exp2", -0.5, 0.5, 2e-7,
         lambda x: 1.0 + x * horner(x, arrays["kExp2DirectF32"])),
        ("kExpPolyF32", "exp", -0.34657359, 0.34657359, 2e-7,
         lambda x: 1.0 + x + x * x * horner(x, arrays["kExpPolyF32"])),
        ("kExpPolyF64", "exp", -0.34657359, 0.34657359, 5e-16,
         lambda x: 1.0 + x + x * x * horner(x, arrays["kExpPolyF64"])),
        ("kExpm1PolyF32", "expm1", -0.34657359, 0.34657359, 2e-7,
         lambda x: x + 0.5 * x * x + x * x * x * horner(x, arrays["kExpm1PolyF32"])),
        ("kExpm1PolyF64", "expm1", -0.34657359, 0.34657359, 5e-16,
         lambda x: x + 0.5 * x * x + x * x * x * horner(x, arrays["kExpm1PolyF64"])),
        ("kLogFastPolyF32", "log", math.sqrt(0.5), math.sqrt(2.0), 2e-7,
         lambda m: (m - 1.0) - 0.5 * (m - 1.0) ** 2 + (m - 1.0) ** 3 * horner(m - 1.0, arrays["kLogFastPolyF32"])),
        ("kLogPolyF64", "log", math.sqrt(0.5), math.sqrt(2.0), 5e-16,
         lambda m: 2.0 * ((m - 1.0) / (m + 1.0)) * (1.0 + ((m - 1.0) / (m + 1.0)) ** 2 * horner(((m - 1.0) / (m + 1.0)) ** 2, arrays["kLogPolyF64"]))),
        ("kTanhPolyF32", "tanh", 1e-4, 0.625, 2e-7,
         lambda x: x + x * x * x * horner(x * x, arrays["kTanhPolyF32"])),
        ("kTanhPolyF64", "tanh", 1e-4, 0.625, 5e-16,
         lambda x: x + x * x * x * horner(x * x, arrays["kTanhPolyF64"])),
        ("kSinPolyF32", "sin", 1e-4, math.pi / 4.0, 2e-7,
         lambda x: x + x * x * x * horner(x * x, arrays["kSinPolyF32"])),
        ("kSinPolyF64", "sin", 1e-4, math.pi / 4.0, 5e-16,
         lambda x: x + x * x * x * horner(x * x, arrays["kSinPolyF64"])),
        ("kCosPolyF32", "cos", 0.0, math.pi / 4.0, 2e-7,
         lambda x: 1.0 - 0.5 * x * x + x ** 4 * horner(x * x, arrays["kCosPolyF32"])),
        ("kCosPolyF64", "cos", 0.0, math.pi / 4.0, 5e-16,
         lambda x: 1.0 - 0.5 * x * x + x ** 4 * horner(x * x, arrays["kCosPolyF64"])),
        ("kTanPolyF32", "tan", 1e-4, math.pi / 4.0, 2e-7,
         lambda x: x + x * x * x * horner(x * x, arrays["kTanPolyF32"])),
        ("kTanPolyF64", "tan", 1e-4, math.pi / 4.0, 5e-16,
         lambda x: x + x * x * x * horner(x * x, arrays["kTanPolyF64"])),
        ("kAsinPolyF32", "asin", 1e-4, 0.5, 2e-7,
         lambda x: x + x * x * x * horner(x * x, arrays["kAsinPolyF32"])),
        ("kAsinPolyF64", "asin", 1e-4, 0.5, 5e-16,
         lambda x: x + x * x * x * horner(x * x, arrays["kAsinPolyF64"])),
        ("kAtan01PolyF32", "atan", 1e-4, 1.0, 2e-7,
         lambda x: x + x * x * x * horner(x * x, arrays["kAtan01PolyF32"])),
        ("kAtan01PolyF64", "atan", 1e-4, 1.0, 5e-16,
         lambda x: x + x * x * x * horner(x * x, arrays["kAtan01PolyF64"])),
        ("erfcx_r[4/5] (f32)", "erfcx", 0.75, 8.5, 2e-7,
         lambda x: horner(x, arrays["erfcx_r_p"]) / horner(x, arrays["erfcx_r_q"])),
        ("erfcx_f32_p", "erfcx", 0.75, 8.5, 2e-7,
         lambda x: horner(8.0 / (x + 3.0) - 1.375, arrays["erfcx_f32_p"]) / (x + 3.0)),
        ("erfcx_f64_p", "erfcx", 0.75, 26.0, 2e-15,
         lambda x: horner(8.0 / (x + 3.0) - 1.25, arrays["erfcx_f64_p"]) / (x + 3.0)),
    ]

    steps = 1000
    failures = 0
    print(f"{'Polynomial':20} {'Fn':6} {'Domain':16} {'Max Rel Err':>12} {'Tol':>10} {'Status':>7}")
    for label, fn, lo, hi, tol, ev in checks:
        worst = 0.0
        for i in range(steps + 1):
            x = lo + (hi - lo) * (i / steps)
            got = ev(x)
            ref = mpfr.eval_fn(fn, x)
            denom = max(abs(ref), 1e-300)
            rel = abs(got - ref) / denom
            if rel > worst:
                worst = rel
        ok = worst <= tol
        if not ok:
            failures += 1
        print(f"{label:20} {fn:6} [{lo:.3g}, {hi:.3g}]{'':<2} {worst:12.3e} {tol:10.1e} {'PASS' if ok else 'FAIL':>7}")
    print(f"\nVerified {len(checks) - failures}/{len(checks)} coefficient sets against 256-bit MPFR.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
