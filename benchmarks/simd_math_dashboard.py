#!/usr/bin/env python3
"""Render simd_math_bench CSV output (2-way or 3-way, single- or multi-tier)
as a self-contained, dark neumorphic, dyslexia-friendly HTML report with
progressive disclosure so every metric is accessible with zero crowding.
"""
import csv
import html
import json
import math
import pathlib
import re
import sys
from typing import Optional


def get_cpu_model() -> str:
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "x86_64 CPU"


_META_SPLIT_RE = re.compile(r"\s+(?=[A-Za-z_][A-Za-z0-9_]*=)")


def parse_meta(raw_lines: list[str]) -> tuple[dict[str, str], list[str]]:
    meta_lines: list[str] = []
    meta: dict[str, str] = {}
    for ln in raw_lines:
        stripped = ln.strip()
        if not stripped.startswith("#"):
            continue
        content = stripped.lstrip("#").strip()
        if content.lower().startswith("meta:"):
            payload = content.split(":", 1)[1].strip()
            if payload:
                meta_lines.append(payload)
                for part in _META_SPLIT_RE.split(payload):
                    if "=" in part:
                        key, val = part.split("=", 1)
                        k = key.strip()
                        v = val.strip().strip('"')
                        if k:
                            meta[k] = v
    return meta, meta_lines


def parse_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() in ("N/A", "NA", "NONE", "-"):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_int(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() in ("N/A", "NA", "NONE", "-"):
        return None
    try:
        return int(s)
    except ValueError:
        try:
            f = float(s)
            return int(round(f)) if math.isfinite(f) else None
        except ValueError:
            return None


def geomean(vals: list[float]) -> Optional[float]:
    pos = [v for v in vals if math.isfinite(v) and v > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def fmt_diff(raw: Optional[str]) -> str:
    if raw is None:
        return "N/A"
    s = raw.strip()
    if not s or s.upper() in ("N/A", "NA", "NONE", "-"):
        return "N/A"
    return s


def fmt_ulp(val: Optional[int]) -> str:
    if val is None:
        return "N/A"
    if val >= (1 << 60):
        return "NaN/Inf!"
    if val >= 1_000_000:
        return f"{val / 1e6:.2f}M"
    if val >= 10_000:
        return f"{val / 1e3:.1f}K"
    return f"{val:,}"


def ulp_cls(val: Optional[int]) -> str:
    if val is None:
        return "na"
    if val <= 1:
        return "win-big"
    if val <= 4:
        return "win"
    if val <= 16:
        return "tie"
    return "loss"


def badge_info(sp: Optional[float], vs_label: str) -> tuple[str, str, str]:
    if sp is None or sp <= 0.0:
        return ("na", "N/A", f"No {vs_label} data for this function")
    if sp >= 2.0:
        return ("win-big", f"{sp:.2f}× ▲", f"keisan++ is {sp:.2f}× faster than {vs_label}")
    if sp >= 1.05:
        return ("win", f"{sp:.2f}× ▲", f"keisan++ is {sp:.2f}× faster than {vs_label}")
    if sp >= 0.95:
        return ("tie", f"{sp:.2f}× =", f"About the same speed as {vs_label} ({sp:.2f}×)")
    return ("loss", f"{sp:.2f}× ▼", f"keisan++ is slower than {vs_label} ({sp:.2f}×)")


def width_for_type(type_name: str, meta: dict[str, str], backend: str) -> int:
    if type_name == "float":
        key = "x_f32_width" if backend == "xsimd" else ("sl_f32_width" if backend == "sleef" else "f32_width")
        fallback = 8
    elif type_name == "double":
        key = "x_f64_width" if backend == "xsimd" else ("sl_f64_width" if backend == "sleef" else "f64_width")
        fallback = 4
    elif type_name == "c64":
        key = "x_c64_width" if backend == "xsimd" else "f64_width"
        fallback = 2
    else:
        return 1
    v = parse_int(meta.get(key))
    return v if (v is not None and v > 0) else fallback


def insns_per_vec(insns: Optional[int], n: int, width: int) -> Optional[float]:
    if insns is None or insns <= 0 or n <= 0 or width <= 0:
        return None
    vecs = n / float(width)
    return insns / vecs if vecs > 0.0 else None


def normalize_row(raw: dict[str, str], has_xsimd_cols: bool, has_sleef_cols: bool, meta: dict[str, str]) -> dict[str, object]:
    vs_std_raw = raw.get("vs_std") if "vs_std" in raw else raw.get("speedup")
    k_diff_raw = raw.get("k_max_abs_diff") if "k_max_abs_diff" in raw else raw.get("max_abs_diff")

    tier = (raw.get("tier") or "stream").strip() or "stream"
    typ = (raw.get("type") or "").strip()
    n_val = parse_int(raw.get("n")) or 0

    std_ms = parse_float(raw.get("std_ms"))
    k_ms = parse_float(raw.get("keisan_ms"))
    std_me = parse_float(raw.get("std_melem_s"))
    k_me = parse_float(raw.get("keisan_melem_s"))
    vs_std = parse_float(vs_std_raw)
    if vs_std is None and std_ms is not None and k_ms is not None and k_ms > 0.0:
        vs_std = std_ms / k_ms

    x_ms = parse_float(raw.get("xsimd_ms")) if has_xsimd_cols else None
    x_me = parse_float(raw.get("xsimd_melem_s")) if has_xsimd_cols else None
    vs_xsimd = parse_float(raw.get("vs_xsimd")) if has_xsimd_cols else None
    if vs_xsimd is None and has_xsimd_cols and x_ms is not None and k_ms is not None and k_ms > 0.0:
        vs_xsimd = x_ms / k_ms

    sl_ms = parse_float(raw.get("sleef_ms")) if has_sleef_cols else None
    sl_me = parse_float(raw.get("sleef_melem_s")) if has_sleef_cols else None
    vs_sleef = parse_float(raw.get("vs_sleef")) if has_sleef_cols else None
    if vs_sleef is None and has_sleef_cols and sl_ms is not None and k_ms is not None and k_ms > 0.0:
        vs_sleef = sl_ms / k_ms

    s_hc = parse_int(raw.get("std_hw_cycles"))
    k_hc = parse_int(raw.get("keisan_hw_cycles"))
    x_hc = parse_int(raw.get("xsimd_hw_cycles")) if has_xsimd_cols else None
    sl_hc = parse_int(raw.get("sleef_hw_cycles")) if has_sleef_cols else None
    s_hi = parse_int(raw.get("std_hw_insns"))
    k_hi = parse_int(raw.get("keisan_hw_insns"))
    x_hi = parse_int(raw.get("xsimd_hw_insns")) if has_xsimd_cols else None
    sl_hi = parse_int(raw.get("sleef_hw_insns")) if has_sleef_cols else None

    kw = width_for_type(typ, meta, "keisan")
    xw = width_for_type(typ, meta, "xsimd")
    slw = width_for_type(typ, meta, "sleef")

    return {
        "tier": tier,
        "group": (raw.get("group") or "").strip(),
        "name": (raw.get("name") or "").strip(),
        "type": typ,
        "n": n_val,
        "std_ms": std_ms,
        "keisan_ms": k_ms,
        "xsimd_ms": x_ms,
        "sleef_ms": sl_ms,
        "std_melem_s": std_me,
        "keisan_melem_s": k_me,
        "xsimd_melem_s": x_me,
        "sleef_melem_s": sl_me,
        "vs_std": vs_std,
        "vs_xsimd": vs_xsimd,
        "vs_sleef": vs_sleef,
        "spread_pct": parse_float(raw.get("spread_pct")),
        "iqr_pct": parse_float(raw.get("iqr_pct")),
        "k_max_abs_diff": fmt_diff(k_diff_raw),
        "x_max_abs_diff": fmt_diff(raw.get("x_max_abs_diff")) if has_xsimd_cols else "N/A",
        "sl_max_abs_diff": fmt_diff(raw.get("sl_max_abs_diff")) if has_sleef_cols else "N/A",
        "k_max_ulp": parse_int(raw.get("k_max_ulp")),
        "x_max_ulp": parse_int(raw.get("x_max_ulp")) if has_xsimd_cols else None,
        "sl_max_ulp": parse_int(raw.get("sl_max_ulp")) if has_sleef_cols else None,
        "std_cy_per_el": parse_float(raw.get("std_cy_per_el")),
        "keisan_cy_per_el": parse_float(raw.get("keisan_cy_per_el")),
        "xsimd_cy_per_el": parse_float(raw.get("xsimd_cy_per_el")) if has_xsimd_cols else None,
        "sleef_cy_per_el": parse_float(raw.get("sleef_cy_per_el")) if has_sleef_cols else None,
        "std_hw_cycles": s_hc,
        "keisan_hw_cycles": k_hc,
        "xsimd_hw_cycles": x_hc,
        "sleef_hw_cycles": sl_hc,
        "std_hw_insns": s_hi,
        "keisan_hw_insns": k_hi,
        "xsimd_hw_insns": x_hi,
        "sleef_hw_insns": sl_hi,
        "std_cpi": parse_float(raw.get("std_cpi")),
        "keisan_cpi": parse_float(raw.get("keisan_cpi")),
        "xsimd_cpi": parse_float(raw.get("xsimd_cpi")) if has_xsimd_cols else None,
        "sleef_cpi": parse_float(raw.get("sleef_cpi")) if has_sleef_cols else None,
        "std_ipv": insns_per_vec(s_hi, n_val, kw),
        "keisan_ipv": insns_per_vec(k_hi, n_val, kw),
        "xsimd_ipv": insns_per_vec(x_hi, n_val, xw) if has_xsimd_cols else None,
        "sleef_ipv": insns_per_vec(sl_hi, n_val, slw) if has_sleef_cols else None,
        "k_width": kw,
        "x_width": xw,
        "sl_width": slw,
    }


def fmt_geo(val: Optional[float]) -> str:
    return f"{val:.2f}×" if val is not None else "N/A"


def fmt_num(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    return f"{val:.{digits}f}{suffix}" if val is not None else "N/A"


def fmt_int(val: Optional[int]) -> str:
    return f"{val:,}" if val is not None else "N/A"


def render_card(label: str, value: str, hint: str, tone: str = "k") -> str:
    return f"""
      <div class="card card-{tone}">
        <div class="label">{label}</div>
        <div class="val">{value}</div>
        <div class="hint">{hint}</div>
      </div>"""


def tier_label(tier: str, n: int) -> str:
    if n >= 1_000_000:
        sz = f"{n / 1e6:.1f}M"
    elif n >= 1_000:
        sz = f"{n // 1024}K" if n % 1024 == 0 else f"{n:,}"
    else:
        sz = str(n)
    if tier == "l2":
        return f"L2 Compute ({sz})"
    if tier == "stream":
        return f"Streaming ({sz})"
    return f"{tier.title()} ({sz})"


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(f"Usage: {sys.argv[0]} <input.csv> <output.html> [compiler_label]")

    csv_path = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    compiler_arg = sys.argv[3] if len(sys.argv) > 3 else ""

    raw_lines = csv_path.read_text(encoding="utf-8").splitlines()
    meta, meta_lines = parse_meta(raw_lines)
    data_lines = [ln for ln in raw_lines if ln.strip() and not ln.lstrip().startswith("#")]

    reader = csv.DictReader(data_lines)
    fieldnames = set(reader.fieldnames or [])
    has_xsimd_cols = any(
        c in fieldnames for c in ("xsimd_ms", "xsimd_melem_s", "vs_xsimd", "x_max_abs_diff")
    )
    has_sleef_cols = any(
        c in fieldnames for c in ("sleef_ms", "sleef_melem_s", "vs_sleef", "sl_max_abs_diff")
    )
    has_ulp_cols = "k_max_ulp" in fieldnames
    has_pmu_cols = "keisan_hw_cycles" in fieldnames and "keisan_hw_insns" in fieldnames
    all_rows = [normalize_row(r, has_xsimd_cols, has_sleef_cols, meta) for r in reader]
    has_any_xsimd_data = has_xsimd_cols and any(
        r["xsimd_ms"] is not None or r["xsimd_melem_s"] is not None or r["vs_xsimd"] is not None
        for r in all_rows
    )
    has_any_sleef_data = has_sleef_cols and any(
        r["sleef_ms"] is not None or r["sleef_melem_s"] is not None or r["vs_sleef"] is not None
        for r in all_rows
    )
    three_way = has_xsimd_cols and has_any_xsimd_data
    four_way = three_way and has_sleef_cols and has_any_sleef_data

    # Preserve tier order as seen in CSV
    tier_order: list[str] = []
    tier_sizes: dict[str, int] = {}
    for r in all_rows:
        t = str(r["tier"])
        if t not in tier_order:
            tier_order.append(t)
            tier_sizes[t] = int(r["n"]) if isinstance(r["n"], int) else 0

    if not tier_order:
        sys.exit("No data rows found in CSV.")

    # Default active tier: prefer 'stream' if present, else first tier
    default_tier = "stream" if "stream" in tier_order else tier_order[0]

    # Build human-readable build description
    if compiler_arg:
        build_desc = compiler_arg
    elif meta.get("compiler") or meta.get("flags"):
        parts = [p for p in (meta.get("compiler", ""), f"({meta['flags']})" if meta.get("flags") else "") if p]
        build_desc = " ".join(parts)
    else:
        build_desc = "Strict IEEE-754 (-O3 -fno-fast-math -ffp-contract=off)"

    runs_str = meta.get("runs") or "9"
    warmups_str = meta.get("warmups") or "3"
    git_rev = meta.get("git_rev", "")
    xsimd_ver = meta.get("xsimd_version", "")
    xsimd_arch = meta.get("xsimd_arch", "")
    xsimd_notes = meta.get("xsimd_notes", "")
    sleef_ver = meta.get("sleef_version", "")
    sleef_arch = meta.get("sleef_arch", "")
    sleef_notes = meta.get("sleef_notes", "")

    def collect(srows: list[dict[str, object]], key: str) -> list[float]:
        return [float(r[key]) for r in srows if isinstance(r[key], (int, float))]

    def render_cards(rows: list[dict[str, object]]) -> str:
        float_rows = [r for r in rows if r["type"] == "float"]
        double_rows = [r for r in rows if r["type"] == "double"]
        f_geo_std = geomean(collect(float_rows, "vs_std"))
        d_geo_std = geomean(collect(double_rows, "vs_std"))
        std_vals = collect(rows, "vs_std")
        wins_std = sum(1 for v in std_vals if v >= 1.0)
        best_std = max(
            (r for r in rows if isinstance(r["vs_std"], (int, float))),
            key=lambda r: float(r["vs_std"]),
            default=None,
        )
        cards: list[str] = [
            render_card("Float vs std::*", fmt_geo(f_geo_std), "Geometric mean speedup", "k"),
            render_card("Double vs std::*", fmt_geo(d_geo_std), "Geometric mean speedup", "k"),
            render_card("Wins vs std::*", f"{wins_std} / {len(std_vals)}", "Rows ≥ 1.00×", "k"),
        ]
        if three_way:
            f_geo_x = geomean(collect(float_rows, "vs_xsimd"))
            d_geo_x = geomean(collect(double_rows, "vs_xsimd"))
            x_vals = collect(rows, "vs_xsimd")
            wins_x = sum(1 for v in x_vals if v >= 1.0)
            cards.extend([
                render_card("Float vs xsimd", fmt_geo(f_geo_x), "Geometric mean speedup", "x"),
                render_card("Double vs xsimd", fmt_geo(d_geo_x), "Geometric mean speedup", "x"),
                render_card("Wins vs xsimd", f"{wins_x} / {len(x_vals)}", "Rows ≥ 1.00×", "x"),
            ])
        if has_any_sleef_data:
            f_geo_sl = geomean(collect(float_rows, "vs_sleef"))
            d_geo_sl = geomean(collect(double_rows, "vs_sleef"))
            sl_vals = collect(rows, "vs_sleef")
            wins_sl = sum(1 for v in sl_vals if v >= 1.0)
            cards.extend([
                render_card("Float vs SLEEF", fmt_geo(f_geo_sl), "Geometric mean speedup", "l"),
                render_card("Double vs SLEEF", fmt_geo(d_geo_sl), "Geometric mean speedup", "l"),
                render_card("Wins vs SLEEF", f"{wins_sl} / {len(sl_vals)}", "Rows ≥ 1.00×", "l"),
            ])
        if not three_way and not has_any_sleef_data and best_std is not None:
            cards.append(
                render_card(
                    "Biggest win vs std::*",
                    f"{float(best_std['vs_std']):.2f}×",
                    f"<code>{html.escape(str(best_std['name']))}</code> ({html.escape(str(best_std['type']))})",
                    "k",
                )
            )
        return "".join(cards)

    def render_backend_detail(
        title: str,
        tone: str,
        ms: Optional[float],
        me: Optional[float],
        cy_el: Optional[float],
        hw_cy: Optional[int],
        hw_in: Optional[int],
        ipv: Optional[float],
        cpi: Optional[float],
        ulp: Optional[int],
        diff_str: str,
        is_ref: bool = False,
    ) -> str:
        acc_html = ""
        if not is_ref:
            ulp_txt = fmt_ulp(ulp) if has_ulp_cols else "N/A"
            acc_html = (
                f'<div class="d-kv"><span>Max ULP</span><strong>{html.escape(ulp_txt)}</strong></div>'
                f'<div class="d-kv"><span>Max Abs Diff</span><strong>{html.escape(diff_str)}</strong></div>'
            )
        return f"""
          <div class="d-card d-card-{tone}">
            <div class="d-title"><i class="dot dot-{tone}"></i>{html.escape(title)}</div>
            <div class="d-kv"><span>Time</span><strong>{fmt_num(ms, 4, " ms")}</strong></div>
            <div class="d-kv"><span>Throughput</span><strong>{fmt_num(me, 1, " M/s")}</strong></div>
            <div class="d-kv"><span>TSC cy/el</span><strong>{fmt_num(cy_el, 2)}</strong></div>
            <div class="d-kv"><span>HW Cycles</span><strong>{fmt_int(hw_cy)}</strong></div>
            <div class="d-kv"><span>HW Insns</span><strong>{fmt_int(hw_in)}</strong></div>
            <div class="d-kv"><span>Insns / vec</span><strong>{fmt_num(ipv, 1)}</strong></div>
            <div class="d-kv"><span>CPI</span><strong>{fmt_num(cpi, 3)}</strong></div>
            {acc_html}
          </div>"""

    def render_bar_line(cls: str, label: str, me: Optional[float], cy: Optional[float], max_me: float) -> str:
        if me is None:
            return (
                f'<div class="bar-row bar-na">'
                f'<span class="bar-lbl">{label}</span>'
                f'<span class="bar-na-txt">N/A</span></div>'
            )
        pct = min(100.0, max(0.0, 100.0 * me / max_me)) if max_me > 0.0 else 0.0
        cy_part = f' <span class="bv-sep">·</span> <span class="bv-meta">{cy:.2f} cy/el</span>' if (cy is not None and cy > 0.0) else ""
        tone = cls.split("-")[-1]
        return (
            f'<div class="bar-row">'
            f'<span class="bar-lbl bar-lbl-{tone}">{label}</span>'
            f'<div class="bar-track"><div class="bar {cls}" style="width:{pct:.1f}%"></div></div>'
            f'<span class="bar-val"><strong class="bv-me">{me:.1f} M/s</strong>{cy_part}</span>'
            f'</div>'
        )

    def render_section(tier: str, title: str, srows: list[dict[str, object]]) -> str:
        if not srows:
            return ""
        all_me: list[float] = []
        for r in srows:
            for key in ("keisan_melem_s", "std_melem_s", "xsimd_melem_s", "sleef_melem_s"):
                v = r[key]
                if isinstance(v, (int, float)) and v > 0.0:
                    all_me.append(float(v))
        max_me = max(all_me, default=1.0)
        colspan = 6 + (1 if has_xsimd_cols else 0) + (1 if has_any_sleef_data else 0)

        trs: list[str] = []
        for idx, r in enumerate(srows):
            row_id = f"{tier}-{re.sub(r'[^a-z0-9]+', '-', str(r['type']).lower())}-{idx}"
            k_me = r["keisan_melem_s"] if isinstance(r["keisan_melem_s"], (int, float)) else None
            x_me = r["xsimd_melem_s"] if isinstance(r["xsimd_melem_s"], (int, float)) else None
            sl_me = r["sleef_melem_s"] if isinstance(r["sleef_melem_s"], (int, float)) else None
            s_me = r["std_melem_s"] if isinstance(r["std_melem_s"], (int, float)) else None
            k_cy = r["keisan_cy_per_el"] if isinstance(r["keisan_cy_per_el"], (int, float)) else None
            x_cy = r["xsimd_cy_per_el"] if isinstance(r["xsimd_cy_per_el"], (int, float)) else None
            sl_cy = r["sleef_cy_per_el"] if isinstance(r["sleef_cy_per_el"], (int, float)) else None
            s_cy = r["std_cy_per_el"] if isinstance(r["std_cy_per_el"], (int, float)) else None

            bars = [render_bar_line("bar-k", "keisan++", k_me, k_cy, max_me)]
            if has_xsimd_cols:
                bars.append(render_bar_line("bar-x", "xsimd", x_me, x_cy, max_me))
            if has_any_sleef_data:
                bars.append(render_bar_line("bar-l", "SLEEF", sl_me, sl_cy, max_me))
            bars.append(render_bar_line("bar-s", "std::*", s_me, s_cy, max_me))

            k_ipv = r["keisan_ipv"] if isinstance(r["keisan_ipv"], (int, float)) else None
            x_ipv = r["xsimd_ipv"] if isinstance(r["xsimd_ipv"], (int, float)) else None
            sl_ipv = r["sleef_ipv"] if isinstance(r["sleef_ipv"], (int, float)) else None
            s_ipv = r["std_ipv"] if isinstance(r["std_ipv"], (int, float)) else None
            ipv_lines = [f'<div class="ipv-line ipv-k">{fmt_num(k_ipv, 1)}</div>']
            if has_xsimd_cols:
                ipv_lines.append(f'<div class="ipv-line ipv-x">{fmt_num(x_ipv, 1)}</div>')
            if has_any_sleef_data:
                ipv_lines.append(f'<div class="ipv-line ipv-l">{fmt_num(sl_ipv, 1)}</div>')
            ipv_lines.append(f'<div class="ipv-line ipv-s">{fmt_num(s_ipv, 1)}</div>')

            vs_std_val = float(r["vs_std"]) if isinstance(r["vs_std"], (int, float)) else None
            b_std_cls, b_std_txt, b_std_tip = badge_info(vs_std_val, "std::*")

            vs_x_val = float(r["vs_xsimd"]) if isinstance(r["vs_xsimd"], (int, float)) else None
            x_badge_td = ""
            if has_xsimd_cols:
                b_x_cls, b_x_txt, b_x_tip = badge_info(vs_x_val, "xsimd")
                x_badge_td = (
                    f'<td class="badge-cell">'
                    f'<span class="badge {b_x_cls}" title="{html.escape(b_x_tip)}">{b_x_txt}</span></td>'
                )

            vs_sl_val = float(r["vs_sleef"]) if isinstance(r["vs_sleef"], (int, float)) else None
            sl_badge_td = ""
            if has_any_sleef_data:
                b_sl_cls, b_sl_txt, b_sl_tip = badge_info(vs_sl_val, "SLEEF")
                sl_badge_td = (
                    f'<td class="badge-cell">'
                    f'<span class="badge {b_sl_cls}" title="{html.escape(b_sl_tip)}">{b_sl_txt}</span></td>'
                )

            k_ulp = r["k_max_ulp"] if isinstance(r["k_max_ulp"], int) else None
            x_ulp = r["x_max_ulp"] if isinstance(r["x_max_ulp"], int) else None
            sl_ulp = r["sl_max_ulp"] if isinstance(r["sl_max_ulp"], int) else None
            if has_ulp_cols:
                acc_lines = [
                    f'<div class="acc-line"><span class="acc-tag acc-k">k</span>'
                    f'<span class="ulp-pill {ulp_cls(k_ulp)}">{fmt_ulp(k_ulp)} ULP</span></div>'
                ]
                if has_xsimd_cols:
                    acc_lines.append(
                        f'<div class="acc-line"><span class="acc-tag acc-x">x</span>'
                        f'<span class="ulp-pill {ulp_cls(x_ulp)}">{fmt_ulp(x_ulp)} ULP</span></div>'
                    )
                if has_any_sleef_data:
                    acc_lines.append(
                        f'<div class="acc-line"><span class="acc-tag acc-l">sl</span>'
                        f'<span class="ulp-pill {ulp_cls(sl_ulp)}">{fmt_ulp(sl_ulp)} ULP</span></div>'
                    )
                acc_html = "".join(acc_lines)
            else:
                acc_html = f'<div class="acc-line">{html.escape(str(r["k_max_abs_diff"]))}</div>'
                if has_xsimd_cols:
                    acc_html += f'<div class="acc-line acc-muted">{html.escape(str(r["x_max_abs_diff"]))}</div>'
                if has_any_sleef_data:
                    acc_html += f'<div class="acc-line acc-muted">{html.escape(str(r["sl_max_abs_diff"]))}</div>'

            # Detail drawer content
            k_card = render_backend_detail(
                "keisan++ (SIMD)", "k",
                r["keisan_ms"] if isinstance(r["keisan_ms"], (int, float)) else None,
                k_me, k_cy,
                r["keisan_hw_cycles"] if isinstance(r["keisan_hw_cycles"], int) else None,
                r["keisan_hw_insns"] if isinstance(r["keisan_hw_insns"], int) else None,
                k_ipv,
                r["keisan_cpi"] if isinstance(r["keisan_cpi"], (int, float)) else None,
                k_ulp, str(r["k_max_abs_diff"]),
            )
            x_card = ""
            if has_xsimd_cols:
                x_card = render_backend_detail(
                    "xsimd (SIMD)", "x",
                    r["xsimd_ms"] if isinstance(r["xsimd_ms"], (int, float)) else None,
                    x_me, x_cy,
                    r["xsimd_hw_cycles"] if isinstance(r["xsimd_hw_cycles"], int) else None,
                    r["xsimd_hw_insns"] if isinstance(r["xsimd_hw_insns"], int) else None,
                    x_ipv,
                    r["xsimd_cpi"] if isinstance(r["xsimd_cpi"], (int, float)) else None,
                    x_ulp, str(r["x_max_abs_diff"]),
                )
            sl_card = ""
            if has_any_sleef_data:
                sl_card = render_backend_detail(
                    "SLEEF (SIMD)", "l",
                    r["sleef_ms"] if isinstance(r["sleef_ms"], (int, float)) else None,
                    sl_me, sl_cy,
                    r["sleef_hw_cycles"] if isinstance(r["sleef_hw_cycles"], int) else None,
                    r["sleef_hw_insns"] if isinstance(r["sleef_hw_insns"], int) else None,
                    sl_ipv,
                    r["sleef_cpi"] if isinstance(r["sleef_cpi"], (int, float)) else None,
                    sl_ulp, str(r["sl_max_abs_diff"]),
                )
            s_card = render_backend_detail(
                "std::* (scalar loop)", "s",
                r["std_ms"] if isinstance(r["std_ms"], (int, float)) else None,
                s_me, s_cy,
                r["std_hw_cycles"] if isinstance(r["std_hw_cycles"], int) else None,
                r["std_hw_insns"] if isinstance(r["std_hw_insns"], int) else None,
                s_ipv,
                r["std_cpi"] if isinstance(r["std_cpi"], (int, float)) else None,
                None, "", is_ref=True,
            )

            iqr_txt = fmt_num(r["iqr_pct"] if isinstance(r["iqr_pct"], (int, float)) else None, 1, "%")
            sp_txt = fmt_num(r["spread_pct"] if isinstance(r["spread_pct"], (int, float)) else None, 1, "%")
            grp_str = str(r["group"])
            name_str = str(r["name"])

            sort_vs_std = f"{vs_std_val:.6f}" if vs_std_val is not None else "999999"
            sort_vs_x = f"{vs_x_val:.6f}" if vs_x_val is not None else "999999"
            sort_vs_sl = f"{vs_sl_val:.6f}" if vs_sl_val is not None else "999999"
            sort_ipv = f"{k_ipv:.4f}" if k_ipv is not None else "0"
            sort_ulp = str(k_ulp if k_ulp is not None else 0)

            trs.append(f"""
            <tr class="data-row" data-detail="{row_id}" data-idx="{idx}"
                data-group="{html.escape(grp_str)}" data-name="{html.escape(name_str.lower())}"
                data-vs-std="{sort_vs_std}" data-vs-x="{sort_vs_x}" data-vs-sl="{sort_vs_sl}"
                data-ipv="{sort_ipv}" data-ulp="{sort_ulp}"
                onclick="toggleDetail('{row_id}', this)">
              <td class="fn-cell">
                <div class="fn">{html.escape(name_str)}</div>
                <span class="grp">{html.escape(grp_str)}</span>
              </td>
              <td class="bars-cell">{''.join(bars)}</td>
              <td class="ipv-cell">{''.join(ipv_lines)}</td>
              <td class="badge-cell"><span class="badge {b_std_cls}" title="{html.escape(b_std_tip)}">{b_std_txt}</span></td>
              {x_badge_td}
              {sl_badge_td}
              <td class="acc-cell">{acc_html}</td>
              <td class="chev-cell">
                <button type="button" class="chev-btn" aria-expanded="false" aria-controls="{row_id}"
                        onclick="event.stopPropagation(); toggleDetail('{row_id}', this.closest('tr'))"
                        title="Show full timing, HW cycles, instructions, CPI, and noise">▸</button>
              </td>
            </tr>
            <tr class="detail-row" id="{row_id}" hidden>
              <td colspan="{colspan}">
                <div class="detail-box">
                  <div class="detail-grid">{k_card}{x_card}{sl_card}{s_card}</div>
                  <div class="detail-foot">
                    <span><b>IQR noise:</b> {iqr_txt}</span>
                    <span><b>Min–Max spread:</b> {sp_txt}</span>
                    <span><b>Array size:</b> {int(r["n"]):,} elements</span>
                    <span><b>Lane width:</b> keisan++ {r["k_width"]}-wide{f" · xsimd {r['x_width']}-wide" if has_xsimd_cols else ""}{f" · SLEEF {r['sl_width']}-wide" if has_any_sleef_data else ""}</span>
                  </div>
                </div>
              </td>
            </tr>""")

        x_th = '<th class="th-center">vs xsimd<div class="th-sub">&gt;1× faster</div></th>' if has_xsimd_cols else ""
        sl_th = '<th class="th-center">vs SLEEF<div class="th-sub">&gt;1× faster</div></th>' if has_any_sleef_data else ""
        acc_th = 'Accuracy<div class="th-sub">max ULP vs std::*</div>' if has_ulp_cols else "Max Diff"
        ipv_th = 'insns/vec<div class="th-sub">lower is leaner</div>' if has_pmu_cols else "insns/vec"

        return f"""
        <section class="tbl-section">
          <h2>{html.escape(title)}</h2>
          <div class="table-wrap">
            <table data-tier="{html.escape(tier)}">
              <thead>
                <tr>
                  <th>Function</th>
                  <th>Throughput &amp; TSC cycles/element</th>
                  <th class="th-right">{ipv_th}</th>
                  <th class="th-center">vs std::*<div class="th-sub">&gt;1× faster</div></th>
                  {x_th}
                  {sl_th}
                  <th class="th-right">{acc_th}</th>
                  <th class="th-center">Info</th>
                </tr>
              </thead>
              <tbody>{''.join(trs)}</tbody>
            </table>
          </div>
        </section>"""

    def width_suffix(k_key: str, x_key: str, sl_key: str, fallback_bits: str) -> str:
        kw = meta.get(k_key)
        xw = meta.get(x_key)
        slw = meta.get(sl_key)
        parts: list[str] = []
        if kw:
            parts.append(f"keisan++ {kw}-wide")
        if has_xsimd_cols and xw and xw.upper() != "N/A":
            parts.append(f"xsimd {xw}-wide")
        if has_any_sleef_data and slw and slw.upper() != "N/A":
            parts.append(f"SLEEF {slw}-wide")
        if parts:
            return f"({fallback_bits}, " + " / ".join(parts) + ")"
        return f"({fallback_bits})"

    float_title = f"Float {width_suffix('f32_width', 'x_f32_width', 'sl_f32_width', '32-bit')}"
    double_title = f"Double {width_suffix('f64_width', 'x_f64_width', 'sl_f64_width', '64-bit')}"
    other_title = "Complex (interleaved register shuffles)"

    tier_tabs_html = ""
    if len(tier_order) > 1:
        btns = []
        for t in tier_order:
            active = " active" if t == default_tier else ""
            btns.append(
                f'<button type="button" class="tier-btn{active}" data-tier="{html.escape(t)}" '
                f'onclick="setTier(\'{html.escape(t)}\')">{html.escape(tier_label(t, tier_sizes[t]))}</button>'
            )
        tier_tabs_html = f'<div class="tier-switch" role="tablist" aria-label="Dataset size">{"".join(btns)}</div>'

    tier_panels_html = []
    for t in tier_order:
        trows = [r for r in all_rows if r["tier"] == t]
        hidden = "" if t == default_tier else " hidden"
        f_rows = [r for r in trows if r["type"] == "float"]
        d_rows = [r for r in trows if r["type"] == "double"]
        o_rows = [r for r in trows if r["type"] not in ("float", "double")]
        tier_panels_html.append(f"""
        <div class="tier-panel" data-tier="{html.escape(t)}"{hidden}>
          <div class="cards">{render_cards(trows)}</div>
          {render_section(t, float_title, f_rows)}
          {render_section(t, double_title, d_rows)}
          {render_section(t, other_title, o_rows)}
        </div>""")

    page_title = (
        "keisan++ vs xsimd vs SLEEF vs std::* SIMD Math Benchmark"
        if four_way
        else ("keisan++ vs xsimd vs std::* SIMD Math Benchmark" if three_way else "keisan++ SIMD Math vs std::* Benchmark")
    )
    heading_html = (
        "keisan++ vs xsimd vs SLEEF vs <code>std::*</code>"
        if four_way
        else ("keisan++ vs xsimd vs <code>std::*</code>" if three_way else "keisan++ SIMD Math vs <code>std::*</code>")
    )

    xsimd_meta_html = ""
    if xsimd_ver or xsimd_arch:
        x_info = " ".join(p for p in (xsimd_ver, f"({xsimd_arch})" if xsimd_arch else "") if p)
        xsimd_meta_html = f" &middot; <b>xsimd:</b> <code>{html.escape(x_info)}</code>"
    sleef_meta_html = ""
    if has_any_sleef_data and (sleef_ver or sleef_arch):
        sl_info = " ".join(p for p in (sleef_ver, f"({sleef_arch})" if sleef_arch else "") if p)
        sleef_meta_html = f" &middot; <b>SLEEF:</b> <code>{html.escape(sl_info)}</code>"
    git_meta_html = f" &middot; <b>rev:</b> <code>{html.escape(git_rev)}</code>" if git_rev else ""
    xsimd_filter_btn = (
        '<button type="button" class="pill-btn" data-filter="slow-x" onclick="setFilter(\'slow-x\')">Slow vs xsimd (&lt;0.8×)</button>'
        if three_way
        else ""
    )
    sleef_filter_btn = (
        '<button type="button" class="pill-btn" data-filter="slow-sl" onclick="setFilter(\'slow-sl\')">Slow vs SLEEF (&lt;0.8×)</button>'
        if has_any_sleef_data
        else ""
    )
    xsimd_sort_opt = '<option value="vs-x-asc">Sort: Worst vs xsimd</option>' if three_way else ""
    sleef_sort_opt = '<option value="vs-sl-asc">Sort: Worst vs SLEEF</option>' if has_any_sleef_data else ""

    legend_items = ['<span><i class="dot dot-k"></i> <b>keisan++</b> (SIMD)</span>']
    if has_xsimd_cols:
        legend_items.append('<span><i class="dot dot-x"></i> <b>xsimd</b> (SIMD)</span>')
    if has_any_sleef_data:
        legend_items.append('<span><i class="dot dot-l"></i> <b>SLEEF</b> (SIMD)</span>')
    legend_items.append('<span><i class="dot dot-s"></i> <b>std::*</b> (scalar loop)</span>')

    raw_meta_note = (
        f'<li><b>Run metadata:</b> <code>{" | ".join(html.escape(ln) for ln in meta_lines)}</code></li>'
        if meta_lines
        else ""
    )
    xsimd_notes_html = (
        f'<li><b>xsimd build notes:</b> {html.escape(xsimd_notes)}</li>' if xsimd_notes else ""
    )
    sleef_notes_html = (
        f'<li><b>SLEEF build notes:</b> {html.escape(sleef_notes)}</li>' if (has_any_sleef_data and sleef_notes) else ""
    )

    meta_json = json.dumps({"defaultTier": default_tier, "tiers": tier_order})

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(page_title)}</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #1b202a;
    --surface: #202632;
    --inset: #161b24;
    --shadow-dark: rgba(6, 8, 13, 0.80);
    --shadow-light: rgba(58, 69, 90, 0.36);
    --line: rgba(255, 255, 255, 0.055);
    --border-soft: rgba(255, 255, 255, 0.045);

    --text: #eaf0fa;
    --text-soft: #c5d0e2;
    --muted: #90a0b8;

    --k: #5ca0ff;
    --k-grad-a: #3b82f6;
    --k-grad-b: #60a5fa;
    --k-glow: rgba(92, 160, 255, 0.34);

    --x: #fbbf24;
    --x-grad-a: #d97706;
    --x-grad-b: #fbbf24;
    --x-glow: rgba(251, 191, 36, 0.28);

    --l: #2dd4bf;
    --l-grad-a: #0d9488;
    --l-grad-b: #2dd4bf;
    --l-glow: rgba(45, 212, 191, 0.28);

    --s: #8b9bb4;
    --s-grad-a: #64748b;
    --s-grad-b: #94a3b8;

    --big-bg: rgba(16, 185, 129, 0.17);
    --big-border: rgba(52, 211, 153, 0.38);
    --big-fg: #6ee7b7;

    --win-bg: rgba(34, 197, 94, 0.13);
    --win-border: rgba(74, 222, 128, 0.28);
    --win-fg: #86efac;

    --tie-bg: rgba(245, 158, 11, 0.15);
    --tie-border: rgba(251, 191, 36, 0.32);
    --tie-fg: #fcd34d;

    --loss-bg: rgba(244, 63, 94, 0.15);
    --loss-border: rgba(251, 113, 133, 0.34);
    --loss-fg: #fda4af;

    --na-bg: rgba(148, 163, 184, 0.10);
    --na-border: rgba(148, 163, 184, 0.20);
    --na-fg: #9fb0c8;

    --neu-raise: 10px 10px 22px var(--shadow-dark), -8px -8px 18px var(--shadow-light);
    --neu-raise-sm: 4px 4px 10px rgba(6, 8, 13, 0.68), -3px -3px 8px rgba(58, 69, 90, 0.28);
    --neu-inset: inset 3px 3px 7px rgba(6, 8, 13, 0.78), inset -2px -2px 6px rgba(58, 69, 90, 0.26);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 36px 24px 76px;
    background:
      radial-gradient(circle at 10% 6%, rgba(59, 130, 246, 0.08), transparent 36%),
      radial-gradient(circle at 90% 10%, rgba(245, 158, 11, 0.06), transparent 34%),
      var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans", sans-serif;
    line-height: 1.6;
    letter-spacing: 0.014em;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 1360px; margin: 0 auto; }}
  header {{
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 22px;
    box-shadow: var(--neu-raise);
    padding: 24px 28px;
    margin-bottom: 24px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
  }}
  .hdr-left {{ max-width: 820px; }}
  h1 {{ font-size: 1.9rem; margin: 0 0 8px; line-height: 1.25; }}
  h2 {{ font-size: 1.25rem; margin: 0 0 14px; line-height: 1.35; }}
  .sub {{ color: var(--muted); margin: 0; font-size: 0.9rem; line-height: 1.75; }}
  .sub b {{ color: var(--text-soft); font-weight: 600; }}
  .sub code, .note code {{
    background: var(--inset);
    box-shadow: var(--neu-inset);
    border: 1px solid rgba(255, 255, 255, 0.03);
    padding: 2px 7px;
    border-radius: 6px;
    font-size: 0.85em;
    color: #dbe7f8;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  .tier-switch {{
    display: inline-flex;
    padding: 5px;
    border-radius: 14px;
    background: var(--inset);
    box-shadow: var(--neu-inset);
    gap: 4px;
  }}
  .tier-btn {{
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font: inherit;
    font-size: 0.86rem;
    font-weight: 600;
    padding: 9px 16px;
    border-radius: 10px;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.16s ease;
  }}
  .tier-btn:hover {{ color: var(--text); }}
  .tier-btn.active {{
    background: var(--surface);
    color: var(--k);
    box-shadow: var(--neu-raise-sm);
    border-color: rgba(92, 160, 255, 0.25);
  }}
  .toolbar {{
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 18px;
    box-shadow: var(--neu-raise);
    padding: 14px 20px;
    margin-bottom: 24px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px 20px;
  }}
  .tb-group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .pill-btn {{
    border: 1px solid rgba(255, 255, 255, 0.04);
    background: var(--surface);
    box-shadow: var(--neu-raise-sm);
    color: var(--text-soft);
    font: inherit;
    font-size: 0.81rem;
    font-weight: 600;
    padding: 6px 13px;
    border-radius: 999px;
    cursor: pointer;
    transition: all 0.14s ease;
    white-space: nowrap;
  }}
  .pill-btn:hover {{ color: var(--text); }}
  .pill-btn.active {{
    background: var(--inset);
    box-shadow: var(--neu-inset);
    color: var(--k);
    border-color: rgba(92, 160, 255, 0.28);
  }}
  .tb-input, .tb-select {{
    background: var(--inset);
    box-shadow: var(--neu-inset);
    border: 1px solid rgba(255, 255, 255, 0.05);
    color: var(--text);
    font: inherit;
    font-size: 0.83rem;
    padding: 7px 12px;
    border-radius: 10px;
    outline: none;
  }}
  .tb-input {{ width: 170px; }}
  .tb-input::placeholder {{ color: #6e7f99; }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
    font-size: 0.85rem;
    color: var(--muted);
    margin-bottom: 18px;
    padding: 0 4px;
  }}
  .legend b {{ color: var(--text-soft); }}
  .legend-tip {{ margin-left: auto; font-size: 0.82rem; color: #7e8fa9; }}
  .dot {{
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 4px;
    vertical-align: -1px;
    margin-right: 6px;
  }}
  .dot-k {{ background: linear-gradient(135deg, var(--k-grad-a), var(--k-grad-b)); box-shadow: 0 0 8px var(--k-glow); }}
  .dot-x {{ background: linear-gradient(135deg, var(--x-grad-a), var(--x-grad-b)); box-shadow: 0 0 8px var(--x-glow); }}
  .dot-l {{ background: linear-gradient(135deg, var(--l-grad-a), var(--l-grad-b)); box-shadow: 0 0 8px var(--l-glow); }}
  .dot-s {{ background: linear-gradient(135deg, var(--s-grad-a), var(--s-grad-b)); }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 16px;
    margin-bottom: 26px;
  }}
  .card {{
    position: relative;
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 18px;
    box-shadow: var(--neu-raise);
    padding: 17px 20px;
    overflow: hidden;
  }}
  .card::before {{
    content: "";
    position: absolute;
    top: 0; left: 18px; right: 18px; height: 3px;
    border-radius: 0 0 999px 999px;
    background: linear-gradient(90deg, var(--k-grad-a), var(--k-grad-b));
    box-shadow: 0 0 10px var(--k-glow);
  }}
  .card-x::before {{
    background: linear-gradient(90deg, var(--x-grad-a), var(--x-grad-b));
    box-shadow: 0 0 10px var(--x-glow);
  }}
  .card-l::before {{
    background: linear-gradient(90deg, var(--l-grad-a), var(--l-grad-b));
    box-shadow: 0 0 10px var(--l-glow);
  }}
  .card .label {{ font-size: 0.82rem; color: var(--muted); margin-bottom: 6px; font-weight: 500; }}
  .card .val {{
    font-size: 1.75rem;
    font-weight: 800;
    color: var(--k);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
  }}
  .card-x .val {{ color: var(--x); }}
  .card-l .val {{ color: var(--l); }}
  .card .hint {{ font-size: 0.78rem; color: var(--muted); margin-top: 5px; }}
  section {{
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 22px;
    box-shadow: var(--neu-raise);
    padding: 24px 26px;
    margin-bottom: 26px;
  }}
  .table-wrap {{
    overflow-x: auto;
    scrollbar-color: #364154 var(--inset);
    scrollbar-width: thin;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; min-width: 960px; }}
  th {{
    text-align: left;
    padding: 10px 12px 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.10);
    color: var(--muted);
    font-weight: 700;
    font-size: 0.81rem;
    vertical-align: bottom;
    white-space: nowrap;
  }}
  .th-center {{ text-align: center; }}
  .th-right {{ text-align: right; }}
  .th-sub {{ font-weight: 400; font-size: 0.72rem; color: #74859f; margin-top: 2px; }}
  .data-row td {{
    padding: 14px 12px;
    border-bottom: 1px solid var(--line);
    vertical-align: middle;
  }}
  .data-row {{ cursor: pointer; transition: background-color 0.14s ease; }}
  .data-row:hover {{ background: rgba(92, 160, 255, 0.05); }}
  .data-row.open {{ background: rgba(92, 160, 255, 0.06); }}
  .data-row.open td {{ border-bottom-color: transparent; }}
  .fn-cell {{ white-space: nowrap; min-width: 132px; }}
  .fn {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-weight: 700;
    font-size: 0.94rem;
    color: var(--text);
  }}
  .grp {{
    display: inline-block;
    margin-top: 4px;
    font-size: 0.71rem;
    color: var(--muted);
    background: var(--inset);
    box-shadow: var(--neu-inset);
    padding: 2px 7px;
    border-radius: 6px;
    font-weight: 500;
  }}
  .bars-cell {{ min-width: 400px; padding-right: 18px; }}
  .bar-row {{
    display: grid;
    grid-template-columns: 68px minmax(110px, 1fr) minmax(195px, max-content);
    align-items: center;
    gap: 11px;
    margin: 5px 0;
    font-variant-numeric: tabular-nums;
  }}
  .bar-lbl {{ font-weight: 600; font-size: 0.78rem; white-space: nowrap; }}
  .bar-lbl-k {{ color: var(--k); }}
  .bar-lbl-x {{ color: var(--x); }}
  .bar-lbl-l {{ color: var(--l); }}
  .bar-lbl-s {{ color: var(--s); }}
  .bar-track {{
    background: var(--inset);
    box-shadow: var(--neu-inset);
    border-radius: 999px;
    height: 10px;
    min-width: 0;
    overflow: hidden;
    padding: 1px;
  }}
  .bar {{ height: 100%; border-radius: 999px; min-width: 4px; }}
  .bar-k {{ background: linear-gradient(90deg, var(--k-grad-a), var(--k-grad-b)); box-shadow: 0 0 8px var(--k-glow); }}
  .bar-x {{ background: linear-gradient(90deg, var(--x-grad-a), var(--x-grad-b)); box-shadow: 0 0 8px var(--x-glow); }}
  .bar-l {{ background: linear-gradient(90deg, var(--l-grad-a), var(--l-grad-b)); box-shadow: 0 0 8px var(--l-glow); }}
  .bar-s {{ background: linear-gradient(90deg, var(--s-grad-a), var(--s-grad-b)); }}
  .bar-val {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.78rem;
    text-align: right;
    justify-self: end;
    white-space: nowrap;
  }}
  .bv-me {{ color: var(--text); font-weight: 600; }}
  .bv-sep {{ color: #56657c; }}
  .bv-meta {{ color: var(--muted); }}
  .bar-na {{ grid-template-columns: 68px 1fr; }}
  .bar-na-txt {{ color: #74859f; font-style: italic; font-size: 0.78rem; }}
  .ipv-cell {{
    text-align: right;
    white-space: nowrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.79rem;
    font-variant-numeric: tabular-nums;
  }}
  .ipv-line {{ margin: 6px 0; }}
  .ipv-k {{ color: var(--k); font-weight: 700; }}
  .ipv-x {{ color: var(--x); font-weight: 600; }}
  .ipv-l {{ color: var(--l); font-weight: 600; }}
  .ipv-s {{ color: var(--s); }}
  .badge-cell {{ text-align: center; white-space: nowrap; }}
  .badge {{
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.82rem;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    min-width: 82px;
    text-align: center;
    box-shadow: var(--neu-raise-sm);
    border: 1px solid transparent;
  }}
  .win-big {{ background: var(--big-bg); border-color: var(--big-border); color: var(--big-fg); }}
  .win {{ background: var(--win-bg); border-color: var(--win-border); color: var(--win-fg); }}
  .tie {{ background: var(--tie-bg); border-color: var(--tie-border); color: var(--tie-fg); }}
  .loss {{ background: var(--loss-bg); border-color: var(--loss-border); color: var(--loss-fg); }}
  .na {{ background: var(--na-bg); border-color: var(--na-border); color: var(--na-fg); font-weight: 600; }}
  .acc-cell {{ text-align: right; white-space: nowrap; }}
  .acc-line {{
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 6px;
    margin: 4px 0;
  }}
  .acc-tag {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.72rem;
    font-weight: 700;
  }}
  .acc-k {{ color: var(--k); }}
  .acc-x {{ color: var(--x); }}
  .acc-l {{ color: var(--l); }}
  .acc-muted {{ color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.78rem; }}
  .ulp-pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid transparent;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.74rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    min-width: 68px;
    text-align: center;
  }}
  .chev-cell {{ text-align: center; width: 48px; }}
  .chev-btn {{
    width: 30px;
    height: 30px;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.05);
    background: var(--surface);
    box-shadow: var(--neu-raise-sm);
    color: var(--text-soft);
    font-size: 0.9rem;
    cursor: pointer;
    transition: transform 0.15s ease, color 0.15s ease;
  }}
  .chev-btn:hover {{ color: var(--k); }}
  .data-row.open .chev-btn {{
    background: var(--inset);
    box-shadow: var(--neu-inset);
    color: var(--k);
    transform: rotate(90deg);
  }}
  .detail-row td {{
    padding: 0 12px 16px;
    border-bottom: 1px solid var(--line);
  }}
  .detail-box {{
    background: var(--inset);
    box-shadow: var(--neu-inset);
    border: 1px solid rgba(255, 255, 255, 0.035);
    border-radius: 16px;
    padding: 16px 18px 14px;
  }}
  .detail-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
  }}
  .d-card {{
    background: var(--surface);
    border: 1px solid rgba(255, 255, 255, 0.04);
    border-radius: 13px;
    padding: 13px 15px;
  }}
  .d-title {{
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 9px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--line);
  }}
  .d-kv {{
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-size: 0.78rem;
    margin: 4px 0;
    font-variant-numeric: tabular-nums;
  }}
  .d-kv span {{ color: var(--muted); }}
  .d-kv strong {{
    color: var(--text-soft);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-weight: 600;
  }}
  .detail-foot {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px 24px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--line);
    font-size: 0.78rem;
    color: var(--muted);
  }}
  .detail-foot b {{ color: var(--text-soft); }}
  .note {{ font-size: 0.9rem; color: var(--muted); line-height: 1.78; }}
  .note b {{ color: var(--text-soft); }}
  .note ul {{ padding-left: 20px; margin: 12px 0 0; }}
  .note li {{ margin-bottom: 8px; }}
  .how-badges {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 6px; }}
  @media (max-width: 720px) {{
    body {{ padding: 18px 12px 48px; }}
    header, section {{ padding: 18px 16px; border-radius: 16px; }}
    .legend-tip {{ margin-left: 0; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="hdr-left">
      <h1>{heading_html}</h1>
      <p class="sub">
        <b>CPU:</b> {html.escape(get_cpu_model())} &middot;
        <b>Build:</b> <code>{html.escape(build_desc)}</code>{xsimd_meta_html}{sleef_meta_html}{git_meta_html} &middot;
        <b>Stats:</b> median of {html.escape(runs_str)} runs ({html.escape(warmups_str)} warmups)
      </p>
    </div>
    {tier_tabs_html}
  </header>

  <div class="toolbar">
    <div class="tb-group" role="group" aria-label="Filter functions">
      <button type="button" class="pill-btn active" data-filter="all" onclick="setFilter('all')">All</button>
      <button type="button" class="pill-btn" data-filter="Wave 1" onclick="setFilter('Wave 1')">Wave 1</button>
      <button type="button" class="pill-btn" data-filter="Wave 2" onclick="setFilter('Wave 2')">Wave 2</button>
      <button type="button" class="pill-btn" data-filter="Wave 3" onclick="setFilter('Wave 3')">Wave 3</button>
      <button type="button" class="pill-btn" data-filter="loss-std" onclick="setFilter('loss-std')">Losses vs std</button>
      {xsimd_filter_btn}
      {sleef_filter_btn}
    </div>
    <div class="tb-group">
      <input type="search" class="tb-input" id="fn-search" placeholder="Search function..." oninput="applyFilters()" aria-label="Search function">
      <select class="tb-select" id="sort-sel" onchange="applySort()" aria-label="Sort rows">
        <option value="default">Sort: Default</option>
        {xsimd_sort_opt}
        {sleef_sort_opt}
        <option value="vs-std-asc">Sort: Worst vs std</option>
        <option value="ipv-desc">Sort: Highest insns/vec</option>
        <option value="ulp-desc">Sort: Highest ULP</option>
      </select>
      <button type="button" class="pill-btn" id="expand-all-btn" onclick="toggleAllDetails()">Expand all</button>
    </div>
  </div>

  <div class="legend">
    {''.join(legend_items)}
    <span class="legend-tip">Click any row for exact HW cycles, instructions, CPI, raw diff, and IQR noise</span>
  </div>

  {''.join(tier_panels_html)}

  <section class="note">
    <h2>How to read this report</h2>
    <div class="how-badges">
      <span class="badge win-big">2.00×+ ▲</span>
      <span class="badge win">1.05–1.99× ▲</span>
      <span class="badge tie">0.95–1.04× =</span>
      <span class="badge loss">&lt;0.95× ▼</span>
      <span class="badge na">N/A</span>
    </div>
    <ul>
      <li><b>Progressive detail:</b> Default rows show only the metrics needed to compare speed, instruction efficiency, and accuracy at a glance. Click any row (or <b>Expand all</b>) to open the exact <code>perf_event_open</code> hardware cycles, retired instructions, CPI, <code>max_abs_diff</code>, and noise breakdown.</li>
      <li><b>L2 Compute vs Streaming:</b> Switching dataset size separates pure compute cost (<code>16K</code> fits in L2 cache) from memory bandwidth effects (<code>524K</code> streams 2–4 MiB).</li>
      <li><b>insns/vec:</b> Retired user-space hardware instructions divided by vector count (<code>N / width</code>). Lower means leaner kernels.</li>
      <li><b>TSC <code>cy/el</code> vs HW PMU:</b> <code>cy/el</code> is serialized invariant reference TSC cycles per element; the detail drawer shows true unhalted user-space hardware core cycles, instructions, and <code>CPI = cycles / instructions</code>.</li>
      <li><b>Accuracy (max ULP):</b> Subnormal-aware floating-point step distance from <code>std::*</code> across the benchmark array. <code>0–1 ULP</code> is ideal; strict IEEE-754 accuracy is verified separately against 256-bit MPFR.</li>
      <li>All backends compile in the same translation unit with strict IEEE-754 flags (<code>-fno-fast-math -ffp-contract=off</code>) and rotate run order across {html.escape(runs_str)} runs.</li>
      {xsimd_notes_html}
      {sleef_notes_html}
      {raw_meta_note}
    </ul>
  </section>
</div>
<script>
const CFG = {meta_json};
let curTier = CFG.defaultTier;
let curFilter = 'all';
let allExpanded = false;

function setTier(tier) {{
  curTier = tier;
  document.querySelectorAll('.tier-btn').forEach(b => b.classList.toggle('active', b.dataset.tier === tier));
  document.querySelectorAll('.tier-panel').forEach(p => p.hidden = (p.dataset.tier !== tier));
  applyFilters();
  applySort();
}}

function setFilter(flt) {{
  curFilter = flt;
  document.querySelectorAll('.pill-btn[data-filter]').forEach(b => b.classList.toggle('active', b.dataset.filter === flt));
  applyFilters();
}}

function toggleDetail(id, rowEl) {{
  const d = document.getElementById(id);
  if (!d) return;
  const open = d.hidden;
  d.hidden = !open;
  rowEl.classList.toggle('open', open);
  const btn = rowEl.querySelector('.chev-btn');
  if (btn) btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}}

function toggleAllDetails() {{
  allExpanded = !allExpanded;
  const btn = document.getElementById('expand-all-btn');
  btn.classList.toggle('active', allExpanded);
  btn.textContent = allExpanded ? 'Collapse all' : 'Expand all';
  const panel = document.querySelector('.tier-panel:not([hidden])');
  if (!panel) return;
  panel.querySelectorAll('tr.data-row').forEach(r => {{
    if (r.hidden) return;
    const d = document.getElementById(r.dataset.detail);
    if (!d) return;
    d.hidden = !allExpanded;
    r.classList.toggle('open', allExpanded);
    const cb = r.querySelector('.chev-btn');
    if (cb) cb.setAttribute('aria-expanded', allExpanded ? 'true' : 'false');
  }});
}}

function applyFilters() {{
  const q = (document.getElementById('fn-search').value || '').trim().toLowerCase();
  const panel = document.querySelector('.tier-panel:not([hidden])');
  if (!panel) return;
  panel.querySelectorAll('section.tbl-section').forEach(sec => {{
    let visible = 0;
    sec.querySelectorAll('tr.data-row').forEach(r => {{
      const name = r.dataset.name || '';
      const grp = r.dataset.group || '';
      const vsStd = parseFloat(r.dataset.vsStd);
      const vsX = parseFloat(r.dataset.vsX);
      const vsSl = parseFloat(r.dataset.vsSl);
      let ok = !q || name.includes(q) || grp.toLowerCase().includes(q);
      if (ok && curFilter === 'Wave 1') ok = (grp === 'Wave 1');
      else if (ok && curFilter === 'Wave 2') ok = (grp === 'Wave 2');
      else if (ok && curFilter === 'Wave 3') ok = (grp === 'Wave 3');
      else if (ok && curFilter === 'loss-std') ok = (vsStd < 1.0);
      else if (ok && curFilter === 'slow-x') ok = (vsX < 0.8);
      else if (ok && curFilter === 'slow-sl') ok = (vsSl < 0.8);
      r.hidden = !ok;
      const d = document.getElementById(r.dataset.detail);
      if (d && !ok) {{
        d.hidden = true;
        r.classList.remove('open');
      }} else if (d && ok && allExpanded) {{
        d.hidden = false;
        r.classList.add('open');
      }}
      if (ok) visible++;
    }});
    sec.hidden = (visible === 0);
  }});
}}

function applySort() {{
  const mode = document.getElementById('sort-sel').value;
  const panel = document.querySelector('.tier-panel:not([hidden])');
  if (!panel) return;
  panel.querySelectorAll('tbody').forEach(tb => {{
    const pairs = [];
    tb.querySelectorAll('tr.data-row').forEach(r => {{
      pairs.push([r, document.getElementById(r.dataset.detail)]);
    }});
    pairs.sort((a, b) => {{
      const ra = a[0], rb = b[0];
      if (mode === 'vs-x-asc') return parseFloat(ra.dataset.vsX) - parseFloat(rb.dataset.vsX);
      if (mode === 'vs-sl-asc') return parseFloat(ra.dataset.vsSl) - parseFloat(rb.dataset.vsSl);
      if (mode === 'vs-std-asc') return parseFloat(ra.dataset.vsStd) - parseFloat(rb.dataset.vsStd);
      if (mode === 'ipv-desc') return parseFloat(rb.dataset.ipv) - parseFloat(ra.dataset.ipv);
      if (mode === 'ulp-desc') return parseFloat(rb.dataset.ulp) - parseFloat(ra.dataset.ulp);
      return parseInt(ra.dataset.idx, 10) - parseInt(rb.dataset.idx, 10);
    }});
    pairs.forEach(([r, d]) => {{
      tb.appendChild(r);
      if (d) tb.appendChild(d);
    }});
  }});
}}
</script>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")
    mode = "4-way" if four_way else ("3-way" if three_way else "2-way")
    print(f"Wrote {out_path} ({len(all_rows)} rows, {len(tier_order)} tier(s), {mode})")


if __name__ == "__main__":
    main()
