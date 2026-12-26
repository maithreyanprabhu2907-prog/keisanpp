#!/usr/bin/env python3
"""Generate a self-contained benchmark dashboard from regression_bench CSV history."""

from __future__ import annotations

import argparse
import csv
import html
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "benchmark_history.csv"
DEFAULT_OUT = REPO_ROOT / "benchmark-report.html"

INTEGRITY_METRICS = {
    "MUTATION_OK",
    "IMPOSSIBLE_COUNT",
    "UNSTABLE_FAIL_COUNT",
    "FLOOR_FAIL_COUNT",
}

MODE_LABELS = {
    "full": "Full Run",
    "quick": "Quick Run",
}

# category, description
METRIC_META = {
    "PEAK_GFLOPS": ("Calibration", "FMA hardware peak"),
    "PEAK_COPY_GBPS": ("Calibration", "STREAM copy"),
    "STREAM_TRIAD_GBPS": ("Memory / STREAM", "a + 2b -> c"),
    "STREAM_NON_TEMPORAL_GBPS": ("Memory / STREAM", "assign_stream"),
    "STREAM_AXPY_GBPS": ("Memory / STREAM", "b += 3a"),
    "DOT_GBPS": ("Reductions", "1 thread"),
    "DOT_PAR_GBPS": ("Reductions", "OpenMP parallel"),
    "DOT_REPRO_GBPS": ("Reductions", "bit-reproducible"),
    "DOT_DET_GBPS": ("Reductions", "deterministic"),
    "MATVEC_NP10_GFLOPS": ("Dense matvec", "runtime cols, Np=10"),
    "MATVEC_FIXED_NP10_GFLOPS": ("Dense matvec", "compile-time cols, Np=10"),
    "MATVEC_NP20_GFLOPS": ("Dense matvec", "runtime cols, Np=20"),
    "MATVEC_FIXED_NP20_GFLOPS": ("Dense matvec", "compile-time cols, Np=20"),
    "MATVEC_NP36_GFLOPS": ("Dense matvec", "runtime cols, Np=36"),
    "MATVEC_FIXED_NP36_GFLOPS": ("Dense matvec", "compile-time cols, Np=36"),
    "MATVEC_NP64_GFLOPS": ("Dense matvec", "runtime cols, Np=64"),
    "MATVEC_FIXED_NP64_GFLOPS": ("Dense matvec", "compile-time cols, Np=64"),
    "SF_N4_GFLOPS": ("Tensor contraction", "sum-factorized, N=4"),
    "SF_N4_DENSE_GFLOPS": ("Tensor contraction", "dense matvec, N=4"),
    "SF_N4_SPEEDUP": ("Tensor contraction", "dense / sum-factorized, N=4"),
    "SF_N6_GFLOPS": ("Tensor contraction", "sum-factorized, N=6"),
    "SF_N6_DENSE_GFLOPS": ("Tensor contraction", "dense matvec, N=6"),
    "SF_N6_SPEEDUP": ("Tensor contraction", "dense / sum-factorized, N=6"),
    "SOLVE4_MELEM_S": ("Batched solve", "batched 4x4"),
    "SOLVE4_GFLOPS": ("Batched solve", "gemm-equivalent 4x4"),
    "SOLVE3_MELEM_S": ("Batched solve", "batched 3x3"),
    "SOLVE6_MELEM_S": ("Batched solve", "batched 6x6"),
}

CATEGORY_ORDER = [
    "Calibration",
    "Memory / STREAM",
    "Reductions",
    "Dense matvec",
    "Tensor contraction",
    "Batched solve",
    "Other",
]
METRIC_ORDER = {name: index for index, name in enumerate(METRIC_META)}


@dataclass
class Run:
    timestamp: str
    mode: str
    threads: str
    openmp: str
    metrics: dict[str, dict[str, object]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return display_timestamp(self.timestamp)


def display_timestamp(timestamp: str) -> str:
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        return parsed.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return timestamp


def load_runs(csv_path: Path) -> list[Run]:
    runs: dict[tuple[str, str, str, str], Run] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "timestamp",
            "mode",
            "threads",
            "openmp",
            "metric",
            "value",
            "unit",
            "spread",
            "status",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}")
        for line_no, row in enumerate(reader, start=2):
            if not row or not row.get("timestamp"):
                continue
            try:
                value = float(row["value"])
                spread = float(row["spread"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"line {line_no}: invalid numeric value") from exc
            key = (
                row["timestamp"],
                row["mode"],
                row["threads"],
                row["openmp"],
            )
            run = runs.get(key)
            if run is None:
                run = Run(
                    timestamp=row["timestamp"],
                    mode=row["mode"],
                    threads=row["threads"],
                    openmp=row["openmp"],
                )
                runs[key] = run
            run.metrics[row["metric"]] = {
                "value": value,
                "unit": row["unit"],
                "spread": spread,
                "status": row["status"] or "OK",
            }
    result = list(runs.values())
    result.sort(key=lambda run: (run.timestamp, run.mode))
    if not result:
        raise ValueError("CSV contains no benchmark rows")
    return result


def format_value(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 100:
        return f"{value:,.1f}"
    if magnitude >= 10:
        return f"{value:,.2f}"
    if magnitude >= 1:
        return f"{value:,.3f}"
    if magnitude >= 0.01:
        return f"{value:,.4f}"
    return f"{value:.3g}"


def pct_change(latest: float, previous: float | None) -> float | None:
    if previous is None or previous == 0:
        return None
    return (latest - previous) / abs(previous) * 100.0


def delta_badge(change: float | None) -> str:
    if change is None:
        return '<span class="delta flat">—</span>'
    if change > 0.05:
        cls, symbol = "up", "▲"
    elif change < -0.05:
        cls, symbol = "down", "▼"
    else:
        cls, symbol = "flat", "•"
    return f'<span class="delta {cls}">{symbol} {change:+.1f}%</span>'


def status_badge(status: str) -> str:
    tokens = [token for token in status.split(";") if token]
    if not tokens or tokens == ["OK"]:
        return '<span class="badge ok">OK</span>'
    label = " · ".join(tokens)
    cls = "fail" if any("FAIL" in token or "IMPOSSIBLE" in token or "FLOOR" in token for token in tokens) else "warn"
    return f'<span class="badge {cls}">{html.escape(label)}</span>'


def sparkline(values: list[float]) -> str:
    if len(values) < 2:
        return '<span class="muted">—</span>'
    width, height, pad = 104, 26, 3
    low, high = min(values), max(values)
    span = high - low
    points = []
    for index, value in enumerate(values):
        x = pad + index * (width - 2 * pad) / (len(values) - 1)
        y = pad + (1.0 - (value - low) / span) * (height - 2 * pad) if span > 0 else height / 2
        points.append((x, y))
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    last_x, last_y = points[-1]
    title = html.escape(
        " → ".join(format_value(value) for value in values[-6:])
    )
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="history trend"><title>{title}</title>'
        f'<polyline points="{coords}" fill="none" stroke="currentColor" '
        f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
        f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="2.6" fill="currentColor"/></svg>'
    )


def relative_bars(previous: float | None, latest: float | None) -> str:
    if latest is None:
        return '<span class="muted">—</span>'
    scale = max(abs(latest), abs(previous or 0.0))
    if scale <= 0:
        return '<span class="muted">—</span>'
    latest_width = min(100.0, abs(latest) / scale * 100.0)
    previous_width = min(100.0, abs(previous) / scale * 100.0) if previous is not None else 0.0
    previous_bar = (
        f'<div class="bar prev" style="width:{previous_width:.1f}%"></div>'
        if previous is not None
        else ""
    )
    return (
        '<div class="bars">'
        f'{previous_bar}'
        f'<div class="bar latest" style="width:{latest_width:.1f}%"></div>'
        "</div>"
    )


def integrity(run: Run) -> tuple[bool, str]:
    metrics = run.metrics

    def metric_value(name: str, default: float) -> float:
        item = metrics.get(name)
        return float(item["value"]) if item is not None else default

    mutation = metric_value("MUTATION_OK", 1.0)
    impossible = metric_value("IMPOSSIBLE_COUNT", 0.0)
    unstable = metric_value("UNSTABLE_FAIL_COUNT", 0.0)
    floor = metric_value("FLOOR_FAIL_COUNT", 0.0)
    ok = mutation >= 1.0 and impossible == 0.0 and unstable == 0.0 and floor == 0.0
    detail = (
        f"MUTATION={'OK' if mutation >= 1.0 else 'FAIL'} · "
        f"IMPOSSIBLE={impossible:.0f} · UNSTABLE_FAIL={unstable:.0f} · FLOOR_FAIL={floor:.0f}"
    )
    return ok, detail


def mode_runs(runs: list[Run]) -> dict[str, list[Run]]:
    grouped: dict[str, list[Run]] = {}
    for run in sorted(runs, key=lambda item: item.timestamp):
        grouped.setdefault(run.mode, []).append(run)
    return grouped


def ordered_metrics(metric_names: set[str]) -> list[str]:
    return sorted(
        metric_names,
        key=lambda name: (METRIC_ORDER.get(name, len(METRIC_ORDER)), name),
    )


def render_integrity(run: Run) -> str:
    ok, detail = integrity(run)
    cls = "ok" if ok else "fail"
    label = "PASS" if ok else "FAIL"
    return (
        f'<div class="integrity {cls}">'
        f'<span class="badge {cls}">{label}</span>'
        f'<span>{html.escape(detail)}</span></div>'
    )


def render_metric_rows(
    mode_runs_list: list[Run], latest: Run, previous: Run | None
) -> str:
    metric_names = set(latest.metrics)
    if previous is not None:
        metric_names |= set(previous.metrics)
    metric_names -= INTEGRITY_METRICS

    by_category: dict[str, list[str]] = {}
    for name in ordered_metrics(metric_names):
        category = METRIC_META.get(name, ("Other", name))[0]
        by_category.setdefault(category, []).append(name)

    rows: list[str] = []
    for category in CATEGORY_ORDER:
        names = by_category.get(category)
        if not names:
            continue
        rows.append(
            f'<tr class="group"><td colspan="7">{html.escape(category)}</td></tr>'
        )
        for name in names:
            latest_item = latest.metrics.get(name)
            previous_item = previous.metrics.get(name) if previous else None
            description = METRIC_META.get(name, ("Other", name))[1]
            unit = str((latest_item or previous_item or {}).get("unit", ""))
            latest_value = float(latest_item["value"]) if latest_item else None
            previous_value = float(previous_item["value"]) if previous_item else None
            change = (
                pct_change(latest_value, previous_value)
                if latest_value is not None
                else None
            )
            history = [
                float(run.metrics[name]["value"])
                for run in mode_runs_list
                if name in run.metrics
            ]
            if latest_item is not None:
                latest_cell = (
                    f'<span class="num strong">{format_value(latest_value)}</span>'
                    f' <span class="unit">{html.escape(unit)}</span>'
                )
                spread = float(latest_item["spread"])
                status = str(latest_item["status"])
                stability_cell = (
                    f'<div class="spread">spread {spread:.2f}</div>'
                    f"{status_badge(status)}"
                )
            else:
                latest_cell = '<span class="muted">—</span>'
                stability_cell = '<span class="muted">—</span>'

            if previous_item is not None:
                previous_cell = (
                    f'<span class="num">{format_value(previous_value)}</span>'
                    f' <span class="unit">{html.escape(unit)}</span>'
                )
            else:
                previous_cell = '<span class="muted">—</span>'

            rows.append(
                f'<tr data-metric="{html.escape(name)}">'
                f'<td><div class="metric-name">{html.escape(name)}</div>'
                f'<div class="metric-desc">{html.escape(description)}</div></td>'
                f'<td class="right">{previous_cell}</td>'
                f'<td class="right">{latest_cell}</td>'
                f'<td class="right">{delta_badge(change)}</td>'
                f'<td>{relative_bars(previous_value, latest_value)}</td>'
                f'<td>{stability_cell}</td>'
                f'<td class="trend">{sparkline(history)}</td>'
                "</tr>"
            )
    return "\n".join(rows)


def render_panel(mode: str, runs_for_mode: list[Run], active: bool) -> str:
    latest = runs_for_mode[-1]
    previous = runs_for_mode[-2] if len(runs_for_mode) >= 2 else None
    title = MODE_LABELS.get(mode, mode.title())
    hidden_attr = "" if active else " hidden"
    if previous is None:
        comparison_chip = '<span class="chip muted-chip">Previous: none yet</span>'
        note = (
            f'<div class="note">No previous <code>{html.escape(mode)}</code> run yet. '
            "Run the benchmark again in this mode to populate the comparison.</div>"
        )
    else:
        comparison_chip = (
            f'<span class="chip">Previous: <strong>{html.escape(previous.label)}</strong></span>'
        )
        note = (
            '<div class="note"><strong>Delta</strong> = latest vs previous; positive is faster '
            "for every throughput or speedup metric. Outer-quartile spread above 1.5 is flagged "
            "UNSTABLE.</div>"
        )
    rows = render_metric_rows(runs_for_mode, latest, previous)
    return f"""
<section class="panel" data-mode="{html.escape(mode)}"{hidden_attr}>
  <div class="panel-head">
    <div>
      <h2>{html.escape(title)}</h2>
      <div class="panel-sub">{len(runs_for_mode)} recorded run(s) for this mode</div>
    </div>
    <div class="chips">
      <span class="chip">Latest: <strong>{html.escape(latest.label)}</strong></span>
      {comparison_chip}
      <span class="chip">{html.escape(latest.threads)} threads</span>
      <span class="chip">OpenMP={html.escape(latest.openmp)}</span>
    </div>
  </div>
  {render_integrity(latest)}
  {note}
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Benchmark</th>
          <th class="right">Previous</th>
          <th class="right">Latest</th>
          <th class="right">Change</th>
          <th>Relative</th>
          <th>Stability</th>
          <th>Trend</th>
        </tr>
      </thead>
      <tbody>
        {rows}
      </tbody>
    </table>
  </div>
</section>"""


def summary_counts(latest: Run, previous: Run | None) -> tuple[int, int]:
    if previous is None:
        return 0, 0
    improved = regressed = 0
    for name, item in latest.metrics.items():
        if name in INTEGRITY_METRICS or name not in previous.metrics:
            continue
        change = pct_change(float(item["value"]), float(previous.metrics[name]["value"]))
        if change is None:
            continue
        if change > 0.5:
            improved += 1
        elif change < -0.5:
            regressed += 1
    return improved, regressed


def render_dashboard(runs: list[Run], csv_label: str) -> str:
    grouped = mode_runs(runs)
    latest_overall = runs[-1]
    latest_by_mode = {mode: items[-1] for mode, items in grouped.items()}
    previous_by_mode = {
        mode: items[-2] if len(items) >= 2 else None for mode, items in grouped.items()
    }
    active_mode = latest_overall.mode
    if active_mode not in grouped:
        active_mode = next(iter(grouped))
    improved, regressed = summary_counts(
        latest_overall, previous_by_mode.get(latest_overall.mode)
    )
    latest_ok, _ = integrity(latest_overall)
    previous = previous_by_mode.get(latest_overall.mode)
    previous_text = previous.label if previous else "No previous run"
    tabs = "".join(
        f'<button class="mode-tab{" active" if mode == active_mode else ""}" '
        f'type="button" data-mode="{html.escape(mode)}">'
        f'{html.escape(MODE_LABELS.get(mode, mode.title()))}'
        f'<span class="tab-count">{len(items)}</span></button>'
        for mode, items in grouped.items()
    )
    panels = "".join(
        render_panel(mode, items, mode == active_mode) for mode, items in grouped.items()
    )
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    integrity_class = "good" if latest_ok else "bad"
    integrity_value = "ALL PASS" if latest_ok else "CHECK FAILED"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>keisan++ Benchmark Dashboard</title>
<style>
:root {{
  --bg: #090e1c;
  --panel: rgba(18, 27, 52, 0.88);
  --panel-2: #0d1630;
  --line: rgba(112, 138, 201, 0.22);
  --text: #edf2ff;
  --muted: #93a4c9;
  --accent: #7c9cff;
  --accent-2: #46d39a;
  --good: #46d39a;
  --bad: #ff7a90;
  --warn: #ffcc66;
  --track: #070d1c;
}}
* {{ box-sizing: border-box; }}
html {{ color-scheme: dark; }}
body {{
  margin: 0;
  min-height: 100vh;
  color: var(--text);
  font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  background:
    radial-gradient(1100px 600px at 12% -10%, rgba(75, 112, 255, 0.32), transparent 55%),
    radial-gradient(900px 500px at 90% 0%, rgba(70, 211, 154, 0.13), transparent 50%),
    var(--bg);
}}
.wrap {{ max-width: 1320px; margin: 0 auto; padding: 34px 24px 64px; }}
.hero {{ display: flex; justify-content: space-between; gap: 24px; align-items: flex-end; flex-wrap: wrap; margin-bottom: 24px; }}
.eyebrow {{ color: var(--accent); text-transform: uppercase; letter-spacing: .16em; font-size: 11px; font-weight: 700; }}
h1 {{ margin: 6px 0 4px; font-size: clamp(28px, 4vw, 42px); letter-spacing: -.03em; line-height: 1.05; }}
h1 span {{ background: linear-gradient(90deg, #8aa8ff, #46d39a); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.sub {{ margin: 0; color: var(--muted); }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: #080e1d; border: 1px solid var(--line); padding: 1px 6px; border-radius: 6px; font-size: 12px; }}
.hero-meta {{ display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }}
.chips {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.chip {{
  display: inline-flex; align-items: center; gap: 5px;
  background: var(--panel); border: 1px solid var(--line); border-radius: 999px;
  padding: 6px 11px; color: #c7d3ef; font-size: 12px; white-space: nowrap;
}}
.chip strong {{ color: var(--text); }}
.muted-chip {{ color: var(--muted); }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }}
.card {{
  background: linear-gradient(180deg, rgba(255,255,255,.035), transparent), var(--panel);
  border: 1px solid var(--line); border-radius: 16px; padding: 16px 18px;
  box-shadow: 0 10px 30px rgba(0,0,0,.18);
}}
.card .k {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; }}
.card .v {{ margin-top: 5px; font-size: 21px; font-weight: 750; letter-spacing: -.02em; }}
.card .n {{ color: var(--muted); font-size: 12px; margin-top: 3px; overflow-wrap: anywhere; }}
.card.good {{ border-color: rgba(70, 211, 154, .35); }}
.card.good .v {{ color: var(--good); }}
.card.bad {{ border-color: rgba(255, 122, 144, .4); }}
.card.bad .v {{ color: var(--bad); }}
.card.warn .v {{ color: var(--warn); }}
.tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 18px 0 14px; }}
.mode-tab {{
  appearance: none; cursor: pointer; color: var(--muted); background: var(--panel);
  border: 1px solid var(--line); border-radius: 12px; padding: 10px 14px;
  font: inherit; font-weight: 650; display: inline-flex; align-items: center; gap: 8px;
  transition: .18s ease;
}}
.mode-tab:hover {{ color: var(--text); border-color: rgba(124, 156, 255, .5); }}
.mode-tab.active {{ color: var(--text); border-color: var(--accent); background: linear-gradient(180deg, rgba(124,156,255,.18), rgba(124,156,255,.07)); box-shadow: 0 0 0 3px rgba(124,156,255,.08); }}
.tab-count {{ background: #080e1d; border-radius: 999px; padding: 1px 7px; font-size: 11px; color: var(--muted); }}
.panel {{
  background: var(--panel); border: 1px solid var(--line); border-radius: 18px;
  padding: 20px; box-shadow: 0 18px 50px rgba(0,0,0,.22);
}}
.panel-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; margin-bottom: 14px; }}
h2 {{ margin: 0; font-size: 20px; letter-spacing: -.01em; }}
.panel-sub {{ color: var(--muted); font-size: 12px; margin-top: 3px; }}
.integrity {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; padding: 10px 12px; border-radius: 12px; background: var(--panel-2); border: 1px solid var(--line); color: var(--muted); font-size: 12px; margin-bottom: 12px; }}
.integrity.ok {{ border-color: rgba(70,211,154,.25); }}
.integrity.fail {{ border-color: rgba(255,122,144,.4); color: #ffd1da; }}
.note {{ margin: 12px 0; padding: 11px 13px; border-radius: 12px; background: rgba(124, 156, 255, .07); border: 1px solid rgba(124, 156, 255, .22); color: #cbd7f2; font-size: 12.5px; }}
.table-wrap {{ overflow-x: auto; margin-top: 8px; }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th {{ text-align: left; padding: 8px 8px; border-bottom: 1px solid var(--line); color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: .1em; white-space: nowrap; }}
td {{ padding: 10px 8px; border-bottom: 1px solid rgba(112, 138, 201, .12); vertical-align: middle; }}
tr:last-child td {{ border-bottom: 0; }}
tr.group td {{ padding: 16px 8px 7px; color: var(--accent); font-size: 11px; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; border-bottom: 0; }}
tr:not(.group):hover td {{ background: rgba(124, 156, 255, .045); }}
.right {{ text-align: right; white-space: nowrap; }}
.num {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; }}
.strong {{ font-size: 14px; font-weight: 750; }}
.unit {{ color: var(--muted); font-size: 10.5px; }}
.metric-name {{ font-weight: 650; color: #e5ecff; }}
.metric-desc {{ color: var(--muted); font-size: 11.5px; margin-top: 1px; }}
.delta {{ display: inline-flex; align-items: center; padding: 3px 8px; border-radius: 999px; font-family: ui-monospace, Menlo, monospace; font-size: 11.5px; font-weight: 750; }}
.delta.up {{ color: var(--good); background: rgba(70,211,154,.11); }}
.delta.down {{ color: var(--bad); background: rgba(255,122,144,.11); }}
.delta.flat {{ color: var(--muted); background: rgba(147,164,201,.09); }}
.badge {{ display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px; font-size: 9.5px; font-weight: 800; letter-spacing: .07em; white-space: nowrap; }}
.badge.ok {{ color: var(--good); background: rgba(70,211,154,.12); border: 1px solid rgba(70,211,154,.25); }}
.badge.warn {{ color: var(--warn); background: rgba(255,204,102,.12); border: 1px solid rgba(255,204,102,.28); }}
.badge.fail {{ color: var(--bad); background: rgba(255,122,144,.12); border: 1px solid rgba(255,122,144,.3); }}
.spread {{ color: var(--muted); font-size: 11px; margin-bottom: 4px; white-space: nowrap; }}
.bars {{ display: flex; flex-direction: column; gap: 4px; min-width: 110px; }}
.bar {{ height: 6px; border-radius: 999px; }}
.bar.prev {{ background: #34436b; }}
.bar.latest {{ background: linear-gradient(90deg, #4269de, #7c9cff); }}
.spark {{ color: var(--accent); width: 104px; height: 26px; display: block; }}
.muted {{ color: var(--muted); }}
.trend {{ width: 112px; }}
footer {{ color: var(--muted); font-size: 12px; text-align: center; margin-top: 28px; }}
@media (max-width: 720px) {{
  .wrap {{ padding: 22px 14px 44px; }}
  .panel {{ padding: 15px; }}
  .hero-meta {{ justify-content: flex-start; }}
}}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div>
      <div class="eyebrow">keisan++ performance telemetry</div>
      <h1>Benchmark <span>Dashboard</span></h1>
      <p class="sub">Latest vs previous run per mode · parsed from <code>{html.escape(csv_label)}</code></p>
    </div>
    <div class="hero-meta">
      <span class="chip">Latest: <strong>{html.escape(latest_overall.label)}</strong></span>
      <span class="chip">{html.escape(MODE_LABELS.get(latest_overall.mode, latest_overall.mode.title()))}</span>
      <span class="chip">{html.escape(latest_overall.threads)} threads</span>
      <span class="chip">OpenMP={html.escape(latest_overall.openmp)}</span>
    </div>
  </header>

  <div class="cards">
    <div class="card">
      <div class="k">Latest run</div>
      <div class="v">{html.escape(latest_overall.label)}</div>
      <div class="n">{html.escape(latest_overall.mode)} · {html.escape(latest_overall.threads)} threads · OpenMP={html.escape(latest_overall.openmp)}</div>
    </div>
    <div class="card">
      <div class="k">Previous run (same mode)</div>
      <div class="v">{html.escape(previous_text)}</div>
      <div class="n">{len(runs)} total recorded run(s)</div>
    </div>
    <div class="card">
      <div class="k">Latest comparison</div>
      <div class="v">{improved} improved · {regressed} regressed</div>
      <div class="n">Threshold: ±0.5% change vs previous</div>
    </div>
    <div class="card {integrity_class}">
      <div class="k">Latest integrity</div>
      <div class="v">{integrity_value}</div>
      <div class="n">{html.escape(integrity(latest_overall)[1])}</div>
    </div>
  </div>

  <nav class="tabs" role="tablist" aria-label="Benchmark mode">
    {tabs}
  </nav>
  {panels}
  <footer>Generated {generated} · regenerate with <code>python3 benchmarks/benchmark_dashboard.py</code></footer>
</div>
<script>
(function () {{
  var tabs = Array.prototype.slice.call(document.querySelectorAll(".mode-tab"));
  var panels = Array.prototype.slice.call(document.querySelectorAll(".panel"));
  function select(mode) {{
    tabs.forEach(function (tab) {{
      var active = tab.dataset.mode === mode;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    }});
    panels.forEach(function (panel) {{
      panel.hidden = panel.dataset.mode !== mode;
    }});
  }}
  tabs.forEach(function (tab) {{
    tab.addEventListener("click", function () {{ select(tab.dataset.mode); }});
  }});
}})();
</script>
</body>
</html>
"""


def self_test() -> int:
    header = "timestamp,mode,threads,openmp,metric,value,unit,spread,status\n"
    first = (
        "2026-12-21T10:00:00.000Z,quick,12,1,PEAK_GFLOPS,100,GFLOPS,1.00,OK\n"
        "2026-12-21T10:00:00.000Z,quick,12,1,MATVEC_NP64_GFLOPS,40,GFLOPS,1.00,OK\n"
        "2026-12-21T10:00:00.000Z,quick,12,1,MUTATION_OK,1,bool,0,OK\n"
        "2026-12-21T10:00:00.000Z,quick,12,1,IMPOSSIBLE_COUNT,0,count,0,OK\n"
    )
    second = (
        "2026-12-21T11:00:00.000Z,quick,12,1,PEAK_GFLOPS,110,GFLOPS,1.00,OK\n"
        "2026-12-21T11:00:00.000Z,quick,12,1,MATVEC_NP64_GFLOPS,30,GFLOPS,1.00,OK\n"
        "2026-12-21T11:00:00.000Z,quick,12,1,MUTATION_OK,1,bool,0,OK\n"
        "2026-12-21T11:00:00.000Z,quick,12,1,IMPOSSIBLE_COUNT,0,count,0,OK\n"
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        csv_path = Path(temp_dir) / "history.csv"
        csv_path.write_text(header + first + second, encoding="utf-8")
        runs = load_runs(csv_path)
        if len(runs) != 2:
            raise AssertionError(f"expected 2 runs, got {len(runs)}")
        output = render_dashboard(runs, "history.csv")
        for expected in ("PEAK_GFLOPS", "+10.0%", "MATVEC_NP64_GFLOPS", "-25.0%", "data-mode=\"quick\""):
            if expected not in output:
                raise AssertionError(f"dashboard missing {expected!r}")
        csv_path.write_text(header + first, encoding="utf-8")
        output = render_dashboard(load_runs(csv_path), "history.csv")
        if "No previous" not in output:
            raise AssertionError("single-run dashboard missing no-previous notice")
    print("benchmark dashboard self-test: OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render the latest/previous benchmark dashboard from CSV history."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="benchmark history CSV")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output HTML path")
    parser.add_argument("--self-test", action="store_true", help="run internal checks and exit")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    try:
        runs = load_runs(args.csv)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        csv_label = str(args.csv.resolve().relative_to(REPO_ROOT))
    except ValueError:
        csv_label = str(args.csv)
    output = render_dashboard(runs, csv_label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")
    print(f"Wrote {args.out} from {len(runs)} recorded run(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
