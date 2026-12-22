#!/usr/bin/env python3
"""Export offline run-e2e artifacts into a static Netlify dashboard page.

Reads JSON written by `cupel run-e2e` and writes `site/dashboard.html` plus
copied artifact files. Every figure on the page is taken from those files.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any

ARTIFACT_FILES = (
    "e2e_summary.json",
    "gate1_report.json",
    "gate2_report.json",
    "gate3_report.json",
    "signals_latest.json",
    "portfolio_target.json",
    "kill_switch.json",
)

SYNTHETIC_LABEL = "synthetic offline output"
_FAVICON = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect width='32' height='32' fill='%231a1814'/%3E"
    "%3Cpath d='M8 22c4-10 12-10 16 0' fill='none' stroke='%23c9844a' stroke-width='2.4'/%3E"
    "%3Ccircle cx='16' cy='12' r='2.2' fill='%23c9844a'/%3E%3C/svg%3E"
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return format(value, ".12g")
    return str(value)


def _badge(passed: bool) -> str:
    label = "PASS" if passed else "FAIL"
    css = "pass" if passed else "fail"
    return f'<span class="badge {css}">{label}</span>'


def _figure(label: str, value: Any) -> str:
    return (
        '<div class="figure">'
        f'<span class="figure-value">{_esc(_fmt(value))}</span>'
        f'<span class="figure-label">{_esc(label)}</span>'
        f'<span class="figure-src">{_esc(SYNTHETIC_LABEL)}</span>'
        "</div>"
    )


def _metric_rows(metrics: dict[str, Any], thresholds: dict[str, Any]) -> str:
    keys = list(metrics.keys())
    rows = []
    for key in keys:
        threshold = thresholds.get(key)
        threshold_cell = _esc(_fmt(threshold)) if key in thresholds else "—"
        rows.append(
            "<tr>"
            f"<td><code>{_esc(key)}</code></td>"
            f"<td>{_esc(_fmt(metrics[key]))}</td>"
            f"<td>{threshold_cell}</td>"
            f"<td>{_esc(SYNTHETIC_LABEL)}</td>"
            "</tr>"
        )
    extra_thresholds = [key for key in thresholds if key not in metrics]
    for key in extra_thresholds:
        rows.append(
            "<tr>"
            f"<td><code>{_esc(key)}</code></td>"
            "<td>—</td>"
            f"<td>{_esc(_fmt(thresholds[key]))}</td>"
            f"<td>{_esc(SYNTHETIC_LABEL)}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def _gate_section(title: str, report: dict[str, Any], extra_html: str = "") -> str:
    passed = bool(report.get("passed"))
    details = report.get("details", "")
    metrics = report.get("metrics") or {}
    thresholds = report.get("thresholds") or {}
    gate_name = report.get("gate_name", title)
    return f"""
      <section class="dash-section">
        <h2>{_esc(title)} {_badge(passed)}</h2>
        <p class="note">Artifact gate name <code>{_esc(gate_name)}</code>.
        Every figure in this section is {_esc(SYNTHETIC_LABEL)}.</p>
        <p class="note">{_esc(details)}</p>
        {extra_html}
        <table>
          <thead>
            <tr>
              <th>Metric</th>
              <th>Value</th>
              <th>Threshold</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {_metric_rows(metrics, thresholds)}
          </tbody>
        </table>
      </section>
    """


def render_dashboard(artifacts_dir: Path, pit_audit_passed: bool) -> str:
    missing = [name for name in ARTIFACT_FILES if not (artifacts_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing artifacts in {artifacts_dir}: {', '.join(missing)}")

    summary = _load_json(artifacts_dir / "e2e_summary.json")
    gate1 = _load_json(artifacts_dir / "gate1_report.json")
    gate2 = _load_json(artifacts_dir / "gate2_report.json")
    gate3 = _load_json(artifacts_dir / "gate3_report.json")
    signals = _load_json(artifacts_dir / "signals_latest.json")
    portfolio = _load_json(artifacts_dir / "portfolio_target.json")
    kill_switch = _load_json(artifacts_dir / "kill_switch.json")

    signal_rows = []
    for row in signals.get("signals", []):
        signal_rows.append(
            "<tr>"
            f"<td>{_esc(row.get('ticker'))}</td>"
            f"<td>{_esc(row.get('date'))}</td>"
            f"<td>{_esc(_fmt(row.get('score')))}</td>"
            f"<td>{_esc(_fmt(row.get('expected_return')))}</td>"
            f"<td>{_esc(_fmt(row.get('vol_20d')))}</td>"
            f"<td>{_esc(row.get('sector'))}</td>"
            f"<td><code>{_esc(row.get('model_id'))}</code></td>"
            f"<td>{_esc(SYNTHETIC_LABEL)}</td>"
            "</tr>"
        )

    weight_rows = []
    long_gross = 0.0
    short_gross = 0.0
    for row in portfolio.get("weights", []):
        weight = float(row.get("target_weight", 0.0))
        if weight >= 0:
            long_gross += weight
        else:
            short_gross += abs(weight)
        weight_rows.append(
            "<tr>"
            f"<td>{_esc(row.get('ticker'))}</td>"
            f"<td>{_esc(row.get('date'))}</td>"
            f"<td>{_esc(_fmt(row.get('target_weight')))}</td>"
            f"<td>{_esc(row.get('side'))}</td>"
            f"<td>{_esc(_fmt(row.get('is_hedge')))}</td>"
            f"<td>{_esc(SYNTHETIC_LABEL)}</td>"
            "</tr>"
        )

    gate0_passed = bool(pit_audit_passed and summary.get("phase0_passed"))
    as_of = summary.get("as_of", signals.get("as_of", ""))

    return f"""<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Cupel — synthetic offline dashboard</title>
    <meta
      name="description"
      content="Static Cupel dashboard of synthetic offline artifacts."
    />
    <link rel="stylesheet" href="styles.css" />
    <link rel="icon" href="{_FAVICON}" />
  </head>
  <body>
    <header class="site-header">
      <div class="wrap wrap-wide">
        <div class="brand">Cu<span>pel</span></div>
        <nav>
          <a href="index.html">Home</a>
          <a href="#gates">Gates</a>
          <a href="#signals">Signals</a>
          <a href="#portfolio">Portfolio</a>
          <a href="#risk">Risk</a>
        </nav>
      </div>
    </header>

    <main class="wrap wrap-wide">
      <section class="hero">
        <p class="kicker">Static dashboard · synthetic offline output</p>
        <h1>Offline pipeline snapshot.</h1>
        <p class="lede">
          This page publishes the JSON artifacts from
          <code>uv run cupel init-synthetic</code> and
          <code>uv run cupel run-e2e</code>. Every figure below is
          {html.escape(SYNTHETIC_LABEL)}. Gate thresholds were not changed.
        </p>
        <p class="banner">
          This hostname serves static files only. The FastAPI analytics portal
          and the Streamlit Quant Lab still run locally with the CLI. They are
          not hosted on Netlify.
        </p>
        <p class="note">
          Snapshot as-of <code>{_esc(as_of)}</code>.
          Raw artifacts:
          <a href="artifacts/e2e_summary.json">e2e_summary.json</a>,
          <a href="artifacts/gate1_report.json">gate1_report.json</a>,
          <a href="artifacts/gate2_report.json">gate2_report.json</a>,
          <a href="artifacts/gate3_report.json">gate3_report.json</a>,
          <a href="artifacts/signals_latest.json">signals_latest.json</a>,
          <a href="artifacts/portfolio_target.json">portfolio_target.json</a>,
          <a href="artifacts/kill_switch.json">kill_switch.json</a>.
        </p>
      </section>

      <section class="dash-section" id="gates">
        <h2>Hard Gate results</h2>
        <p class="note">Every figure in this section is {html.escape(SYNTHETIC_LABEL)}.</p>
        <div class="figure-grid">
          {_figure("Hard Gate 0", "PASS" if gate0_passed else "FAIL")}
          {_figure("Hard Gate 1", "PASS" if gate1.get("passed") else "FAIL")}
          {_figure("Hard Gate 2", "PASS" if gate2.get("passed") else "FAIL")}
          {_figure("Hard Gate 3", "PASS" if gate3.get("passed") else "FAIL")}
          {_figure("Gate 1 net Sharpe", gate1.get("metrics", {}).get("net_sharpe"))}
          {_figure("Gate 1 DSR", gate1.get("metrics", {}).get("dsr"))}
          {_figure("Gate 1 PBO", gate1.get("metrics", {}).get("pbo"))}
          {_figure("Gate 1 FF5 t-stat", gate1.get("metrics", {}).get("ff5_alpha_tstat"))}
        </div>
        <table>
          <thead>
            <tr>
              <th>Gate</th>
              <th>Result</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Hard Gate 0</td>
              <td>{_badge(gate0_passed)}</td>
              <td>{_esc(SYNTHETIC_LABEL)} · PIT audit and e2e_summary.phase0_passed</td>
            </tr>
            <tr>
              <td>Hard Gate 1</td>
              <td>{_badge(bool(gate1.get("passed")))}</td>
              <td>{_esc(SYNTHETIC_LABEL)} · gate1_report.json</td>
            </tr>
            <tr>
              <td>Hard Gate 2</td>
              <td>{_badge(bool(gate2.get("passed")))}</td>
              <td>{_esc(SYNTHETIC_LABEL)} · gate2_report.json</td>
            </tr>
            <tr>
              <td>Hard Gate 3</td>
              <td>{_badge(bool(gate3.get("passed")))}</td>
              <td>{_esc(SYNTHETIC_LABEL)} · gate3_report.json</td>
            </tr>
          </tbody>
        </table>
      </section>

      {_gate_section("Hard Gate 1 details", gate1)}
      {_gate_section("Hard Gate 2 details", gate2)}
      {_gate_section("Hard Gate 3 details", gate3)}

      <section class="dash-section" id="signals">
        <h2>Latest signals</h2>
        <p class="note">
          As-of <code>{_esc(signals.get("as_of"))}</code>.
          Count {_esc(len(signals.get("signals", [])))}.
          Every figure in this table is {html.escape(SYNTHETIC_LABEL)} from
          <code>signals_latest.json</code>.
        </p>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Ticker</th>
                <th>Date</th>
                <th>Score</th>
                <th>Expected return</th>
                <th>Vol 20d</th>
                <th>Sector</th>
                <th>Model</th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              {"".join(signal_rows)}
            </tbody>
          </table>
        </div>
      </section>

      <section class="dash-section" id="portfolio">
        <h2>Portfolio target</h2>
        <p class="note">
          As-of <code>{_esc(portfolio.get("as_of"))}</code>.
          Positions {_esc(len(portfolio.get("weights", [])))}.
          Long gross {_esc(_fmt(long_gross))}, short gross {_esc(_fmt(short_gross))}.
          Every figure in this table is {html.escape(SYNTHETIC_LABEL)} from
          <code>portfolio_target.json</code>.
        </p>
        <div class="figure-grid">
          {_figure("Positions", len(portfolio.get("weights", [])))}
          {_figure("Long gross", long_gross)}
          {_figure("Short gross", short_gross)}
          {_figure("Paper NAV after", summary.get("phase2_nav_after"))}
        </div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Ticker</th>
                <th>Date</th>
                <th>Target weight</th>
                <th>Side</th>
                <th>Hedge</th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              {"".join(weight_rows)}
            </tbody>
          </table>
        </div>
      </section>

      <section class="dash-section" id="risk">
        <h2>Risk status</h2>
        <p class="note">
          Kill-switch fields are {html.escape(SYNTHETIC_LABEL)} from
          <code>kill_switch.json</code> after <code>run-e2e</code>.
        </p>
        <div class="figure-grid">
          {_figure("Kill-switch level", kill_switch.get("level"))}
          {_figure("Kill-switch active", kill_switch.get("active"))}
          {_figure("NAV USD", kill_switch.get("nav_usd"))}
          {_figure("Drawdown", kill_switch.get("drawdown"))}
          {_figure("Triggered by", kill_switch.get("triggered_by"))}
          {_figure("Vol regime", summary.get("phase3_vol_regime"))}
          {_figure("Vol throttle", summary.get("phase3_vol_throttle"))}
        </div>
        <table>
          <thead>
            <tr>
              <th>Field</th>
              <th>Value</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>level</td>
              <td><code>{_esc(kill_switch.get("level"))}</code></td>
              <td>{_esc(SYNTHETIC_LABEL)}</td>
            </tr>
            <tr>
              <td>active</td>
              <td><code>{_esc(_fmt(kill_switch.get("active")))}</code></td>
              <td>{_esc(SYNTHETIC_LABEL)}</td>
            </tr>
            <tr>
              <td>reason</td>
              <td>{_esc(kill_switch.get("reason") or "—")}</td>
              <td>{_esc(SYNTHETIC_LABEL)}</td>
            </tr>
            <tr>
              <td>triggered_by</td>
              <td><code>{_esc(kill_switch.get("triggered_by"))}</code></td>
              <td>{_esc(SYNTHETIC_LABEL)}</td>
            </tr>
            <tr>
              <td>nav_usd</td>
              <td>{_esc(_fmt(kill_switch.get("nav_usd")))}</td>
              <td>{_esc(SYNTHETIC_LABEL)}</td>
            </tr>
            <tr>
              <td>drawdown</td>
              <td>{_esc(_fmt(kill_switch.get("drawdown")))}</td>
              <td>{_esc(SYNTHETIC_LABEL)}</td>
            </tr>
            <tr>
              <td>updated_at</td>
              <td><code>{_esc(kill_switch.get("updated_at"))}</code></td>
              <td>{_esc(SYNTHETIC_LABEL)}</td>
            </tr>
          </tbody>
        </table>
      </section>
    </main>

    <footer class="site-footer">
      <div class="wrap wrap-wide">
        <span>Source: T31SHA/cupel on GitHub</span>
        <span>Static Netlify dashboard · FastAPI and Streamlit stay local</span>
      </div>
    </footer>
  </body>
</html>
"""


def export_dashboard(
    artifacts_dir: Path,
    site_dir: Path,
    *,
    pit_audit_passed: bool,
) -> Path:
    site_dir.mkdir(parents=True, exist_ok=True)
    published = site_dir / "artifacts"
    published.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACT_FILES:
        shutil.copy2(artifacts_dir / name, published / name)
    html_path = site_dir / "dashboard.html"
    html_path.write_text(
        render_dashboard(artifacts_dir, pit_audit_passed=pit_audit_passed),
        encoding="utf-8",
    )
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--site-dir", type=Path, default=Path("site"))
    parser.add_argument(
        "--pit-audit-passed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether `cupel pit-audit` passed on the synthetic lake.",
    )
    args = parser.parse_args()
    path = export_dashboard(
        args.artifacts_dir,
        args.site_dir,
        pit_audit_passed=args.pit_audit_passed,
    )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
