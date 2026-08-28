"""Backtest tearsheet.

Renders a single self-contained HTML file — no CDN, no JavaScript libraries,
no network. Charts are inline SVG generated from the equity series, so the file
opens the same way in five years as it does today.

The layout puts the underwater (drawdown) band directly beneath the equity
curve on a shared x-axis. Return and pain are the same story told twice, and
reading them separately is how people talk themselves into strategies they
cannot actually hold.
"""

from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

import numpy as np

from .backtest import BacktestResult

W, H_MAIN, H_UNDER = 1000, 300, 110
PAD_L, PAD_R, PAD_T, PAD_B = 56, 16, 14, 22


def render_html(result: BacktestResult, path: str | Path) -> Path:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(build_html(result), encoding="utf-8")
    return p


def build_html(result: BacktestResult) -> str:
    m = result.metrics
    md = result.mandate
    eq = np.array(result.equity, dtype=float)
    bench = np.array(result.benchmark, dtype=float) if result.benchmark else None

    chart = _equity_chart(result.dates, eq, bench, md.benchmark)
    under = _underwater_chart(result.dates, eq)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(md.name)} — backtest tearsheet</title>
<style>
{_CSS}
</style>
</head>
<body>
<main class="sheet">

  <header class="masthead">
    <div class="ident">
      <p class="eyebrow">Backtest tearsheet · {result.dates[0]} to {result.dates[-1]}</p>
      <h1>{html.escape(md.name)}</h1>
      <p class="blurb">{html.escape(md.description or "No mandate description.")}</p>
    </div>
    <dl class="ident-facts">
      <div><dt>Universe</dt><dd>{len(result.tickers)} names</dd></div>
      <div><dt>Rebalance</dt><dd>{md.rebalance}</dd></div>
      <div><dt>Data</dt><dd>{html.escape(md.data_provider)}</dd></div>
      <div><dt>Capital</dt><dd>${md.starting_capital:,.0f}</dd></div>
    </dl>
  </header>

  {_provenance_banner(md)}

  <section class="headline">
    {_stat("Total return", m["total_return"], "pct", big=True)}
    {_stat("CAGR", m["cagr"], "pct", big=True)}
    {_stat("Max drawdown", m["max_drawdown"], "mag", big=True, always="neg")}
    {_stat("Sharpe", m["sharpe"], "num", big=True)}
  </section>

  <section class="panel chart-panel">
    <div class="panel-head">
      <h2>Equity and underwater</h2>
      <p class="legend">
        <span class="key strat"></span>Strategy
        {f'<span class="key bench"></span>{html.escape(md.benchmark)}' if bench is not None else ''}
      </p>
    </div>
    {chart}
    {under}
    <p class="axis-note">Marked daily, not only on rebalance dates — a curve sampled at cadence hides most of the drawdown.</p>
  </section>

  <section class="panels">
    <div class="panel">
      <h2>Risk and return</h2>
      <table class="kv">
        {_row("Volatility (ann.)", m["volatility"], "mag")}
        {_row("Sortino", m["sortino"], "num")}
        {_row("Calmar", m["calmar"], "num")}
        {_row("Best day", m["best_day"], "pct")}
        {_row("Worst day", m["worst_day"], "pct")}
        {_row("Positive days", m["positive_days"], "mag")}
      </table>
    </div>

    <div class="panel">
      <h2>Versus {html.escape(md.benchmark)}</h2>
      {_benchmark_table(m)}
    </div>

    <div class="panel">
      <h2>Trading</h2>
      <table class="kv">
        {_row("Rebalance cycles", m["cycles"], "int")}
        {_row("Orders filled", m["trades"], "int")}
        {_row("Turnover per cycle", m["avg_turnover"], "mag")}
        {_row("Total costs", m["total_costs"], "usd")}
        {_row("Costs vs capital", m["total_costs_bps"] / 1e4, "mag")}
        {_row("Ending equity", m["end_equity"], "usd")}
      </table>
    </div>
  </section>

  <section class="panel">
    <h2>Alpha models in this mandate</h2>
    {_weights_bars(md.normalized_weights())}
  </section>

  {_positions_table(result)}
  {_cycle_log(result)}

  <footer>
    <p><strong>This is research software.</strong> It places no live orders and constitutes no
    investment advice. Backtested results are hypothetical, benefit from hindsight in universe
    selection, and are not evidence of future performance.</p>
    <p class="meta">Generated {date.today().isoformat()} · mandate hash {abs(hash(json.dumps(md.to_dict(), sort_keys=True, default=str))) % 10**8:08d}</p>
  </footer>

</main>
</body>
</html>
"""


# ---- charts ---------------------------------------------------------------


def _equity_chart(dates, eq: np.ndarray, bench, bench_name: str) -> str:
    lo = float(min(eq.min(), bench.min() if bench is not None else eq.min()))
    hi = float(max(eq.max(), bench.max() if bench is not None else eq.max()))
    pad = (hi - lo) * 0.08 or hi * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad

    def y(v: float) -> float:
        return PAD_T + (H_MAIN - PAD_T - PAD_B) * (1 - (v - lo) / (hi - lo))

    def x(i: int) -> float:
        return PAD_L + (W - PAD_L - PAD_R) * (i / max(len(eq) - 1, 1))

    grid, labels = [], []
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        v = lo + (hi - lo) * frac
        yy = y(v)
        grid.append(f'<line class="gridline" x1="{PAD_L}" y1="{yy:.1f}" x2="{W - PAD_R}" y2="{yy:.1f}"/>')
        labels.append(f'<text class="tick" x="{PAD_L - 8}" y="{yy + 3.5:.1f}" text-anchor="end">{_short_usd(v)}</text>')

    strat = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(eq))
    area = f"M {PAD_L},{y(eq[0]):.1f} L " + " L ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(eq)) + \
           f" L {x(len(eq)-1):.1f},{H_MAIN - PAD_B} L {PAD_L},{H_MAIN - PAD_B} Z"
    bench_line = ""
    if bench is not None:
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(bench))
        bench_line = f'<polyline class="bench" points="{pts}"/>'

    n = len(dates)
    xticks = []
    for i in {0, n // 4, n // 2, 3 * n // 4, n - 1}:
        xticks.append(
            f'<text class="tick" x="{x(i):.1f}" y="{H_MAIN - 5}" text-anchor="middle">{dates[i].strftime("%b %y")}</text>'
        )

    return f"""<svg class="chart" viewBox="0 0 {W} {H_MAIN}" role="img"
     aria-label="Strategy equity curve versus {html.escape(bench_name)}">
  <defs><linearGradient id="fade" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="var(--jade)" stop-opacity="0.28"/>
    <stop offset="100%" stop-color="var(--jade)" stop-opacity="0"/>
  </linearGradient></defs>
  {''.join(grid)}
  <path class="fill" d="{area}"/>
  {bench_line}
  <polyline class="strat" points="{strat}"/>
  {''.join(labels)}{''.join(xticks)}
</svg>"""


def _underwater_chart(dates, eq: np.ndarray) -> str:
    dd = eq / np.maximum.accumulate(eq) - 1
    worst = float(dd.min()) or -0.01
    inner = H_UNDER - 30

    def y(v: float) -> float:
        return 8 + inner * (v / worst)

    def x(i: int) -> float:
        return PAD_L + (W - PAD_L - PAD_R) * (i / max(len(dd) - 1, 1))

    path = f"M {PAD_L},8 L " + " L ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(dd)) + \
           f" L {x(len(dd)-1):.1f},8 Z"
    trough = int(np.argmin(dd))
    return f"""<svg class="chart underwater" viewBox="0 0 {W} {H_UNDER}" role="img"
     aria-label="Drawdown from prior peak, worst {worst:.1%}">
  <line class="gridline" x1="{PAD_L}" y1="8" x2="{W - PAD_R}" y2="8"/>
  <path class="dd" d="{path}"/>
  <line class="trough" x1="{x(trough):.1f}" y1="8" x2="{x(trough):.1f}" y2="{y(worst):.1f}"/>
  <text class="tick" x="{PAD_L - 8}" y="11" text-anchor="end">0%</text>
  <text class="tick" x="{PAD_L - 8}" y="{y(worst) + 3:.1f}" text-anchor="end">{worst:.0%}</text>
  <text class="tick trough-label" x="{min(x(trough) + 8, W - 120):.1f}" y="{y(worst) - 4:.1f}">trough {dates[trough]}</text>
</svg>"""


def _weights_bars(weights: dict[str, float]) -> str:
    if not weights:
        return '<p class="empty">No alpha models configured.</p>'
    top = max(weights.values())
    rows = []
    for name, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        rows.append(
            f'<div class="wrow"><span class="wname">{html.escape(name)}</span>'
            f'<span class="wbar"><i style="width:{w / top * 100:.1f}%"></i></span>'
            f'<span class="wval">{w:.0%}</span></div>'
        )
    return f'<div class="weights">{"".join(rows)}</div>'


# ---- tables ---------------------------------------------------------------


def _positions_table(result: BacktestResult) -> str:
    pos = result.final_positions
    if not pos:
        return '<section class="panel"><h2>Ending book</h2><p class="empty">Flat — no open positions.</p></section>'
    rows = []
    for t, d in sorted(pos.items(), key=lambda kv: -abs(kv[1]["weight"])):
        cls = "pos" if d["unrealized_pnl"] >= 0 else "neg"
        rows.append(
            f"<tr><td class='sym'>{html.escape(t)}</td><td>{d['shares']:,.0f}</td>"
            f"<td>{d['cost_basis']:,.2f}</td><td>{d['last']:,.2f}</td>"
            f"<td>{d['weight']:.1%}</td><td class='{cls}'>{d['unrealized_pnl']:+,.0f}</td></tr>"
        )
    return f"""<section class="panel">
  <h2>Ending book</h2>
  <table class="data">
    <thead><tr><th>Ticker</th><th>Shares</th><th>Cost</th><th>Last</th><th>Weight</th><th>Unrealized</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</section>"""


def _cycle_log(result: BacktestResult, limit: int = 12) -> str:
    cycles = result.cycles[-limit:]
    if not cycles:
        return ""
    rows = []
    for c in cycles:
        buys = sum(1 for o in c.orders if o.side == "buy")
        sells = len(c.orders) - buys
        notes = "; ".join(c.risk_notes)[:120]
        rows.append(
            f"<tr><td class='sym'>{c.day}</td><td>{c.equity_after:,.0f}</td>"
            f"<td>{buys}</td><td>{sells}</td><td class='note'>{html.escape(notes)}</td></tr>"
        )
    return f"""<section class="panel">
  <h2>Last {len(cycles)} cycles</h2>
  <table class="data">
    <thead><tr><th>Date</th><th>Equity</th><th>Buys</th><th>Sells</th><th>Risk notes</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</section>"""


def _benchmark_table(m: dict) -> str:
    if m.get("benchmark_total_return") is None:
        return '<p class="empty">No benchmark series available for this window.</p>'
    return f"""<table class="kv">
      {_row("Benchmark return", m["benchmark_total_return"], "pct")}
      {_row("Excess return", m["excess_return"], "pct")}
      {_row("Alpha (ann.)", m["alpha"], "pct")}
      {_row("Beta", m["beta"], "num")}
      {_row("Tracking error", m["tracking_error"], "mag")}
      {_row("Information ratio", m["information_ratio"], "num")}
    </table>"""


def _provenance_banner(md) -> str:
    if md.data_provider == "synthetic":
        return (
            '<p class="banner">Synthetic data. Every price and fundamental below was generated by a '
            'deterministic sandbox — the numbers exercise the pipeline and say nothing about any real security.</p>'
        )
    if md.data_provider == "yfinance":
        return (
            '<p class="banner">yfinance fundamentals are stated as of today, not point-in-time, so this '
            'backtest carries look-ahead bias on every fundamental model.</p>'
        )
    return ""


# ---- formatting -----------------------------------------------------------


def _fmt(value, kind: str) -> str:
    if kind == "pct":  # directional: sign carries meaning
        return f"{value:+.2%}" if value else "0.00%"
    if kind == "mag":  # magnitude only: volatility, turnover, drawdown depth
        return f"{value:.2%}"
    if kind == "num":
        return f"{value:.2f}"
    if kind == "int":
        return f"{value:,.0f}"
    if kind == "usd":
        return f"${value:,.0f}"
    return str(value)


def _stat(label: str, value, kind: str, big: bool = False, always: str | None = None) -> str:
    """always: force a tone class. A drawdown is never good news, however
    negative it is, so it does not get the sign-based treatment."""
    tone = always or ""
    if not tone and kind in ("pct", "num"):
        tone = "pos" if value > 0 else ("neg" if value < 0 else "")
    return (
        f'<div class="stat{" big" if big else ""}">'
        f'<span class="stat-label">{html.escape(label)}</span>'
        f'<span class="stat-value {tone}">{_fmt(value, kind)}</span></div>'
    )


def _row(label: str, value, kind: str) -> str:
    tone = ""
    if kind == "pct" and isinstance(value, (int, float)):
        tone = "pos" if value > 0 else ("neg" if value < 0 else "")
    return f'<tr><th>{html.escape(label)}</th><td class="{tone}">{_fmt(value, kind)}</td></tr>'


def _short_usd(v: float) -> str:
    for cut, s in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= cut:
            return f"${v/cut:.2f}{s}"
    return f"${v:.0f}"


_CSS = """
:root{
  --ink:#0C1520; --panel:#13202F; --panel-2:#182B3E; --rule:#24384E;
  --text:#E4EBF3; --muted:#8398B2; --jade:#4FB286; --rose:#D9646E; --brass:#C8A24A;
  --mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
  --sans:"Inter","Segoe UI",system-ui,-apple-system,sans-serif;
}
*{box-sizing:border-box}
body{margin:0;background:var(--ink);color:var(--text);font-family:var(--sans);
  font-size:15px;line-height:1.5;-webkit-font-smoothing:antialiased}
.sheet{max-width:1060px;margin:0 auto;padding:40px 24px 64px}

.masthead{display:flex;gap:32px;justify-content:space-between;align-items:flex-end;
  flex-wrap:wrap;padding-bottom:20px;border-bottom:2px solid var(--brass)}
.eyebrow{font-family:var(--mono);font-size:11px;letter-spacing:.14em;text-transform:uppercase;
  color:var(--brass);margin:0 0 10px}
h1{margin:0;font-size:38px;line-height:1.08;font-weight:650;letter-spacing:-.022em}
.blurb{margin:8px 0 0;color:var(--muted);max-width:52ch}
.ident-facts{display:flex;gap:26px;margin:0;flex-wrap:wrap}
.ident-facts div{text-align:right}
.ident-facts dt{font-family:var(--mono);font-size:10px;letter-spacing:.12em;
  text-transform:uppercase;color:var(--muted)}
.ident-facts dd{margin:3px 0 0;font-family:var(--mono);font-size:14px}

.banner{margin:18px 0 0;padding:11px 14px;border-left:3px solid var(--brass);
  background:rgba(200,162,74,.09);color:#EBDDBC;font-size:13.5px;border-radius:0 4px 4px 0}

.headline{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;margin:26px 0;
  background:var(--rule);border:1px solid var(--rule);border-radius:6px;overflow:hidden}
.stat{background:var(--panel);padding:18px 20px;display:flex;flex-direction:column;gap:7px}
.stat-label{font-family:var(--mono);font-size:10px;letter-spacing:.12em;
  text-transform:uppercase;color:var(--muted)}
.stat-value{font-family:var(--mono);font-size:15px}
.stat.big .stat-value{font-size:27px;letter-spacing:-.02em}
.pos{color:var(--jade)} .neg{color:var(--rose)}

.panel{background:var(--panel);border:1px solid var(--rule);border-radius:6px;
  padding:20px 22px;margin-bottom:20px}
.panel h2{margin:0 0 14px;font-size:12px;font-family:var(--mono);letter-spacing:.13em;
  text-transform:uppercase;color:var(--muted);font-weight:500}
.panel-head{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:12px}
.panel-head h2{margin-bottom:0}
.legend{margin:0;font-family:var(--mono);font-size:11px;color:var(--muted)}
.key{display:inline-block;width:16px;height:2px;margin:0 6px 0 14px;vertical-align:middle}
.key.strat{background:var(--jade)} .key.bench{background:var(--muted)}

.chart{width:100%;height:auto;display:block;margin-top:12px}
.chart .gridline{stroke:var(--rule);stroke-width:1}
.chart .strat{fill:none;stroke:var(--jade);stroke-width:2;stroke-linejoin:round}
.chart .bench{fill:none;stroke:var(--muted);stroke-width:1.4;stroke-dasharray:5 4}
.chart .fill{fill:url(#fade)}
.chart .tick{fill:var(--muted);font-family:var(--mono);font-size:10px}
.underwater{margin-top:2px}
.underwater .dd{fill:rgba(217,100,110,.26);stroke:var(--rose);stroke-width:1.2}
.underwater .trough{stroke:var(--rose);stroke-width:1;stroke-dasharray:3 3}
.trough-label{fill:var(--rose)}
.axis-note{margin:10px 0 0;font-size:12.5px;color:var(--muted)}

.panels{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-bottom:20px}
.panels .panel{margin-bottom:0}

table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:13px}
.kv th{text-align:left;font-weight:400;color:var(--muted);padding:5px 0;font-family:var(--sans);font-size:13.5px}
.kv td{text-align:right;padding:5px 0}
.data thead th{text-align:right;font-family:var(--sans);font-size:11px;letter-spacing:.06em;
  text-transform:uppercase;color:var(--muted);font-weight:500;padding:0 0 8px;
  border-bottom:1px solid var(--rule)}
.data thead th:first-child,.data td.sym,.data td.note{text-align:left}
.data td{text-align:right;padding:7px 0;border-bottom:1px solid rgba(36,56,78,.5)}
.data td.sym{color:var(--brass)}
.data td.note{color:var(--muted);font-size:12px;padding-left:16px;white-space:normal}

.weights{display:flex;flex-direction:column;gap:9px}
.wrow{display:grid;grid-template-columns:150px 1fr 48px;align-items:center;gap:12px;
  font-family:var(--mono);font-size:12.5px}
.wbar{background:var(--panel-2);height:8px;border-radius:2px;overflow:hidden}
.wbar i{display:block;height:100%;background:var(--brass);opacity:.8}
.wval{text-align:right;color:var(--muted)}
.empty{color:var(--muted);font-size:13.5px;margin:0}

footer{margin-top:32px;padding-top:18px;border-top:1px solid var(--rule);
  color:var(--muted);font-size:12.5px}
footer strong{color:var(--text)}
footer p{margin:0 0 8px}
.meta{font-family:var(--mono);font-size:11px}

@media (max-width:820px){
  .headline{grid-template-columns:repeat(2,1fr)}
  .panels{grid-template-columns:1fr}
  h1{font-size:29px}
  .ident-facts div{text-align:left}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
"""
