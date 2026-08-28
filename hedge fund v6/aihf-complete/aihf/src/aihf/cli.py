"""Command line interface."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path

from . import __version__
from .alpha import describe_models
from .backtest import run_backtest
from .data import ProviderUnavailable, get_provider
from .engine import Fund
from .mandate import DEFAULT_MANDATE, Mandate, MandateError
from .report import render_html
from .server import InsecureExposure

HOME = Path(os.environ.get("AIHF_HOME", Path.home() / ".aihf"))


# ---- terminal helpers -----------------------------------------------------

_TTY = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


def dim(t):
    return _c(t, "2")


def bold(t):
    return _c(t, "1")


def green(t):
    return _c(t, "32")


def red(t):
    return _c(t, "31")


def gold(t):
    return _c(t, "33")


def tone(v: float, text: str) -> str:
    return green(text) if v > 0 else (red(text) if v < 0 else dim(text))


def pad(text: str, width: int, right: bool = False) -> str:
    """Pad to a *visible* width — str.ljust counts ANSI escapes as characters."""
    visible = len(re.sub(r"\033\[[0-9;]*m", "", text))
    fill = " " * max(width - visible, 0)
    return fill + text if right else text + fill


def rule(label: str = "") -> str:
    line = "─" * 72
    return dim(f"{label} {line[len(label) + 1:]}" if label else line)


# ---- commands -------------------------------------------------------------


def cmd_models(args) -> int:
    print(bold("\nAvailable alpha models\n"))
    for key, label, desc in describe_models():
        print(f"  {gold(key.ljust(14))} {bold(label)}")
        print(f"  {' ' * 14} {dim(desc)}\n")
    print(dim("Reference any of these by key in a mandate's alpha_models block.\n"))
    return 0


def cmd_init(args) -> int:
    path = Path(args.path) if args.path else HOME / "mandates" / "example.yaml"
    if path.exists() and not args.force:
        print(red(f"{path} already exists. Pass --force to overwrite."))
        return 1
    mandate = Mandate.from_dict(DEFAULT_MANDATE)
    mandate.dump(path)
    print(f"Wrote mandate to {bold(str(path))}")
    print(dim(f"\nTry:  aihf backtest {path} --tickers AAPL,MSFT,NVDA,JPM,XOM,PG --years 5 --report tearsheet.html\n"))
    return 0


def cmd_check(args) -> int:
    """Verify a live data provider before trusting a backtest to it."""
    from datetime import timedelta

    from .data import get_provider

    name = args.provider
    print(f"\nChecking {bold(name)}\n")

    def line(label: str, ok: bool | None, detail: str = "") -> None:
        mark = green("ok  ") if ok else (red("fail") if ok is False else gold("warn"))
        print(f"  [{mark}] {label:<26} {dim(detail)}")

    if name == "financialdatasets":
        line("FINANCIAL_DATASETS_API_KEY", bool(os.environ.get("FINANCIAL_DATASETS_API_KEY")),
             "set" if os.environ.get("FINANCIAL_DATASETS_API_KEY") else "missing — export it or use .env")
    try:
        provider = get_provider(name, cache=False)
    except Exception as exc:
        line("provider construction", False, f"{type(exc).__name__}: {exc}")
        print()
        return 1
    line("provider construction", True)

    ticker = args.ticker
    end = date.today()
    try:
        bars = provider.prices(ticker, end - timedelta(days=420), end)
    except Exception as exc:
        line(f"prices for {ticker}", False, f"{type(exc).__name__}: {exc}")
        print()
        return 1
    enough = len(bars) >= 260
    line(f"prices for {ticker}", bool(bars),
         f"{len(bars)} bars, latest {bars[-1].day if bars else 'n/a'}")
    if bars and not enough:
        line("history depth", None, f"{len(bars)} bars — momentum needs 260; models will abstain")

    try:
        f = provider.fundamentals(ticker, end)
    except Exception as exc:
        f = None
        line("fundamentals", False, f"{type(exc).__name__}: {exc}")
    if f is not None:
        fields = [k for k in ("market_cap", "revenue", "free_cash_flow", "return_on_equity", "book_value")
                  if getattr(f, k) is not None]
        line("fundamentals", len(fields) >= 3, f"{len(fields)}/5 core fields: {', '.join(fields) or 'none'}")
    elif f is None and name != "financialdatasets":
        line("fundamentals", None, "unavailable for this provider")

    for label, fn in (("news", provider.news), ("insider trades", provider.insider_trades)):
        try:
            items = fn(ticker, end - timedelta(days=60), end)
            line(label, None if not items else True, f"{len(items)} items" if items else "none (optional)")
        except Exception as exc:
            line(label, None, f"unavailable: {type(exc).__name__}")

    if name == "yfinance":
        print(f"\n  {gold('note')} yfinance fundamentals are stated as-of-today, not point-in-time.")
        print(f"       {dim('Live cycles are fine; backtests will look ahead on every fundamental model.')}")
    print()
    return 0


def cmd_build(args) -> int:
    from .static_build import DEFAULT_PYODIDE_URL, build, build_single_file

    if args.single_file:
        f = build_single_file(Path(args.out) / "index.html" if Path(args.out).suffix == "" else args.out,
                              pyodide_url=args.pyodide_url or DEFAULT_PYODIDE_URL, lean=args.lean)
        print(f"\nSingle-file build: {bold(str(f))}  ({f.stat().st_size/1024:.0f} KB)")
        print(dim("  Drag this one file onto Netlify. Nothing to nest, nothing to miss."))
        print(f"\n{gold('Synthetic data only')} {dim('- a lone HTML file cannot carry the proxy function.')}\n")
        return 0

    out = build(
        args.out,
        pyodide_url=args.pyodide_url or DEFAULT_PYODIDE_URL,
        clean=args.clean,
        api_base=args.api_base,
        lean=args.lean,
    )
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"\nStatic build written to {bold(str(out))}  ({total/1024:.0f} KB)")
    for f in sorted(out.rglob("*")):
        if f.is_file():
            print(f"  {dim(f'{f.stat().st_size/1024:>7.1f} KB')}  {f.relative_to(out)}")
    print(f"\n{dim('Drag the folder onto app.netlify.com/drop, or: npx netlify-cli deploy --dir ' + str(out) + ' --prod')}")
    print(f"{dim('Serve locally with: python -m http.server -d ' + str(out) + '  (file:// will not work)')}")
    if args.api_base:
        print(f"\n{gold('Remote mode')} {dim('- the browser calls ' + args.api_base)}")
        print(dim("  Start the backend with:  AIHF_TOKEN=... aihf serve --host 0.0.0.0 --allow-origin <your-site-origin>"))
        print()
    else:
        print(f"\n{gold('WASM mode: synthetic data only')} {dim('- pass --api-base to use a real backend.')}\n")
    return 0


def cmd_serve(args) -> int:
    from .server import serve

    mandate_dir = Path(args.mandates) if args.mandates else _default_mandate_dir()
    origins = tuple(o.strip() for o in (args.allow_origin or os.environ.get("AIHF_ALLOW_ORIGIN", "")).split(",") if o.strip())
    return serve(
        host=args.host,
        port=int(os.environ.get("PORT") or args.port),
        mandate_dir=mandate_dir,
        open_browser=not args.no_browser and args.host in ("127.0.0.1", "localhost"),
        token=args.token,
        allow_origins=origins,
    )


def _default_mandate_dir() -> Path | None:
    for candidate in (Path.cwd() / "mandates", HOME / "mandates"):
        if candidate.is_dir():
            return candidate
    return None


def cmd_run(args) -> int:
    mandate = _load_mandate(args)
    tickers = _tickers(args)
    as_of = date.fromisoformat(args.date) if args.date else date.today()

    fund = Fund(mandate, provider=_provider(mandate, args))
    record = fund.run_cycle(tickers, as_of)

    if args.json:
        print(json.dumps(_record_to_dict(record, fund, tickers, as_of), indent=2, default=str))
        return 0

    print()
    print(rule(bold(mandate.name)))
    print(f"{dim('as of')} {record.day}   {dim('universe')} {len(tickers)}   {dim('provider')} {mandate.data_provider}")
    print()

    ranked = sorted(record.decisions, key=lambda d: -d.conviction)
    print(f"  {'TICKER':<8}{'ACTION':<8}{'NOW':>8}{'TARGET':>9}{'CONV':>7}   RATIONALE")
    for d in ranked:
        arrow = tone(d.target_weight - d.current_weight, d.action.upper())
        print(
            f"  {pad(gold(d.ticker), 8)}{pad(arrow, 8)}{d.current_weight:>8.1%}{d.target_weight:>9.1%}"
            f"{d.conviction:>7.2f}   {dim(d.rationale[:66])}"
        )

    print()
    print(rule("orders"))
    if record.orders:
        for o in record.orders:
            side = green("BUY ") if o.side == "buy" else red("SELL")
            print(f"  {side} {o.ticker:<8} {o.shares:>10,.0f} sh   {dim(o.reason)}")
    else:
        print(dim("  none — book already at target"))

    print()
    print(rule("risk"))
    for note in record.risk_notes:
        print(f"  {dim('·')} {note}")

    exposure = fund.exposure(tickers, as_of)
    print()
    print(rule("book"))
    eq = "${:,.0f}".format(exposure["equity"])
    print("  equity {}   cash {:.1%}   gross {:.0%}   net {:.0%}   names {}".format(
        bold(eq), exposure["cash_pct"], exposure["gross"], exposure["net"], exposure["names"]))
    print()
    return 0


def cmd_backtest(args) -> int:
    mandate = _load_mandate(args)
    tickers = _tickers(args)
    end = date.fromisoformat(args.end) if args.end else date.today()
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=int(365.25 * args.years))

    if mandate.data_provider == "yfinance":
        print(gold("warning: yfinance fundamentals are as-of-today, so fundamental models will look ahead.\n"))

    def progress(i, n, day, value):
        if not _TTY or i % 20 and i != n:
            return
        pct = i / n
        bar = "█" * int(pct * 28)
        sys.stdout.write(f"\r  {bar:<28} {pct:5.0%}  {day}  ${value:,.0f}   ")
        sys.stdout.flush()

    print(f"\n{bold(mandate.name)} {dim(f'· {start} to {end} · {len(tickers)} names')}\n")
    result = run_backtest(mandate, tickers, start, end, progress=progress)
    if _TTY:
        sys.stdout.write("\r" + " " * 78 + "\r")

    print(rule("results"))
    m = result.metrics
    tr = "{:+.2%}".format(m["total_return"])
    cg = "{:+.2%}".format(m["cagr"])
    dd = "{:.2%}".format(m["max_drawdown"])
    print("  total return   {:>18}      CAGR {}".format(tone(m["total_return"], tr), tone(m["cagr"], cg)))
    print("  volatility     {:>10.2%}      Sharpe {:.2f}   Sortino {:.2f}".format(m["volatility"], m["sharpe"], m["sortino"]))
    print("  max drawdown   {:>18}      Calmar {:.2f}".format(red(dd), m["calmar"]))
    print("  cycles {}   trades {}   turnover/cycle {:.1%}   costs ${:,.0f}".format(
        m["cycles"], m["trades"], m["avg_turnover"], m["total_costs"]))
    if m.get("benchmark_total_return") is not None:
        ex = "{:+.2%}".format(m["excess_return"])
        print("  vs {}: bench {:+.2%}   excess {}   beta {:.2f}   IR {:.2f}".format(
            mandate.benchmark, m["benchmark_total_return"], tone(m["excess_return"], ex),
            m["beta"], m["information_ratio"]))

    if result.final_positions:
        print()
        print(rule("ending book"))
        for t, d in sorted(result.final_positions.items(), key=lambda kv: -abs(kv[1]["weight"]))[:15]:
            pnl = "{:>+12,.0f}".format(d["unrealized_pnl"])
            print("  {} {:>9,.0f} sh  {:>7.1%}  {}".format(
                pad(gold(t), 8), d["shares"], d["weight"], tone(d["unrealized_pnl"], pnl)))

    if args.report:
        path = render_html(result, args.report)
        print(f"\n  tearsheet {bold(str(path))}")

    if args.json:
        Path(args.json).write_text(json.dumps({"metrics": m, "positions": result.final_positions}, indent=2, default=str))
        print(f"  metrics   {bold(args.json)}")

    print(f"\n{dim('Research software. No orders are placed. Backtests are hypothetical.')}\n")
    return 0


# ---- helpers --------------------------------------------------------------


def _load_mandate(args) -> Mandate:
    if args.mandate:
        return Mandate.load(args.mandate)
    return Mandate.from_dict(DEFAULT_MANDATE)


def _tickers(args) -> list[str]:
    raw = args.tickers or ""
    out = [t.strip().upper() for t in raw.replace(" ", ",").split(",") if t.strip()]
    if not out:
        raise SystemExit(red("no tickers given; pass --tickers AAPL,MSFT,..."))
    return out


def _provider(mandate: Mandate, args):
    name = getattr(args, "provider", None) or mandate.data_provider
    mandate.data_provider = name
    return get_provider(name, seed=mandate.seed)


def _record_to_dict(record, fund, tickers, as_of) -> dict:
    return {
        "as_of": record.day,
        "equity_before": record.equity_before,
        "equity_after": record.equity_after,
        "exposure": fund.exposure(tickers, as_of),
        "risk_notes": record.risk_notes,
        "decisions": [
            {
                "ticker": d.ticker,
                "action": d.action,
                "current_weight": d.current_weight,
                "target_weight": d.target_weight,
                "conviction": d.conviction,
                "rationale": d.rationale,
                "signals": [
                    {"model": s.model, "direction": s.direction, "conviction": s.conviction, "rationale": s.rationale}
                    for s in d.signals
                ],
            }
            for d in record.decisions
        ],
        "orders": [{"ticker": o.ticker, "side": o.side, "shares": o.shares} for o in record.orders],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aihf",
        description="A multi-model systematic equity research desk. Research software — places no orders.",
    )
    p.add_argument("--version", action="version", version=f"aihf {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    m = sub.add_parser("models", help="list available alpha models")
    m.set_defaults(func=cmd_models)

    i = sub.add_parser("init", help="write a starter mandate file")
    i.add_argument("path", nargs="?")
    i.add_argument("--force", action="store_true")
    i.set_defaults(func=cmd_init)

    r = sub.add_parser("run", help="run one rebalance cycle and print the decisions")
    r.add_argument("mandate", nargs="?")
    r.add_argument("--tickers", required=True)
    r.add_argument("--date", help="as-of date, YYYY-MM-DD (default today)")
    r.add_argument("--provider", help="override the mandate's data provider")
    r.add_argument("--json", action="store_true", help="emit the full cycle record as JSON")
    r.set_defaults(func=cmd_run)

    b = sub.add_parser("backtest", help="walk the mandate through history")
    b.add_argument("mandate", nargs="?")
    b.add_argument("--tickers", required=True)
    b.add_argument("--start")
    b.add_argument("--end")
    b.add_argument("--years", type=float, default=5.0, help="window length if --start is omitted")
    b.add_argument("--provider")
    b.add_argument("--report", help="write an HTML tearsheet to this path")
    b.add_argument("--json", help="write metrics JSON to this path")
    b.set_defaults(func=cmd_backtest)

    sv = sub.add_parser("serve", help="open the desk in a browser")
    sv.add_argument("--port", type=int, default=8420)
    sv.add_argument("--host", default="127.0.0.1", help="bind address; leave as localhost unless you mean it")
    sv.add_argument("--mandates", help="directory of mandate files to expose")
    sv.add_argument("--no-browser", action="store_true")
    sv.add_argument("--token", help="require this bearer token on /api/* (or set AIHF_TOKEN)")
    sv.add_argument("--allow-origin", help="comma-separated origins allowed to call the API (CORS)")
    sv.set_defaults(func=cmd_serve)

    bd = sub.add_parser("build", help="build a static site that runs the engine in the browser")
    bd.add_argument("--out", default="dist")
    bd.add_argument("--pyodide-url", help="override the Pyodide CDN base URL")
    bd.add_argument("--clean", action="store_true", help="remove the output directory first")
    bd.add_argument("--lean", action="store_true", help="strip docstrings and build-only modules from the bundle")
    bd.add_argument("--single-file", action="store_true", help="emit one self-contained index.html")
    bd.add_argument("--api-base", help="build against a real aihf backend (https://...) instead of running in-browser")
    bd.set_defaults(func=cmd_build)

    ck = sub.add_parser("check", help="verify a live data provider's key, reachability and coverage")
    ck.add_argument("--provider", default="financialdatasets")
    ck.add_argument("--ticker", default="AAPL")
    ck.set_defaults(func=cmd_check)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (MandateError, ProviderUnavailable, InsecureExposure, ValueError) as exc:
        print(red(f"error: {exc}"), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(dim("\ninterrupted"), file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
