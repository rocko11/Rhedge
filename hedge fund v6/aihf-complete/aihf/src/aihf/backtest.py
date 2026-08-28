"""Walk-forward backtesting.

The engine is stepped through history one trading day at a time. It rebalances
only on cadence dates and marks to market on every other day, which is what
gives an honest volatility and drawdown estimate — a curve sampled only at
rebalance dates hides most of the pain.

Point-in-time discipline is enforced at the data layer: contexts are built with
`as_of` and providers must not return anything dated later. Using a provider
whose fundamentals are stated as-of-today (yfinance) will produce look-ahead
bias, and the CLI warns about it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from .engine import Fund, FundState
from .mandate import CADENCE_DAYS, Mandate
from .types import CycleRecord, Portfolio

TRADING_DAYS = 252


@dataclass
class BacktestResult:
    mandate: Mandate
    tickers: list[str]
    dates: list[date]
    equity: list[float]
    benchmark: list[float] | None
    cycles: list[CycleRecord] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    final_positions: dict = field(default_factory=dict)

    @property
    def returns(self) -> np.ndarray:
        return _to_returns(self.equity)

    def summary_lines(self) -> list[str]:
        m = self.metrics
        out = [
            f"{self.mandate.name}  |  {len(self.tickers)} names  |  {self.dates[0]} -> {self.dates[-1]}",
            f"  total return   {m['total_return']:+.2%}      CAGR {m['cagr']:+.2%}",
            f"  volatility     {m['volatility']:.2%}      Sharpe {m['sharpe']:.2f}   Sortino {m['sortino']:.2f}",
            f"  max drawdown   {m['max_drawdown']:.2%}      Calmar {m['calmar']:.2f}",
            f"  cycles {m['cycles']}   turnover/cycle {m['avg_turnover']:.1%}   costs {m['total_costs_bps']:.0f}bps",
        ]
        if m.get("benchmark_total_return") is not None:
            out.append(
                f"  vs {self.mandate.benchmark}: bench {m['benchmark_total_return']:+.2%}   "
                f"excess {m['excess_return']:+.2%}   beta {m['beta']:.2f}   IR {m['information_ratio']:.2f}"
            )
        return out


def run_backtest(
    mandate: Mandate,
    tickers: list[str],
    start: date,
    end: date,
    *,
    provider=None,
    progress=None,
) -> BacktestResult:
    fund = Fund(mandate, provider=provider, state=FundState(portfolio=Portfolio(cash=mandate.starting_capital)))
    calendar = _trading_days(fund, tickers, start, end)
    if len(calendar) < 30:
        raise ValueError(
            f"only {len(calendar)} trading days of data in {start}..{end}; widen the window or check the provider"
        )

    step = CADENCE_DAYS[mandate.rebalance]
    equity: list[float] = []
    dates: list[date] = []
    cycles: list[CycleRecord] = []

    for i, day in enumerate(calendar):
        if i % step == 0:
            record = fund.run_cycle(tickers, day)
            cycles.append(record)
            value = record.equity_after
        else:
            value = fund.mark_to_market(tickers, day)
        equity.append(value)
        dates.append(day)
        if progress:
            progress(i + 1, len(calendar), day, value)

    # The engine appends its own curve on rebalance days; the daily curve
    # computed here is the authoritative one for metrics.
    fund.state.equity_curve = equity
    fund.state.dates = dates

    benchmark = _benchmark_curve(fund, mandate.benchmark, calendar, mandate.starting_capital)
    metrics = compute_metrics(equity, benchmark, cycles, mandate)

    final_prices = cycles[-1].prices if cycles else {}
    final_positions = {
        t: {
            "shares": round(p.shares, 4),
            "cost_basis": round(p.cost_basis, 4),
            "last": round(final_prices.get(t, 0.0), 4),
            "weight": round(fund.state.portfolio.weight(t, final_prices), 4),
            "unrealized_pnl": round(p.unrealized_pnl(final_prices.get(t, p.cost_basis)), 2),
        }
        for t, p in fund.state.portfolio.positions.items()
    }

    return BacktestResult(
        mandate=mandate,
        tickers=tickers,
        dates=dates,
        equity=equity,
        benchmark=benchmark,
        cycles=cycles,
        metrics=metrics,
        final_positions=final_positions,
    )


# ---- metrics --------------------------------------------------------------


def compute_metrics(
    equity: list[float], benchmark: list[float] | None, cycles: list[CycleRecord], mandate: Mandate
) -> dict:
    eq = np.array(equity, dtype=float)
    rets = _to_returns(equity)
    n = len(eq)
    years = max(n / TRADING_DAYS, 1e-9)

    total_return = float(eq[-1] / eq[0] - 1) if n > 1 and eq[0] > 0 else 0.0
    cagr = float((eq[-1] / eq[0]) ** (1 / years) - 1) if n > 1 and eq[0] > 0 else 0.0
    vol = float(rets.std(ddof=1) * np.sqrt(TRADING_DAYS)) if rets.size > 2 else 0.0
    rf = mandate.costs.cash_yield_annual
    sharpe = float((cagr - rf) / vol) if vol > 1e-9 else 0.0

    downside = rets[rets < 0]
    dvol = float(downside.std(ddof=1) * np.sqrt(TRADING_DAYS)) if downside.size > 2 else 0.0
    sortino = float((cagr - rf) / dvol) if dvol > 1e-9 else 0.0

    peak = np.maximum.accumulate(eq)
    dd_series = eq / peak - 1
    max_dd = float(dd_series.min()) if n else 0.0
    calmar = float(cagr / abs(max_dd)) if max_dd < -1e-9 else 0.0

    turnovers, costs = [], 0.0
    for c in cycles:
        notional = sum(o.shares * c.prices.get(o.ticker, 0.0) for o in c.orders)
        base = c.equity_before or 1.0
        turnovers.append(notional / base)
        costs += notional * (mandate.costs.commission_bps + mandate.costs.slippage_bps) / 1e4

    metrics = {
        "start_equity": round(float(eq[0]), 2),
        "end_equity": round(float(eq[-1]), 2),
        "total_return": total_return,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "max_drawdown_date": None,
        "calmar": calmar,
        "best_day": float(rets.max()) if rets.size else 0.0,
        "worst_day": float(rets.min()) if rets.size else 0.0,
        "positive_days": float((rets > 0).mean()) if rets.size else 0.0,
        "cycles": len(cycles),
        "trades": sum(len(c.orders) for c in cycles),
        "avg_turnover": float(np.mean(turnovers)) if turnovers else 0.0,
        "total_costs": round(costs, 2),
        "total_costs_bps": round(costs / eq[0] * 1e4, 2) if eq[0] else 0.0,
        "risk_breaches": sorted({n for c in cycles for n in c.risk_notes if n.startswith(("DRAWDOWN", "capped", "trimmed"))}),
    }

    if benchmark and len(benchmark) == n:
        b = np.array(benchmark, dtype=float)
        brets = _to_returns(benchmark)
        b_total = float(b[-1] / b[0] - 1) if b[0] > 0 else 0.0
        k = min(rets.size, brets.size)
        if k > 2:
            cov = float(np.cov(rets[-k:], brets[-k:])[0, 1])
            bvar = float(np.var(brets[-k:], ddof=1))
            beta = cov / bvar if bvar > 1e-12 else 0.0
            active = rets[-k:] - brets[-k:]
            te = float(active.std(ddof=1) * np.sqrt(TRADING_DAYS))
            ir = float(active.mean() * TRADING_DAYS / te) if te > 1e-9 else 0.0
            b_cagr = float((b[-1] / b[0]) ** (1 / years) - 1) if b[0] > 0 else 0.0
        else:
            beta = te = ir = b_cagr = 0.0
        metrics.update(
            {
                "benchmark_total_return": b_total,
                "benchmark_cagr": b_cagr,
                "excess_return": total_return - b_total,
                "beta": beta,
                "alpha": cagr - (rf + beta * (b_cagr - rf)),
                "tracking_error": te,
                "information_ratio": ir,
            }
        )
    return metrics


# ---- helpers --------------------------------------------------------------


def _to_returns(equity: list[float]) -> np.ndarray:
    eq = np.array(equity, dtype=float)
    if eq.size < 2:
        return np.array([], dtype=float)
    prev = eq[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(prev > 0, np.diff(eq) / np.where(prev > 0, prev, 1.0), 0.0)
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


def _trading_days(fund: Fund, tickers: list[str], start: date, end: date) -> list[date]:
    """Union of days on which any universe member traded."""
    days: set[date] = set()
    for t in tickers:
        for bar in fund.provider.prices(t, start, end):
            days.add(bar.day)
    return sorted(days)


def _benchmark_curve(fund: Fund, symbol: str, calendar: list[date], capital: float) -> list[float] | None:
    if not symbol:
        return None
    bars = fund.provider.prices(symbol, calendar[0] - timedelta(days=10), calendar[-1])
    if not bars:
        return None
    by_day = {b.day: b.close for b in bars}
    curve: list[float] = []
    last = None
    base = None
    for d in calendar:
        last = by_day.get(d, last)
        if last is None:
            curve.append(capital)
            continue
        if base is None:
            base = last
        curve.append(capital * last / base)
    return curve
