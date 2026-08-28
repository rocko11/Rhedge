"""The fund engine.

One cycle is: gather point-in-time data -> run every alpha model on every
ticker -> blend into target weights -> pass through risk -> execute -> record.

The `CycleRecord` returned is a complete audit trail. If you cannot reconstruct
why a position exists from that record alone, the system has a bug.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import TypeVar

from .alpha import AlphaContext, AlphaModel, LLMClient, build_model
from .alpha.base import realized_vol
from .data import DataProvider, get_provider
from .mandate import Mandate
from .portfolio import Executor, PortfolioManager, summarize_exposure
from .risk import RiskManager
from .types import CycleRecord, Portfolio, Signal

T = TypeVar("T")
R = TypeVar("R")

_THREADS: bool | None = None


def threads_available() -> bool:
    """Whether this interpreter can actually start a thread.

    Pyodide/WASM ships `threading` but cannot start OS threads, so a bare
    ThreadPoolExecutor raises at submit time. Probing once and falling back to
    a serial map keeps the same engine running in the browser.
    """
    global _THREADS
    if _THREADS is None:
        try:
            t = threading.Thread(target=lambda: None)
            t.start()
            t.join()
            _THREADS = True
        except Exception:
            _THREADS = False
    return _THREADS


def parallel_map(fn: Callable[[T], R], items: Iterable[T], workers: int) -> list[R]:
    items = list(items)
    if workers <= 1 or len(items) < 2 or not threads_available():
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


@dataclass
class FundState:
    portfolio: Portfolio
    equity_curve: list[float] = field(default_factory=list)
    dates: list[date] = field(default_factory=list)
    history: list[CycleRecord] = field(default_factory=list)
    last_cycle: date | None = None


class Fund:
    """A running desk: a mandate plus its portfolio and its data feed."""

    def __init__(
        self,
        mandate: Mandate,
        provider: DataProvider | None = None,
        *,
        state: FundState | None = None,
        max_workers: int = 8,
    ) -> None:
        self.mandate = mandate
        self.provider = provider or get_provider(mandate.data_provider, seed=mandate.seed)
        self.llm_client = (
            LLMClient(
                model=mandate.llm.model,
                max_tokens=mandate.llm.max_tokens,
                temperature=mandate.llm.temperature,
            )
            if mandate.llm.enabled
            else None
        )
        self.models: list[AlphaModel] = self._build_models()
        self.pm = PortfolioManager(mandate)
        self.risk = RiskManager(mandate)
        self.executor = Executor(mandate.costs)
        self.state = state or FundState(portfolio=Portfolio(cash=mandate.starting_capital))
        self.max_workers = max_workers

    def _build_models(self) -> list[AlphaModel]:
        keys = list(self.mandate.alpha_models)
        if self.mandate.llm.enabled and "llm_analyst" not in keys:
            keys.append("llm_analyst")
            self.mandate.alpha_models["llm_analyst"] = self.mandate.llm.weight
            self.pm = PortfolioManager(self.mandate)
        return [build_model(k, self.llm_client) for k in keys]

    # ---- data ------------------------------------------------------------

    def build_context(self, ticker: str, as_of: date) -> AlphaContext:
        start = as_of - timedelta(days=int(self.mandate.lookback_days * 1.5))
        bars = [b for b in self.provider.prices(ticker, start, as_of) if b.day <= as_of]
        return AlphaContext(
            ticker=ticker,
            as_of=as_of,
            bars=bars,
            fundamentals=self.provider.fundamentals(ticker, as_of),
            news=[n for n in self.provider.news(ticker, as_of - timedelta(days=60), as_of) if n.day <= as_of],
            insiders=[
                t for t in self.provider.insider_trades(ticker, as_of - timedelta(days=180), as_of) if t.day <= as_of
            ],
        )

    def marks(self, contexts: dict[str, AlphaContext]) -> dict[str, float]:
        return {t: c.price for t, c in contexts.items() if c.price is not None}

    # ---- one cycle -------------------------------------------------------

    def run_cycle(self, tickers: list[str], as_of: date) -> CycleRecord:
        contexts = self._gather(tickers, as_of)
        prices = self.marks(contexts)

        # Carry forward the last known mark for anything we already hold but
        # that isn't in today's universe, so equity is never understated.
        for t in self.state.portfolio.positions:
            if t not in prices:
                prices[t] = self._last_known_price(t, as_of)

        equity_before = self.state.portfolio.value(prices)

        if self.state.last_cycle:
            self.executor.accrue(self.state.portfolio, prices, (as_of - self.state.last_cycle).days)

        signals = self._run_models(contexts)
        targets, decisions = self.pm.propose(signals, self.state.portfolio, prices)

        vols = {t: v for t, c in contexts.items() if (v := realized_vol(c.returns, 60)) is not None}
        report = self.risk.apply(
            targets,
            self.state.portfolio,
            prices,
            equity_curve=self.state.equity_curve,
            vol_estimates=vols,
        )

        # Reflect the risk manager's edits back onto the decisions so the audit
        # trail shows what was actually attempted, not what was wished for.
        for d in decisions:
            approved = report.targets.get(d.ticker, 0.0)
            if abs(approved - d.target_weight) > 1e-6:
                d.rationale += f" | risk adjusted {d.target_weight:.2%} -> {approved:.2%}"
                d.target_weight = round(approved, 4)
                d.action = _reaction(d.current_weight, approved)

        orders, _fills = self.executor.rebalance(self.state.portfolio, report.targets, prices)
        equity_after = self.state.portfolio.value(prices)

        record = CycleRecord(
            day=as_of,
            signals=[s for sigs in signals.values() for s in sigs],
            decisions=decisions,
            orders=orders,
            risk_notes=report.notes,
            equity_before=round(equity_before, 2),
            equity_after=round(equity_after, 2),
            prices={t: round(p, 4) for t, p in prices.items()},
        )
        self.state.history.append(record)
        self.state.equity_curve.append(equity_after)
        self.state.dates.append(as_of)
        self.state.last_cycle = as_of
        return record

    def mark_to_market(self, tickers: list[str], as_of: date) -> float:
        """Value the book on a non-rebalance day."""
        prices = {}
        for t in set(tickers) | set(self.state.portfolio.positions):
            prices[t] = self._last_known_price(t, as_of)
        return self.state.portfolio.value(prices)

    def exposure(self, tickers: list[str], as_of: date) -> dict[str, float]:
        prices = {t: self._last_known_price(t, as_of) for t in set(tickers) | set(self.state.portfolio.positions)}
        return summarize_exposure(self.state.portfolio, prices)

    # ---- internals -------------------------------------------------------

    def _gather(self, tickers: list[str], as_of: date) -> dict[str, AlphaContext]:
        built = parallel_map(lambda t: (t, self.build_context(t, as_of)), tickers, self.max_workers)
        return {t: c for t, c in built if c.bars}

    def _run_models(self, contexts: dict[str, AlphaContext]) -> dict[str, list[Signal]]:
        jobs = [(m, c) for c in contexts.values() for m in self.models]
        results = parallel_map(lambda job: job[0](job[1]), jobs, self.max_workers)
        out: dict[str, list[Signal]] = {t: [] for t in contexts}
        for sig in results:
            out[sig.ticker].append(sig)
        return out

    def _last_known_price(self, ticker: str, as_of: date) -> float:
        bars = self.provider.prices(ticker, as_of - timedelta(days=30), as_of)
        if bars:
            return bars[-1].close
        pos = self.state.portfolio.positions.get(ticker)
        return pos.cost_basis if pos else 0.0


def _reaction(current: float, target: float) -> str:
    delta = target - current
    if abs(delta) < 0.005:
        return "hold"
    if target < 0 and current >= 0:
        return "short"
    if current < 0 and target >= 0:
        return "cover"
    return "buy" if delta > 0 else "sell"
