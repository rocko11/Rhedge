"""Alpha model plumbing.

An alpha model is a pure function from (ticker, point-in-time data) to a
`Signal`. It holds no state, does no I/O, and knows nothing about the
portfolio — that keeps every model independently backtestable and makes the
combination step in `portfolio.py` the only place sizing decisions happen.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property

import numpy as np

from ..types import Bar, Direction, Fundamentals, InsiderTrade, NewsItem, Signal


@dataclass
class AlphaContext:
    """Everything a model is allowed to see, as of `as_of`."""

    ticker: str
    as_of: date
    bars: list[Bar]
    fundamentals: Fundamentals | None = None
    news: list[NewsItem] = field(default_factory=list)
    insiders: list[InsiderTrade] = field(default_factory=list)

    @cached_property
    def closes(self) -> np.ndarray:
        return np.array([b.close for b in self.bars], dtype=float)

    @cached_property
    def volumes(self) -> np.ndarray:
        return np.array([b.volume for b in self.bars], dtype=float)

    @cached_property
    def returns(self) -> np.ndarray:
        c = self.closes
        if c.size < 2:
            return np.array([], dtype=float)
        return np.diff(c) / c[:-1]

    @property
    def price(self) -> float | None:
        return float(self.closes[-1]) if self.closes.size else None

    def has_history(self, days: int) -> bool:
        return self.closes.size >= days


# ---- indicators -----------------------------------------------------------


def sma(x: np.ndarray, window: int) -> float | None:
    if x.size < window or window <= 0:
        return None
    return float(x[-window:].mean())


def rsi(x: np.ndarray, window: int = 14) -> float | None:
    if x.size < window + 1:
        return None
    d = np.diff(x[-(window + 1):])
    up = d.clip(min=0).mean()
    down = -d.clip(max=0).mean()
    if down == 0:
        return 100.0 if up > 0 else 50.0
    return float(100 - 100 / (1 + up / down))


def realized_vol(rets: np.ndarray, window: int = 60) -> float | None:
    if rets.size < max(window // 2, 10):
        return None
    seg = rets[-window:]
    return float(seg.std(ddof=1) * np.sqrt(252))


def total_return(x: np.ndarray, window: int) -> float | None:
    if x.size < window + 1:
        return None
    return float(x[-1] / x[-window - 1] - 1)


def max_drawdown(x: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    peak = np.maximum.accumulate(x)
    return float((x / peak - 1).min())


def cagr_from_history(history: list[dict], key: str) -> float | None:
    """Compound growth implied by a provider's backward-walked history rows."""
    if not history:
        return None
    rows = sorted(history, key=lambda r: r.get("years_ago", 0))
    oldest = rows[-1]
    span = float(oldest.get("years_ago") or 0)
    old = oldest.get(key)
    if not span or old is None or old <= 0:
        return None
    return None if old <= 0 else None


# ---- scoring --------------------------------------------------------------


@dataclass
class Scorecard:
    """Accumulates weighted checks, then converts them into a Signal.

    Each check contributes `points` out of `weight`. Checks whose inputs are
    missing are skipped entirely rather than scored zero, so a ticker with thin
    fundamental coverage produces a low-confidence signal instead of a
    spuriously bearish one.
    """

    model: str
    ticker: str
    _earned: float = 0.0
    _possible: float = 0.0
    _skipped: float = 0.0
    notes: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def check(self, name: str, passed: bool | None, weight: float = 1.0, note: str = "") -> None:
        """passed=None means 'no data' — the check is dropped, not failed."""
        if passed is None:
            self._skipped += weight
            return
        self._possible += weight
        if passed:
            self._earned += weight
        self.notes.append(f"{'PASS' if passed else 'FAIL'} {name}{f' ({note})' if note else ''}")

    def graded(self, name: str, value: float | None, lo: float, hi: float, weight: float = 1.0, note: str = "") -> None:
        """Score a continuous value: <=lo earns nothing, >=hi earns full weight."""
        if value is None or not np.isfinite(value):
            self._skipped += weight
            return
        frac = float(np.clip((value - lo) / (hi - lo), 0.0, 1.0)) if hi != lo else 0.0
        self._possible += weight
        self._earned += frac * weight
        self.notes.append(f"{name}={_fmt(value)} -> {frac:.0%}{f' ({note})' if note else ''}")

    @property
    def coverage(self) -> float:
        total = self._possible + self._skipped
        return 1.0 if total == 0 else self._possible / total

    @property
    def ratio(self) -> float:
        return 0.5 if self._possible == 0 else self._earned / self._possible

    def to_signal(self, bull_at: float = 0.60, bear_at: float = 0.40, headline: str = "") -> Signal:
        ratio = self.ratio
        if ratio >= bull_at:
            direction: Direction = "bullish"
            raw = (ratio - bull_at) / max(1 - bull_at, 1e-9)
        elif ratio <= bear_at:
            direction = "bearish"
            raw = (bear_at - ratio) / max(bear_at, 1e-9)
        else:
            direction = "neutral"
            raw = 0.0

        # Thin data caps how strongly we are willing to speak.
        conviction = float(np.clip(raw, 0, 1)) * (0.35 + 0.65 * self.coverage)
        detail = "; ".join(self.notes[:6]) or "no scoreable inputs"
        rationale = f"{headline} {detail}".strip() if headline else detail
        return Signal(
            model=self.model,
            ticker=self.ticker,
            direction=direction,
            conviction=round(float(np.clip(conviction, 0, 1)), 4),
            rationale=rationale,
            metrics={**self.metrics, "score_ratio": round(ratio, 4), "coverage": round(self.coverage, 4)},
        )


def _fmt(v: float) -> str:
    if abs(v) >= 1e9:
        return f"{v/1e9:.2f}B"
    if abs(v) >= 1e6:
        return f"{v/1e6:.1f}M"
    if abs(v) < 1:
        return f"{v:.2%}"
    return f"{v:.2f}"


# ---- model interface ------------------------------------------------------


class AlphaModel(ABC):
    key: str = "base"
    label: str = "Base"
    description: str = ""
    #: Minimum trading days of price history before the model will speak.
    min_history: int = 60

    @abstractmethod
    def evaluate(self, ctx: AlphaContext) -> Signal:  # pragma: no cover - interface
        ...

    def __call__(self, ctx: AlphaContext) -> Signal:
        if not ctx.has_history(self.min_history):
            return Signal(
                model=self.key,
                ticker=ctx.ticker,
                direction="neutral",
                conviction=0.0,
                rationale=f"insufficient history ({ctx.closes.size} bars, need {self.min_history})",
            )
        try:
            return self.evaluate(ctx)
        except Exception as exc:  # a broken model must not take down the fund
            return Signal(
                model=self.key,
                ticker=ctx.ticker,
                direction="neutral",
                conviction=0.0,
                rationale=f"model error: {type(exc).__name__}: {exc}",
            )

    def new_card(self, ctx: AlphaContext) -> Scorecard:
        return Scorecard(model=self.key, ticker=ctx.ticker)
