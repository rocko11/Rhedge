"""Core domain types for the AI hedge fund."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

Direction = Literal["bullish", "bearish", "neutral"]
Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class Bar:
    """One daily OHLCV observation."""

    day: date
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class Fundamentals:
    """Point-in-time fundamental snapshot for a ticker.

    Every field is optional: providers differ in coverage, and alpha models are
    written to degrade rather than crash when a field is missing.
    """

    ticker: str
    as_of: date
    market_cap: float | None = None
    shares_outstanding: float | None = None
    revenue: float | None = None
    revenue_growth: float | None = None  # yoy, as a decimal
    gross_margin: float | None = None
    operating_margin: float | None = None
    net_income: float | None = None
    free_cash_flow: float | None = None
    total_assets: float | None = None
    total_liabilities: float | None = None
    current_assets: float | None = None
    current_liabilities: float | None = None
    total_debt: float | None = None
    cash: float | None = None
    book_value: float | None = None
    return_on_equity: float | None = None
    return_on_invested_capital: float | None = None
    earnings_per_share: float | None = None
    dividend_per_share: float | None = None
    history: list[dict[str, float]] = field(default_factory=list)  # prior periods

    @property
    def enterprise_value(self) -> float | None:
        if self.market_cap is None:
            return None
        return self.market_cap + (self.total_debt or 0.0) - (self.cash or 0.0)

    @property
    def net_debt_to_equity(self) -> float | None:
        if self.book_value in (None, 0):
            return None
        return ((self.total_debt or 0.0) - (self.cash or 0.0)) / self.book_value

    @property
    def current_ratio(self) -> float | None:
        if not self.current_liabilities:
            return None
        return (self.current_assets or 0.0) / self.current_liabilities


@dataclass(frozen=True)
class NewsItem:
    day: date
    headline: str
    source: str = ""
    sentiment: float | None = None  # -1..1 if the provider scores it


@dataclass(frozen=True)
class InsiderTrade:
    day: date
    shares: float  # positive = buy, negative = sell
    value: float


@dataclass
class Signal:
    """One alpha model's view on one ticker."""

    model: str
    ticker: str
    direction: Direction
    conviction: float  # 0.0 .. 1.0
    rationale: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float:
        """Signed conviction in [-1, 1]."""
        if self.direction == "bullish":
            return self.conviction
        if self.direction == "bearish":
            return -self.conviction
        return 0.0


@dataclass
class Position:
    ticker: str
    shares: float = 0.0
    cost_basis: float = 0.0  # average price paid per share

    def market_value(self, price: float) -> float:
        return self.shares * price

    def unrealized_pnl(self, price: float) -> float:
        return (price - self.cost_basis) * self.shares


@dataclass
class Portfolio:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    realized_pnl: float = 0.0

    def value(self, prices: dict[str, float]) -> float:
        equity = self.cash
        for tkr, pos in self.positions.items():
            px = prices.get(tkr)
            if px is not None:
                equity += pos.market_value(px)
        return equity

    def weight(self, ticker: str, prices: dict[str, float]) -> float:
        total = self.value(prices)
        if total <= 0:
            return 0.0
        pos = self.positions.get(ticker)
        px = prices.get(ticker)
        if pos is None or px is None:
            return 0.0
        return pos.market_value(px) / total

    def gross_exposure(self, prices: dict[str, float]) -> float:
        total = self.value(prices)
        if total <= 0:
            return 0.0
        return sum(abs(p.market_value(prices.get(t, 0.0))) for t, p in self.positions.items()) / total

    def net_exposure(self, prices: dict[str, float]) -> float:
        total = self.value(prices)
        if total <= 0:
            return 0.0
        return sum(p.market_value(prices.get(t, 0.0)) for t, p in self.positions.items()) / total


@dataclass
class Order:
    ticker: str
    side: Side
    shares: float
    reason: str = ""

    def signed_shares(self) -> float:
        return self.shares if self.side == "buy" else -self.shares


@dataclass
class Decision:
    """Portfolio manager's final call on one ticker for one cycle."""

    ticker: str
    action: Literal["buy", "sell", "short", "cover", "hold"]
    target_weight: float
    current_weight: float
    conviction: float
    score: float  # signed blend in [-1, 1]; conviction is its magnitude
    rationale: str
    signals: list[Signal] = field(default_factory=list)


@dataclass
class CycleRecord:
    """Everything that happened in one rebalance cycle. This is the audit trail."""

    day: date
    signals: list[Signal]
    decisions: list[Decision]
    orders: list[Order]
    risk_notes: list[str]
    equity_before: float
    equity_after: float
    prices: dict[str, float]
