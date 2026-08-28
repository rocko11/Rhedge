"""Market data abstraction.

Alpha models never talk to a vendor directly. They ask a `DataProvider` for
bars, fundamentals, news and insider activity as of a given date, and the
provider is responsible for not leaking the future.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Protocol

from ..types import Bar, Fundamentals, InsiderTrade, NewsItem


class DataProvider(Protocol):
    name: str

    def prices(self, ticker: str, start: date, end: date) -> list[Bar]:
        """Daily bars with day in [start, end], ascending."""
        ...

    def fundamentals(self, ticker: str, as_of: date) -> Fundamentals | None:
        """Most recent reported fundamentals *published on or before* as_of."""
        ...

    def news(self, ticker: str, start: date, end: date) -> list[NewsItem]:
        ...

    def insider_trades(self, ticker: str, start: date, end: date) -> list[InsiderTrade]:
        ...


class CachingProvider:
    """Memoizes provider calls for the life of a run.

    A backtest asks for the same ticker's history on every cycle, so this turns
    an O(cycles) vendor bill into O(1).
    """

    def __init__(self, inner: DataProvider) -> None:
        self.inner = inner
        self.name = f"cached:{getattr(inner, 'name', type(inner).__name__)}"
        self._prices: dict[tuple[str, date, date], list[Bar]] = {}
        self._fundamentals: dict[tuple[str, date], Fundamentals | None] = {}
        self._news: dict[tuple[str, date, date], list[NewsItem]] = {}
        self._insiders: dict[tuple[str, date, date], list[InsiderTrade]] = {}
        self.calls = 0

    def prices(self, ticker: str, start: date, end: date) -> list[Bar]:
        # Widen to a coarse key so slightly different windows still hit cache.
        key = (ticker, _floor_month(start), _ceil_month(end))
        if key not in self._prices:
            self.calls += 1
            self._prices[key] = self.inner.prices(ticker, key[1], key[2])
        return [b for b in self._prices[key] if start <= b.day <= end]

    def fundamentals(self, ticker: str, as_of: date) -> Fundamentals | None:
        key = (ticker, _floor_month(as_of))
        if key not in self._fundamentals:
            self.calls += 1
            self._fundamentals[key] = self.inner.fundamentals(ticker, as_of)
        return self._fundamentals[key]

    def news(self, ticker: str, start: date, end: date) -> list[NewsItem]:
        key = (ticker, _floor_month(start), _ceil_month(end))
        if key not in self._news:
            self.calls += 1
            self._news[key] = self.inner.news(ticker, key[1], key[2])
        return [n for n in self._news[key] if start <= n.day <= end]

    def insider_trades(self, ticker: str, start: date, end: date) -> list[InsiderTrade]:
        key = (ticker, _floor_month(start), _ceil_month(end))
        if key not in self._insiders:
            self.calls += 1
            self._insiders[key] = self.inner.insider_trades(ticker, key[1], key[2])
        return [t for t in self._insiders[key] if start <= t.day <= end]


def _floor_month(d: date) -> date:
    return d.replace(day=1)


def _ceil_month(d: date) -> date:
    nxt = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
    return nxt - timedelta(days=1)
