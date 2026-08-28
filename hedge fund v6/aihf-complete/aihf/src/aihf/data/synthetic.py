"""A deterministic synthetic market.

This exists so the whole pipeline — alpha models, risk, portfolio construction,
backtest, reporting — can be exercised end to end with no API keys and no
network. Every ticker gets a stable "personality" derived from a hash of its
symbol plus the mandate seed, so results are reproducible across runs and
machines.

It is a sandbox, not a simulator of any real security. Do not read anything
into the numbers it produces.
"""

from __future__ import annotations

import hashlib
from datetime import date, timedelta

import numpy as np

from ..types import Bar, Fundamentals, InsiderTrade, NewsItem

_INDEX_SYMBOLS = {"SPY", "QQQ", "IWM", "VTI", "DIA", "VOO", "^GSPC", "ACWI", "EFA"}


def _is_index(ticker: str) -> bool:
    return ticker.upper() in _INDEX_SYMBOLS


_HEADLINES = [
    ("{t} reports quarterly results above internal plan", 0.5),
    ("{t} guides next quarter below consensus", -0.5),
    ("{t} announces buyback authorization", 0.35),
    ("Analyst initiates coverage of {t} at overweight", 0.3),
    ("{t} discloses regulatory inquiry", -0.6),
    ("{t} names new chief financial officer", -0.1),
    ("{t} expands capacity at flagship facility", 0.25),
    ("Short seller publishes critical report on {t}", -0.7),
    ("{t} closes tuck-in acquisition", 0.15),
    ("Supply constraints weigh on {t} margins", -0.4),
]


class SyntheticProvider:
    """Generates a self-consistent price + fundamental history per ticker."""

    name = "synthetic"

    def __init__(self, seed: int = 7, origin: date | None = None) -> None:
        self.seed = seed
        # All paths start here so any requested window is a slice of one series.
        self.origin = origin or date(2015, 1, 1)
        self._paths: dict[str, tuple[list[date], np.ndarray, np.ndarray]] = {}
        self._market_cache: np.ndarray | None = None

    # ---- personality ------------------------------------------------------

    def _rng(self, ticker: str, salt: str = "") -> np.random.Generator:
        h = hashlib.sha256(f"{ticker}|{salt}|{self.seed}".encode()).digest()
        return np.random.default_rng(int.from_bytes(h[:8], "big"))

    def _traits(self, ticker: str) -> dict[str, float]:
        r = self._rng(ticker, "traits")
        return {
            "drift": float(r.normal(0.07, 0.09)),       # annualized
            "vol": float(np.clip(r.normal(0.28, 0.12), 0.10, 0.75)),
            "quality": float(np.clip(r.beta(2.2, 2.2), 0.02, 0.98)),
            "growth": float(np.clip(r.normal(0.10, 0.14), -0.25, 0.60)),
            "richness": float(np.clip(r.normal(1.0, 0.35), 0.35, 2.5)),  # valuation multiple scaler
            "leverage": float(np.clip(r.gamma(2.0, 0.35), 0.0, 3.0)),
            "beta": float(np.clip(r.normal(1.0, 0.35), 0.15, 2.2)),
        }

    def _market(self, n_days: int) -> np.ndarray:
        """The shared factor. Seeded off the mandate seed only, so every ticker
        in a run sees the same market."""
        cached = self._market_cache
        if cached is not None and cached.size >= n_days:
            return cached[:n_days]
        r = np.random.default_rng(self.seed * 1_000_003 + 17)
        dt = 1 / 252
        regime = np.cumsum(r.normal(0, 0.045, n_days))
        vol = 0.16 * np.exp(0.5 * np.tanh(regime))
        rets = (0.075 - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * r.normal(0, 1, n_days)
        # Rare, clustered market shocks — the thing drawdown stops exist for.
        shock_start = r.random(n_days) < 0.0025
        for i in np.flatnonzero(shock_start):
            span = slice(i, min(i + int(r.integers(5, 25)), n_days))
            rets[span] += r.normal(-0.008, 0.012, len(range(*span.indices(n_days))))
        self._market_cache = rets
        return rets

    # ---- prices -----------------------------------------------------------

    def _path(self, ticker: str, through: date) -> tuple[list[date], np.ndarray, np.ndarray]:
        need = (through - self.origin).days + 400
        cached = self._paths.get(ticker)
        if cached and len(cached[0]) * 7 / 5 >= need:
            return cached

        t = self._traits(ticker)
        r = self._rng(ticker, "path")
        n_days = int(need * 5 / 7) + 40

        dt = 1 / 252
        # A slow-moving vol regime makes momentum and drawdown logic meaningful.
        regime = np.cumsum(r.normal(0, 0.05, n_days))
        vol = t["vol"] * np.exp(0.35 * np.tanh(regime))

        # Every name loads on a shared market factor. Without one, a synthetic
        # universe is a basket of independent coin flips: beta comes out near
        # zero, diversification looks free, and the risk logic never gets
        # exercised the way it would be on real data.
        market = self._market(n_days)
        if _is_index(ticker):
            rets = market.copy()
        else:
            idio = r.normal(0, 1, n_days) * vol * np.sqrt(dt) * np.sqrt(max(1 - t["beta"] ** 2 * 0.45, 0.15))
            rets = (t["drift"] - 0.5 * vol**2) * dt + t["beta"] * market + idio
            # Occasional single-name gap events.
            rets = rets + (r.random(n_days) < 0.004) * r.normal(-0.02, 0.10, n_days)

        base = float(np.clip(r.lognormal(3.4, 0.7), 4, 900))
        close = base * np.exp(np.cumsum(rets))
        volume = np.abs(r.lognormal(14.0, 0.5, n_days) * (1 + 3 * np.abs(rets)))

        days: list[date] = []
        d = self.origin
        while len(days) < n_days:
            if d.weekday() < 5:
                days.append(d)
            d += timedelta(days=1)

        self._paths[ticker] = (days, close, volume)
        return self._paths[ticker]

    def prices(self, ticker: str, start: date, end: date) -> list[Bar]:
        days, close, volume = self._path(ticker, end)
        r = self._rng(ticker, "bars")
        out: list[Bar] = []
        for i, d in enumerate(days):
            if d < start:
                continue
            if d > end:
                break
            c = float(close[i])
            o = float(close[i - 1]) if i else c
            spread = abs(r.normal(0, 0.006)) * c + 1e-6
            out.append(
                Bar(
                    day=d,
                    open=round(o, 4),
                    high=round(max(o, c) + spread, 4),
                    low=round(max(0.01, min(o, c) - spread), 4),
                    close=round(c, 4),
                    volume=float(volume[i]),
                )
            )
        return out

    # ---- fundamentals -----------------------------------------------------

    def fundamentals(self, ticker: str, as_of: date) -> Fundamentals | None:
        bars = self.prices(ticker, as_of - timedelta(days=10), as_of)
        if not bars:
            return None
        px = bars[-1].close
        t = self._traits(ticker)
        r = self._rng(ticker, f"fund-{as_of.year}-{(as_of.month - 1) // 3}")

        shares = float(np.clip(r.lognormal(19.0, 0.8), 5e6, 8e9))
        market_cap = px * shares

        # Multiples are anchored to quality/growth so the valuation and quality
        # models see a coherent world rather than independent noise.
        base_ps = (1.0 + 6.0 * t["quality"] + 8.0 * max(t["growth"], 0)) * t["richness"]
        revenue = market_cap / max(base_ps, 0.4)
        gross_margin = float(np.clip(0.20 + 0.55 * t["quality"] + r.normal(0, 0.04), 0.05, 0.92))
        op_margin = float(np.clip(gross_margin * (0.15 + 0.55 * t["quality"]) + r.normal(0, 0.02), -0.20, 0.55))
        net_income = revenue * op_margin * 0.78
        fcf = net_income * float(np.clip(r.normal(1.0, 0.25), 0.1, 2.0))

        equity = max(revenue * (0.35 + 0.9 * t["quality"]), 1.0)
        debt = equity * t["leverage"]
        cash = max(revenue * 0.12 * float(np.clip(r.normal(1, 0.4), 0.05, 3)), 0.0)
        assets = equity + debt + cash
        cur_assets = assets * float(np.clip(r.normal(0.38, 0.10), 0.10, 0.80))
        cur_liab = max(cur_assets / float(np.clip(r.normal(1.9, 0.7), 0.4, 5.0)), 1.0)

        roe = net_income / equity
        roic = net_income / max(equity + debt - cash, 1.0)
        growth = float(np.clip(t["growth"] + r.normal(0, 0.05), -0.45, 0.90))

        history = []
        rev_i, ni_i, fcf_i = revenue, net_income, fcf
        for k in range(1, 6):  # five prior years, walked backwards
            g = growth * float(np.clip(r.normal(1.0, 0.35), -0.5, 2.0))
            rev_i = rev_i / (1 + g) if (1 + g) > 0.15 else rev_i * 0.9
            ni_i = ni_i / (1 + g * 1.25) if (1 + g * 1.25) > 0.15 else ni_i * 0.85
            fcf_i = fcf_i / (1 + g * 1.15) if (1 + g * 1.15) > 0.15 else fcf_i * 0.85
            history.append(
                {
                    "years_ago": float(k),
                    "revenue": float(rev_i),
                    "net_income": float(ni_i),
                    "free_cash_flow": float(fcf_i),
                }
            )

        return Fundamentals(
            ticker=ticker,
            as_of=as_of,
            market_cap=market_cap,
            shares_outstanding=shares,
            revenue=revenue,
            revenue_growth=growth,
            gross_margin=gross_margin,
            operating_margin=op_margin,
            net_income=net_income,
            free_cash_flow=fcf,
            total_assets=assets,
            total_liabilities=assets - equity,
            current_assets=cur_assets,
            current_liabilities=cur_liab,
            total_debt=debt,
            cash=cash,
            book_value=equity,
            return_on_equity=roe,
            return_on_invested_capital=roic,
            earnings_per_share=net_income / shares,
            dividend_per_share=max(0.0, net_income * 0.25 / shares) if t["quality"] > 0.55 else 0.0,
            history=history,
        )

    # ---- news & insiders --------------------------------------------------

    def news(self, ticker: str, start: date, end: date) -> list[NewsItem]:
        r = self._rng(ticker, f"news-{start.isoformat()}")
        span = max((end - start).days, 1)
        out: list[NewsItem] = []
        for _ in range(int(r.poisson(span / 9))):
            tmpl, base = _HEADLINES[int(r.integers(0, len(_HEADLINES)))]
            out.append(
                NewsItem(
                    day=start + timedelta(days=int(r.integers(0, span + 1))),
                    headline=tmpl.format(t=ticker),
                    source="synthetic-wire",
                    sentiment=float(np.clip(base + r.normal(0, 0.15), -1, 1)),
                )
            )
        return sorted(out, key=lambda n: n.day)

    def insider_trades(self, ticker: str, start: date, end: date) -> list[InsiderTrade]:
        r = self._rng(ticker, f"insider-{start.isoformat()}")
        t = self._traits(ticker)
        span = max((end - start).days, 1)
        out: list[InsiderTrade] = []
        for _ in range(int(r.poisson(span / 20))):
            buy = r.random() < (0.35 + 0.3 * t["quality"])
            shares = float(r.lognormal(8.5, 1.1)) * (1 if buy else -1)
            bars = self.prices(ticker, start, end)
            px = bars[-1].close if bars else 50.0
            out.append(
                InsiderTrade(
                    day=start + timedelta(days=int(r.integers(0, span + 1))),
                    shares=shares,
                    value=shares * px,
                )
            )
        return sorted(out, key=lambda x: x.day)
