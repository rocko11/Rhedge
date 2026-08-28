"""Live data providers.

Two adapters ship here. Neither is required to run the fund — the synthetic
provider covers that — but both are drop-in when you want real history.

  financialdatasets : prices + fundamentals + news + insider trades (API key)
  yfinance          : prices + a thin fundamentals view (no key, best effort)
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from typing import Any

from ..types import Bar, Fundamentals, InsiderTrade, NewsItem

FD_BASE = "https://api.financialdatasets.ai"


class ProviderUnavailable(RuntimeError):
    pass


class FinancialDatasetsProvider:
    """Adapter for financialdatasets.ai.

    Set FINANCIAL_DATASETS_API_KEY in the environment (or pass api_key).
    """

    name = "financialdatasets"

    def __init__(self, api_key: str | None = None, timeout: int = 30) -> None:
        try:
            import requests  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ProviderUnavailable("pip install requests to use this provider") from exc
        self.api_key = api_key or os.environ.get("FINANCIAL_DATASETS_API_KEY")
        if not self.api_key:
            raise ProviderUnavailable(
                "FINANCIAL_DATASETS_API_KEY is not set. Export it, put it in .env, "
                "or run with --provider synthetic."
            )
        self.timeout = timeout

    def _get(self, path: str, **params: Any) -> dict:
        import requests

        resp = requests.get(
            f"{FD_BASE}{path}",
            params={k: v for k, v in params.items() if v is not None},
            headers={"X-API-KEY": self.api_key},
            timeout=self.timeout,
        )
        if resp.status_code == 401:
            raise ProviderUnavailable("Financial Datasets rejected the API key (401).")
        if resp.status_code == 429:
            raise ProviderUnavailable("Financial Datasets rate limit hit (429). Back off and retry.")
        resp.raise_for_status()
        return resp.json() or {}

    def prices(self, ticker: str, start: date, end: date) -> list[Bar]:
        data = self._get(
            "/prices/",
            ticker=ticker,
            interval="day",
            interval_multiplier=1,
            start_date=start.isoformat(),
            end_date=end.isoformat(),
        )
        out: list[Bar] = []
        for row in data.get("prices", []):
            stamp = str(row.get("time") or row.get("date") or "")[:10]
            if not stamp:
                continue
            out.append(
                Bar(
                    day=date.fromisoformat(stamp),
                    open=float(row.get("open", 0) or 0),
                    high=float(row.get("high", 0) or 0),
                    low=float(row.get("low", 0) or 0),
                    close=float(row.get("close", 0) or 0),
                    volume=float(row.get("volume", 0) or 0),
                )
            )
        return sorted(out, key=lambda b: b.day)

    def fundamentals(self, ticker: str, as_of: date) -> Fundamentals | None:
        data = self._get(
            "/financial-metrics/",
            ticker=ticker,
            period="ttm",
            limit=1,
            report_period_lte=as_of.isoformat(),
        )
        rows = data.get("financial_metrics") or []
        if not rows:
            return None
        m = rows[0]
        return Fundamentals(
            ticker=ticker,
            as_of=as_of,
            market_cap=_f(m.get("market_cap")),
            revenue=_f(m.get("revenue")),
            revenue_growth=_f(m.get("revenue_growth")),
            gross_margin=_f(m.get("gross_margin")),
            operating_margin=_f(m.get("operating_margin")),
            net_income=_f(m.get("net_income")),
            free_cash_flow=_f(m.get("free_cash_flow")),
            total_debt=_f(m.get("total_debt")),
            cash=_f(m.get("cash_and_equivalents")),
            book_value=_f(m.get("shareholders_equity")),
            return_on_equity=_f(m.get("return_on_equity")),
            return_on_invested_capital=_f(m.get("return_on_invested_capital")),
            earnings_per_share=_f(m.get("earnings_per_share")),
            current_assets=_f(m.get("current_assets")),
            current_liabilities=_f(m.get("current_liabilities")),
        )

    def news(self, ticker: str, start: date, end: date) -> list[NewsItem]:
        try:
            data = self._get(
                "/news/", ticker=ticker, start_date=start.isoformat(), end_date=end.isoformat(), limit=100
            )
        except Exception:
            return []
        out = []
        for row in data.get("news", []):
            stamp = str(row.get("date") or "")[:10]
            if not stamp:
                continue
            out.append(
                NewsItem(
                    day=date.fromisoformat(stamp),
                    headline=str(row.get("title") or ""),
                    source=str(row.get("source") or ""),
                    sentiment=_sentiment_label(row.get("sentiment")),
                )
            )
        return out

    def insider_trades(self, ticker: str, start: date, end: date) -> list[InsiderTrade]:
        try:
            data = self._get(
                "/insider-trades/",
                ticker=ticker,
                filing_date_gte=start.isoformat(),
                filing_date_lte=end.isoformat(),
                limit=200,
            )
        except Exception:
            return []
        out = []
        for row in data.get("insider_trades", []):
            stamp = str(row.get("filing_date") or row.get("transaction_date") or "")[:10]
            if not stamp:
                continue
            shares = _f(row.get("transaction_shares")) or 0.0
            out.append(
                InsiderTrade(
                    day=date.fromisoformat(stamp),
                    shares=shares,
                    value=_f(row.get("transaction_value")) or 0.0,
                )
            )
        return out


class YFinanceProvider:
    """Free price history via yfinance. Fundamental coverage is thin and is
    reported as of *today*, not point-in-time — fine for live runs, but it
    introduces look-ahead in a backtest. Prefer a point-in-time vendor there."""

    name = "yfinance"

    def __init__(self) -> None:
        try:
            import yfinance  # noqa: F401
        except ImportError as exc:
            raise ProviderUnavailable("pip install yfinance to use this provider") from exc

    def prices(self, ticker: str, start: date, end: date) -> list[Bar]:
        import yfinance as yf

        df = yf.Ticker(ticker).history(
            start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(), auto_adjust=True
        )
        out: list[Bar] = []
        for idx, row in df.iterrows():
            out.append(
                Bar(
                    day=idx.date(),
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=float(row["Volume"]),
                )
            )
        return out

    def fundamentals(self, ticker: str, as_of: date) -> Fundamentals | None:
        import yfinance as yf

        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            return None
        if not info:
            return None
        return Fundamentals(
            ticker=ticker,
            as_of=as_of,
            market_cap=_f(info.get("marketCap")),
            shares_outstanding=_f(info.get("sharesOutstanding")),
            revenue=_f(info.get("totalRevenue")),
            revenue_growth=_f(info.get("revenueGrowth")),
            gross_margin=_f(info.get("grossMargins")),
            operating_margin=_f(info.get("operatingMargins")),
            net_income=_f(info.get("netIncomeToCommon")),
            free_cash_flow=_f(info.get("freeCashflow")),
            total_debt=_f(info.get("totalDebt")),
            cash=_f(info.get("totalCash")),
            book_value=_f(info.get("bookValue")) and _f(info.get("bookValue")) * (_f(info.get("sharesOutstanding")) or 1),
            return_on_equity=_f(info.get("returnOnEquity")),
            earnings_per_share=_f(info.get("trailingEps")),
            dividend_per_share=_f(info.get("dividendRate")),
        )

    def news(self, ticker: str, start: date, end: date) -> list[NewsItem]:
        return []

    def insider_trades(self, ticker: str, start: date, end: date) -> list[InsiderTrade]:
        return []


def _f(v: Any) -> float | None:
    try:
        if v is None:
            return None
        out = float(v)
        return out if out == out else None  # drop NaN
    except (TypeError, ValueError):
        return None


def _sentiment_label(v: Any) -> float | None:
    if isinstance(v, (int, float)):
        return float(v)
    mapping = {"positive": 0.6, "neutral": 0.0, "negative": -0.6}
    return mapping.get(str(v).lower()) if v else None
