"""The quantitative alpha models.

Each one encodes a recognisable school of investing as an explicit, auditable
scorecard. They are named for the discipline rather than for any individual —
these are mechanical screens in the spirit of well-documented methodologies,
not impersonations of anybody's judgement.
"""

from __future__ import annotations

import numpy as np

from ..types import Signal
from .base import (
    AlphaContext,
    AlphaModel,
    max_drawdown,
    realized_vol,
    rsi,
    sma,
    total_return,
)


# --------------------------------------------------------------------------
# Deep value — Graham-and-Dodd style statistical cheapness
# --------------------------------------------------------------------------
class DeepValueModel(AlphaModel):
    key = "value"
    label = "Deep Value"
    description = "Statistical cheapness with a balance-sheet safety check (Graham-and-Dodd style)."

    def evaluate(self, ctx: AlphaContext) -> Signal:
        card = self.new_card(ctx)
        f = ctx.fundamentals
        if f is None or not f.market_cap:
            return card.to_signal(headline="no fundamentals.")

        mc = f.market_cap
        pe = mc / f.net_income if f.net_income and f.net_income > 0 else None
        pb = mc / f.book_value if f.book_value and f.book_value > 0 else None
        pfcf = mc / f.free_cash_flow if f.free_cash_flow and f.free_cash_flow > 0 else None
        ncav = None
        if f.current_assets is not None and f.total_liabilities is not None:
            ncav = (f.current_assets - f.total_liabilities) / mc

        card.metrics.update({"pe": pe, "pb": pb, "pfcf": pfcf, "ncav_to_mcap": ncav})

        # Cheap is good, so the graded ranges run downward.
        card.graded("P/E", -pe if pe else None, -30, -8, weight=1.5, note="lower is better")
        card.graded("P/B", -pb if pb else None, -5.0, -0.9, weight=1.2)
        card.graded("P/FCF", -pfcf if pfcf else None, -35, -10, weight=1.2)
        card.check("earnings positive", (f.net_income or 0) > 0, weight=1.0)
        card.check(
            "current ratio > 1.5",
            None if f.current_ratio is None else f.current_ratio > 1.5,
            weight=1.0,
            note=f"{f.current_ratio:.2f}" if f.current_ratio else "",
        )
        card.check(
            "net debt / equity < 1",
            None if f.net_debt_to_equity is None else f.net_debt_to_equity < 1.0,
            weight=1.0,
        )
        card.check("trades below net current assets", None if ncav is None else ncav > 1.0, weight=0.8)
        card.check("pays a dividend", (f.dividend_per_share or 0) > 0, weight=0.3)

        # Graham wanted stability, not just cheapness: penalize an earnings
        # record that has swung negative.
        if f.history:
            neg = sum(1 for r in f.history if (r.get("net_income") or 0) <= 0)
            card.check("no loss years in history", neg == 0, weight=1.0, note=f"{neg} loss yrs")

        return card.to_signal(bull_at=0.62, bear_at=0.35, headline="Deep value screen:")


# --------------------------------------------------------------------------
# Quality — durable returns on capital
# --------------------------------------------------------------------------
class QualityModel(AlphaModel):
    key = "quality"
    label = "Quality Compounder"
    description = "Durable, high returns on capital funded conservatively."

    def evaluate(self, ctx: AlphaContext) -> Signal:
        card = self.new_card(ctx)
        f = ctx.fundamentals
        if f is None:
            return card.to_signal(headline="no fundamentals.")

        fcf_margin = f.free_cash_flow / f.revenue if f.revenue and f.free_cash_flow is not None else None
        fcf_conversion = (
            f.free_cash_flow / f.net_income if f.net_income and f.net_income > 0 and f.free_cash_flow is not None else None
        )
        card.metrics.update(
            {
                "roic": f.return_on_invested_capital,
                "roe": f.return_on_equity,
                "fcf_margin": fcf_margin,
                "gross_margin": f.gross_margin,
            }
        )

        card.graded("ROIC", f.return_on_invested_capital, 0.05, 0.22, weight=2.0)
        card.graded("ROE", f.return_on_equity, 0.06, 0.25, weight=1.2)
        card.graded("gross margin", f.gross_margin, 0.20, 0.65, weight=1.0)
        card.graded("operating margin", f.operating_margin, 0.03, 0.28, weight=1.2)
        card.graded("FCF margin", fcf_margin, 0.02, 0.22, weight=1.2)
        card.check(
            "FCF converts earnings (>0.8x)",
            None if fcf_conversion is None else fcf_conversion > 0.8,
            weight=1.0,
        )
        card.check(
            "net debt / equity < 1.5",
            None if f.net_debt_to_equity is None else f.net_debt_to_equity < 1.5,
            weight=1.2,
        )

        # Consistency: a compounder should not have a jagged profit record.
        if len(f.history) >= 3:
            ni = [r.get("net_income") for r in f.history if r.get("net_income") is not None]
            if ni:
                card.check("profitable every year on record", all(v > 0 for v in ni), weight=1.5)

        # Low realized volatility is a weak but real proxy for business stability.
        vol = realized_vol(ctx.returns, 250)
        card.graded("stability (inverse vol)", None if vol is None else -vol, -0.55, -0.18, weight=0.6)

        return card.to_signal(bull_at=0.60, bear_at=0.38, headline="Quality screen:")


# --------------------------------------------------------------------------
# Growth — durable top-line expansion with improving unit economics
# --------------------------------------------------------------------------
class GrowthModel(AlphaModel):
    key = "growth"
    label = "Growth"
    description = "Revenue expansion backed by improving margins and cash generation."

    def evaluate(self, ctx: AlphaContext) -> Signal:
        card = self.new_card(ctx)
        f = ctx.fundamentals
        if f is None:
            return card.to_signal(headline="no fundamentals.")

        rev_cagr = _cagr(f.revenue, f.history, "revenue")
        fcf_cagr = _cagr(f.free_cash_flow, f.history, "free_cash_flow")
        card.metrics.update({"revenue_growth": f.revenue_growth, "revenue_cagr": rev_cagr, "fcf_cagr": fcf_cagr})

        card.graded("revenue growth (yoy)", f.revenue_growth, 0.02, 0.30, weight=2.0)
        card.graded("revenue CAGR", rev_cagr, 0.02, 0.25, weight=1.5)
        card.graded("FCF CAGR", fcf_cagr, -0.05, 0.25, weight=1.0)
        card.graded("gross margin", f.gross_margin, 0.25, 0.70, weight=0.8)
        card.check("growth is accelerating", _accelerating(f.revenue_growth, rev_cagr), weight=1.2)
        card.check(
            "growth is self-funded (FCF > 0)",
            None if f.free_cash_flow is None else f.free_cash_flow > 0,
            weight=1.0,
        )
        # Growth without price confirmation is a value trap in disguise.
        mom = total_return(ctx.closes, 126)
        card.graded("6m price confirmation", mom, -0.15, 0.25, weight=0.8)

        return card.to_signal(bull_at=0.60, bear_at=0.35, headline="Growth screen:")


# --------------------------------------------------------------------------
# Momentum / technicals
# --------------------------------------------------------------------------
class MomentumModel(AlphaModel):
    key = "momentum"
    label = "Momentum"
    description = "Trend, relative strength and drawdown state from price alone."
    min_history = 260

    def evaluate(self, ctx: AlphaContext) -> Signal:
        card = self.new_card(ctx)
        c = ctx.closes

        mom_12_1 = None
        if c.size > 273:  # 12-month return, skipping the last month
            mom_12_1 = float(c[-22] / c[-273] - 1)
        mom_3m = total_return(c, 63)
        ma50, ma200 = sma(c, 50), sma(c, 200)
        r = rsi(c, 14)
        vol = realized_vol(ctx.returns, 60)
        dd = max_drawdown(c[-252:]) if c.size >= 252 else max_drawdown(c)
        risk_adj = None if not (mom_12_1 is not None and vol) else mom_12_1 / max(vol, 1e-6)

        card.metrics.update({"mom_12_1": mom_12_1, "mom_3m": mom_3m, "rsi": r, "vol": vol, "drawdown_1y": dd})

        card.graded("12-1 momentum", mom_12_1, -0.15, 0.35, weight=2.0)
        card.graded("3m momentum", mom_3m, -0.10, 0.18, weight=1.0)
        card.graded("risk-adjusted momentum", risk_adj, -0.5, 1.5, weight=1.2)
        card.check(
            "price above 200d MA",
            None if ma200 is None else float(c[-1]) > ma200,
            weight=1.5,
        )
        card.check("50d above 200d MA", None if (ma50 is None or ma200 is None) else ma50 > ma200, weight=1.0)
        # Mild mean-reversion tilt: chase trend, not blow-off tops.
        card.check("RSI not overbought (<75)", None if r is None else r < 75, weight=0.6, note=f"{r:.0f}" if r else "")
        card.check("RSI not capitulating (>25)", None if r is None else r > 25, weight=0.6)
        card.graded("shallow drawdown", dd, -0.45, -0.05, weight=0.8)

        return card.to_signal(bull_at=0.58, bear_at=0.40, headline="Trend read:")


# --------------------------------------------------------------------------
# Intrinsic valuation
# --------------------------------------------------------------------------
class ValuationModel(AlphaModel):
    key = "valuation"
    label = "Intrinsic Valuation"
    description = "Two-stage FCF discount plus an owner-earnings cross-check; scores margin of safety."

    discount_rate = 0.10
    terminal_growth = 0.025
    years = 5

    def evaluate(self, ctx: AlphaContext) -> Signal:
        card = self.new_card(ctx)
        f = ctx.fundamentals
        if f is None or not f.market_cap:
            return card.to_signal(headline="no fundamentals.")

        growth = float(np.clip(f.revenue_growth if f.revenue_growth is not None else 0.03, -0.10, 0.25))

        dcf = self._two_stage(f.free_cash_flow, growth)
        owner = self._two_stage(self._owner_earnings(f), growth * 0.75)

        estimates = [v for v in (dcf, owner) if v and v > 0]
        if not estimates:
            return card.to_signal(headline="Valuation: no positive cash flow to discount.")

        intrinsic = float(np.mean(estimates))
        equity_value = intrinsic - (f.total_debt or 0.0) + (f.cash or 0.0)
        mos = equity_value / f.market_cap - 1.0
        spread = (max(estimates) - min(estimates)) / max(intrinsic, 1.0) if len(estimates) > 1 else 0.0

        card.metrics.update(
            {"dcf": dcf, "owner_earnings_value": owner, "intrinsic_equity": equity_value, "margin_of_safety": mos}
        )
        card.graded("margin of safety", mos, -0.30, 0.45, weight=3.0, note=f"{mos:+.0%}")
        card.check("cheap on 20% MoS hurdle", mos > 0.20, weight=1.5)
        card.check("methods agree within 40%", spread < 0.40, weight=0.8, note=f"spread {spread:.0%}")
        card.check("positive free cash flow", (f.free_cash_flow or 0) > 0, weight=1.0)

        return card.to_signal(
            bull_at=0.58, bear_at=0.35, headline=f"Intrinsic value implies {mos:+.0%} vs price."
        )

    def _two_stage(self, cash_flow: float | None, growth: float) -> float | None:
        if cash_flow is None or cash_flow <= 0:
            return None
        r, g = self.discount_rate, self.terminal_growth
        pv = 0.0
        cf = cash_flow
        for t in range(1, self.years + 1):
            cf *= 1 + growth
            pv += cf / (1 + r) ** t
        terminal = cf * (1 + g) / (r - g)
        return pv + terminal / (1 + r) ** self.years

    @staticmethod
    def _owner_earnings(f) -> float | None:
        """Net income plus a rough non-cash add-back, less maintenance capex.

        Providers rarely split maintenance from growth capex, so this uses FCF
        as the anchor and blends toward net income — a deliberately crude
        cross-check on the primary DCF, not a second opinion of equal weight.
        """
        if f.free_cash_flow is None and f.net_income is None:
            return None
        parts = [v for v in (f.free_cash_flow, f.net_income) if v is not None]
        return float(np.mean(parts))


# --------------------------------------------------------------------------
# Sentiment — news tone and insider behaviour
# --------------------------------------------------------------------------
class SentimentModel(AlphaModel):
    key = "sentiment"
    label = "Sentiment & Insiders"
    description = "News tone plus net insider buying. Deliberately low weight — it is noisy."
    min_history = 20

    def evaluate(self, ctx: AlphaContext) -> Signal:
        card = self.new_card(ctx)

        scored = [n.sentiment for n in ctx.news if n.sentiment is not None]
        news_tone = float(np.mean(scored)) if scored else None
        n_news = len(scored)

        buys = sum(t.shares for t in ctx.insiders if t.shares > 0)
        sells = -sum(t.shares for t in ctx.insiders if t.shares < 0)
        net_ratio = None
        if buys + sells > 0:
            net_ratio = (buys - sells) / (buys + sells)

        card.metrics.update({"news_tone": news_tone, "news_count": n_news, "insider_net_ratio": net_ratio})

        card.graded("news tone", news_tone, -0.35, 0.35, weight=1.5 if n_news >= 3 else 0.6)
        card.graded("net insider buying", net_ratio, -0.4, 0.4, weight=1.5)
        card.check("no severe negative headline", None if not scored else min(scored) > -0.65, weight=0.8)

        return card.to_signal(bull_at=0.62, bear_at=0.38, headline="Sentiment:")


# --------------------------------------------------------------------------


def _cagr(latest: float | None, history: list[dict], key: str) -> float | None:
    if latest is None or latest <= 0 or not history:
        return None
    rows = [r for r in history if (r.get(key) or 0) > 0 and r.get("years_ago")]
    if not rows:
        return None
    oldest = max(rows, key=lambda r: r["years_ago"])
    span = float(oldest["years_ago"])
    old = float(oldest[key])
    if span <= 0 or old <= 0:
        return None
    return float((latest / old) ** (1 / span) - 1)


def _accelerating(recent: float | None, trend: float | None) -> bool | None:
    if recent is None or trend is None:
        return None
    return recent > trend
