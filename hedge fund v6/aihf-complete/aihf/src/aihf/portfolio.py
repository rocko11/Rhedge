"""Portfolio construction and execution.

Two responsibilities, kept separate:

  PortfolioManager  blends model signals into desired target weights
  Executor          turns approved target weights into fills, with costs

Nothing here re-examines the merits of a security. By this point the alpha
models have spoken and the risk manager has vetoed what it needed to; this
layer only does arithmetic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .mandate import Costs, Mandate
from .types import Decision, Order, Portfolio, Position, Signal


class PortfolioManager:
    """Blends signals into target weights.

    Sizing is conviction-proportional rather than equal-weight: a name three
    models like strongly should be bigger than one that squeaked past a single
    screen. The `min_conviction` gate keeps the book from filling up with
    near-coin-flip positions.
    """

    def __init__(self, mandate: Mandate, min_conviction: float = 0.08) -> None:
        self.m = mandate
        self.weights = mandate.normalized_weights()
        self.min_conviction = min_conviction

    def blend(self, signals: list[Signal]) -> tuple[float, dict[str, float]]:
        """Weighted-average signed score across models that actually spoke."""
        num = 0.0
        den = 0.0
        contributions: dict[str, float] = {}
        for s in signals:
            w = self.weights.get(s.model, 0.0)
            if w <= 0:
                continue
            # A zero-conviction signal is an abstention, not a neutral vote:
            # it shouldn't dilute the models that did form a view.
            if s.conviction <= 1e-9:
                continue
            num += w * s.score
            den += w
            contributions[s.model] = round(w * s.score, 4)
        return (num / den if den > 0 else 0.0), contributions

    def propose(
        self, signals_by_ticker: dict[str, list[Signal]], portfolio: Portfolio, prices: dict[str, float]
    ) -> tuple[dict[str, float], list[Decision]]:
        scores: dict[str, float] = {}
        contribs: dict[str, dict[str, float]] = {}
        for ticker, sigs in signals_by_ticker.items():
            score, contribution = self.blend(sigs)
            scores[ticker] = score
            contribs[ticker] = contribution

        budget = min(self.m.risk.max_gross_exposure, 1.0 - self.m.risk.cash_floor)
        eligible = {t: s for t, s in scores.items() if abs(s) >= self.min_conviction}
        if not self.m.risk.allow_shorts:
            eligible = {t: s for t, s in eligible.items() if s > 0}

        total = sum(abs(s) for s in eligible.values())
        targets = {t: budget * s / total for t, s in eligible.items()} if total > 0 else {}

        decisions: list[Decision] = []
        for ticker in sorted(signals_by_ticker):
            cur = portfolio.weight(ticker, prices)
            tgt = targets.get(ticker, 0.0)
            score = scores[ticker]
            decisions.append(
                Decision(
                    ticker=ticker,
                    action=_action(cur, tgt),
                    target_weight=round(tgt, 4),
                    current_weight=round(cur, 4),
                    conviction=round(abs(score), 4),
                    score=round(score, 4),
                    rationale=_rationale(score, contribs[ticker], self.min_conviction),
                    signals=signals_by_ticker[ticker],
                )
            )
        return targets, decisions


def _action(current: float, target: float) -> str:
    delta = target - current
    if abs(delta) < 0.005:
        return "hold"
    if target < 0 and current >= 0:
        return "short"
    if current < 0 and target >= 0:
        return "cover"
    return "buy" if delta > 0 else "sell"


def _rationale(score: float, contributions: dict[str, float], gate: float) -> str:
    if not contributions:
        return "no model formed a view"
    ranked = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top = ", ".join(f"{k} {v:+.2f}" for k, v in ranked[:4])
    verdict = "below conviction gate" if abs(score) < gate else "sized on blended score"
    return f"blended {score:+.2f} ({verdict}); drivers: {top}"


# --------------------------------------------------------------------------


@dataclass
class Fill:
    order: Order
    price: float
    commission: float
    slippage: float


class Executor:
    """Converts target weights into fills at a modelled transaction cost.

    Fractional shares are not assumed: orders round down to whole shares, which
    is the difference between a backtest that quietly compounds impossible
    precision and one you could actually run.
    """

    def __init__(self, costs: Costs, allow_fractional: bool = False) -> None:
        self.costs = costs
        self.allow_fractional = allow_fractional

    def rebalance(
        self, portfolio: Portfolio, targets: dict[str, float], prices: dict[str, float]
    ) -> tuple[list[Order], list[Fill]]:
        equity = portfolio.value(prices)
        if equity <= 0:
            return [], []

        universe = set(targets) | set(portfolio.positions)
        desired_shares: dict[str, float] = {}
        for t in universe:
            px = prices.get(t)
            if not px or px <= 0:
                continue
            want = equity * targets.get(t, 0.0) / px
            desired_shares[t] = want if self.allow_fractional else float(math.trunc(want))

        # Sells first so the cash they raise is available to the buys.
        deltas = {
            t: desired_shares[t] - portfolio.positions.get(t, Position(t)).shares for t in desired_shares
        }
        ordered = sorted(deltas.items(), key=lambda kv: kv[1])

        orders: list[Order] = []
        fills: list[Fill] = []
        for ticker, delta in ordered:
            if abs(delta) < (1e-6 if self.allow_fractional else 1.0):
                continue
            px = prices[ticker]
            side = "buy" if delta > 0 else "sell"

            if side == "buy":
                delta = self._affordable(portfolio, ticker, delta, px)
                if delta < (1e-6 if self.allow_fractional else 1.0):
                    continue

            fill = self._fill(portfolio, ticker, side, abs(delta), px)
            fills.append(fill)
            orders.append(fill.order)

        return orders, fills

    def _affordable(self, portfolio: Portfolio, ticker: str, shares: float, px: float) -> float:
        """Trim a buy to what cash actually supports, costs included."""
        unit = px * (1 + self.costs.slippage_bps / 1e4) * (1 + self.costs.commission_bps / 1e4)
        max_shares = portfolio.cash / unit if unit > 0 else 0.0
        shares = min(shares, max(max_shares, 0.0))
        return shares if self.allow_fractional else float(math.trunc(shares))

    def _fill(self, portfolio: Portfolio, ticker: str, side: str, shares: float, px: float) -> Fill:
        slip = px * self.costs.slippage_bps / 1e4
        fill_px = px + slip if side == "buy" else px - slip
        notional = fill_px * shares
        commission = notional * self.costs.commission_bps / 1e4

        pos = portfolio.positions.setdefault(ticker, Position(ticker))
        if side == "buy":
            portfolio.cash -= notional + commission
            new_shares = pos.shares + shares
            if new_shares > 0:
                # Only re-average when adding to a long; covering a short
                # realizes P&L instead.
                if pos.shares >= 0:
                    pos.cost_basis = (pos.cost_basis * pos.shares + fill_px * shares) / new_shares
                else:
                    portfolio.realized_pnl += (pos.cost_basis - fill_px) * min(shares, -pos.shares)
                    pos.cost_basis = fill_px
            pos.shares = new_shares
        else:
            portfolio.cash += notional - commission
            closing = min(shares, max(pos.shares, 0.0))
            portfolio.realized_pnl += (fill_px - pos.cost_basis) * closing
            new_shares = pos.shares - shares
            if pos.shares <= 0:
                pos.cost_basis = fill_px
            pos.shares = new_shares

        if abs(pos.shares) < 1e-9:
            portfolio.positions.pop(ticker, None)

        return Fill(
            order=Order(ticker=ticker, side=side, shares=round(shares, 6), reason=f"rebalance @ {fill_px:.2f}"),
            price=fill_px,
            commission=commission,
            slippage=slip * shares,
        )

    def accrue(self, portfolio: Portfolio, prices: dict[str, float], days: int) -> float:
        """Cash interest earned and borrow paid since the last cycle."""
        yrs = days / 365.0
        interest = max(portfolio.cash, 0.0) * self.costs.cash_yield_annual * yrs
        short_notional = sum(
            abs(p.market_value(prices.get(t, 0.0))) for t, p in portfolio.positions.items() if p.shares < 0
        )
        borrow = short_notional * self.costs.borrow_bps_annual / 1e4 * yrs
        portfolio.cash += interest - borrow
        return interest - borrow


def summarize_exposure(portfolio: Portfolio, prices: dict[str, float]) -> dict[str, float]:
    equity = portfolio.value(prices)
    return {
        "equity": round(equity, 2),
        "cash": round(portfolio.cash, 2),
        "cash_pct": round(portfolio.cash / equity, 4) if equity else 0.0,
        "gross": round(portfolio.gross_exposure(prices), 4),
        "net": round(portfolio.net_exposure(prices), 4),
        "names": len(portfolio.positions),
        "realized_pnl": round(portfolio.realized_pnl, 2),
    }


def concentration(portfolio: Portfolio, prices: dict[str, float]) -> float:
    """Herfindahl index of position weights: 1/N for an equal-weight book."""
    ws = [abs(portfolio.weight(t, prices)) for t in portfolio.positions]
    return float(np.sum(np.square(ws))) if ws else 0.0
