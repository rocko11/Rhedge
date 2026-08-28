"""LLM-powered analyst.

This model gets the same point-in-time facts as the quantitative models and is
asked for an independent judgement in strict JSON. It is deliberately optional:
if the SDK is missing, the key is unset, or the call fails, it returns a
zero-conviction neutral signal and the rest of the fund carries on. A trading
system should never be one API outage away from having no opinion.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from ..types import Signal
from .base import AlphaContext, AlphaModel, realized_vol, rsi, sma, total_return

SYSTEM_PROMPT = """You are a buy-side equity analyst on a systematic desk.

You will receive a point-in-time fact sheet for one security. Form an \
independent view on the next 1-3 months.

Rules:
- Reason only from the facts given. Do not assume knowledge of what happened \
after the as-of date.
- Be willing to say neutral. Most securities most of the time are not \
compelling, and a forced opinion is worse than none.
- Conviction must reflect evidence strength, not enthusiasm. Reserve >0.7 for \
cases where several independent facts point the same way.
- Name the single fact that would most change your mind.

Respond with ONLY a JSON object, no prose and no markdown fences:
{"direction": "bullish" | "bearish" | "neutral",
 "conviction": <float 0.0-1.0>,
 "rationale": "<two sentences max>",
 "key_risk": "<what would falsify this>"}"""


@dataclass
class LLMClient:
    """Thin Anthropic Messages wrapper. Returns None instead of raising."""

    model: str = "claude-sonnet-4-6"
    max_tokens: int = 1000
    temperature: float = 0.0
    api_key: str | None = None

    def __post_init__(self) -> None:
        self._client = None
        self.last_error: str | None = None
        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            self.last_error = "ANTHROPIC_API_KEY not set"
            return
        try:
            import anthropic
        except ImportError:
            self.last_error = "anthropic SDK not installed (pip install anthropic)"
            return
        self._client = anthropic.Anthropic(api_key=key)

    @property
    def available(self) -> bool:
        return self._client is not None

    def complete(self, system: str, user: str) -> str | None:
        if self._client is None:
            return None
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def json(self, system: str, user: str) -> dict | None:
        raw = self.complete(system, user)
        if not raw:
            return None
        return _extract_json(raw)


class LLMAnalystModel(AlphaModel):
    key = "llm_analyst"
    label = "LLM Analyst"
    description = "Language-model judgement over the same point-in-time fact sheet."
    min_history = 60

    def __init__(self, client: LLMClient | None = None) -> None:
        self.client = client or LLMClient()

    def evaluate(self, ctx: AlphaContext) -> Signal:
        if not self.client.available:
            return Signal(
                model=self.key,
                ticker=ctx.ticker,
                direction="neutral",
                conviction=0.0,
                rationale=f"LLM unavailable: {self.client.last_error}",
            )

        payload = self.client.json(SYSTEM_PROMPT, build_fact_sheet(ctx))
        if not payload:
            return Signal(
                model=self.key,
                ticker=ctx.ticker,
                direction="neutral",
                conviction=0.0,
                rationale=f"LLM call failed: {self.client.last_error or 'unparseable response'}",
            )

        direction = str(payload.get("direction", "neutral")).lower()
        if direction not in ("bullish", "bearish", "neutral"):
            direction = "neutral"
        try:
            conviction = min(max(float(payload.get("conviction", 0.0)), 0.0), 1.0)
        except (TypeError, ValueError):
            conviction = 0.0

        return Signal(
            model=self.key,
            ticker=ctx.ticker,
            direction=direction,  # type: ignore[arg-type]
            conviction=round(conviction, 4),
            rationale=str(payload.get("rationale", ""))[:400],
            metrics={"key_risk": str(payload.get("key_risk", ""))[:300]},
        )


def build_fact_sheet(ctx: AlphaContext) -> str:
    """Compact, numeric, point-in-time. Kept small on purpose: a tight fact
    sheet costs less and gives the model less room to free-associate."""
    c = ctx.closes
    f = ctx.fundamentals
    lines = [
        f"TICKER: {ctx.ticker}",
        f"AS OF: {ctx.as_of.isoformat()}",
        "",
        "PRICE",
        f"  last: {c[-1]:.2f}",
        f"  1m / 3m / 12m return: {_pct(total_return(c, 21))} / {_pct(total_return(c, 63))} / {_pct(total_return(c, 252))}",
        f"  vs 50d MA: {_rel(c[-1], sma(c, 50))}   vs 200d MA: {_rel(c[-1], sma(c, 200))}",
        f"  RSI(14): {_num(rsi(c, 14), 0)}   annualized vol(60d): {_pct(realized_vol(ctx.returns, 60))}",
    ]

    if f:
        lines += [
            "",
            "FUNDAMENTALS (trailing)",
            f"  market cap: {_big(f.market_cap)}   revenue: {_big(f.revenue)}   rev growth: {_pct(f.revenue_growth)}",
            f"  gross margin: {_pct(f.gross_margin)}   operating margin: {_pct(f.operating_margin)}",
            f"  net income: {_big(f.net_income)}   free cash flow: {_big(f.free_cash_flow)}",
            f"  ROE: {_pct(f.return_on_equity)}   ROIC: {_pct(f.return_on_invested_capital)}",
            f"  total debt: {_big(f.total_debt)}   cash: {_big(f.cash)}   book value: {_big(f.book_value)}",
            f"  current ratio: {_num(f.current_ratio)}   net debt/equity: {_num(f.net_debt_to_equity)}",
        ]
        if f.history:
            hist = ", ".join(
                f"-{int(r['years_ago'])}y rev {_big(r.get('revenue'))}" for r in sorted(f.history, key=lambda r: r["years_ago"])[:4]
            )
            lines.append(f"  history: {hist}")
    else:
        lines += ["", "FUNDAMENTALS: unavailable"]

    if ctx.news:
        lines += ["", "RECENT HEADLINES"] + [f"  [{n.day}] {n.headline}" for n in ctx.news[-6:]]
    if ctx.insiders:
        net = sum(t.shares for t in ctx.insiders)
        lines += ["", f"INSIDER ACTIVITY: net {net:+,.0f} shares across {len(ctx.insiders)} filings"]

    return "\n".join(lines)


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        out = json.loads(text)
        return out if isinstance(out, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        out = json.loads(match.group(0))
        return out if isinstance(out, dict) else None
    except json.JSONDecodeError:
        return None


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:+.1%}"


def _num(v: float | None, places: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{places}f}"


def _big(v: float | None) -> str:
    if v is None:
        return "n/a"
    for cut, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= cut:
            return f"{v/cut:.2f}{suffix}"
    return f"{v:.0f}"


def _rel(price: float, ma: float | None) -> str:
    return "n/a" if not ma else f"{price/ma - 1:+.1%}"
