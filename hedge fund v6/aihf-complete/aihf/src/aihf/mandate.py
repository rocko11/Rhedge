"""The Mandate: a declarative description of a desk.

A mandate says *how* the fund invests — which alpha models run, how they are
weighted, what risk limits bind, how much capital, how often it rebalances.
It never names tickers; the universe is supplied per run. That separation is
what lets the same desk be pointed at different universes and backtested
honestly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class MandateError(ValueError):
    """Raised when a mandate file is malformed or internally inconsistent."""


@dataclass
class RiskLimits:
    max_position_weight: float = 0.20  # per-name cap, fraction of equity
    max_gross_exposure: float = 1.00  # sum of |weights|
    max_net_exposure: float = 1.00  # sum of weights
    min_net_exposure: float = -0.50
    max_names: int = 20
    allow_shorts: bool = False
    cash_floor: float = 0.02  # never deploy the last N% of equity
    max_drawdown_stop: float | None = 0.25  # de-risk if breached; None disables
    vol_target: float | None = None  # annualized; scales gross exposure
    max_turnover_per_cycle: float = 1.00  # fraction of equity traded per cycle

    def validate(self) -> None:
        if not 0 < self.max_position_weight <= 1:
            raise MandateError("max_position_weight must be in (0, 1]")
        if self.max_gross_exposure <= 0:
            raise MandateError("max_gross_exposure must be positive")
        if self.max_net_exposure > self.max_gross_exposure:
            raise MandateError("max_net_exposure cannot exceed max_gross_exposure")
        if self.max_names < 1:
            raise MandateError("max_names must be at least 1")
        if not 0 <= self.cash_floor < 1:
            raise MandateError("cash_floor must be in [0, 1)")
        if not self.allow_shorts and self.min_net_exposure < 0:
            self.min_net_exposure = 0.0


@dataclass
class Costs:
    commission_bps: float = 1.0  # per side, basis points of notional
    slippage_bps: float = 5.0  # per side
    borrow_bps_annual: float = 50.0  # on short notional
    cash_yield_annual: float = 0.04


@dataclass
class LLMConfig:
    enabled: bool = False
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 1000
    temperature: float = 0.0
    # Weight of the LLM analyst relative to quantitative models, 0..1.
    weight: float = 0.20


@dataclass
class Mandate:
    name: str = "Unnamed Desk"
    description: str = ""
    starting_capital: float = 1_000_000.0
    benchmark: str = "SPY"
    rebalance: str = "monthly"  # daily | weekly | monthly | quarterly
    lookback_days: int = 400  # price history each cycle sees
    alpha_models: dict[str, float] = field(default_factory=dict)  # name -> weight
    risk: RiskLimits = field(default_factory=RiskLimits)
    costs: Costs = field(default_factory=Costs)
    llm: LLMConfig = field(default_factory=LLMConfig)
    data_provider: str = "synthetic"
    seed: int = 7

    # ---- construction -----------------------------------------------------

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Mandate:
        raw = dict(raw or {})
        m = cls()
        for key in (
            "name",
            "description",
            "starting_capital",
            "benchmark",
            "rebalance",
            "lookback_days",
            "data_provider",
            "seed",
        ):
            if key in raw:
                setattr(m, key, raw[key])

        models = raw.get("alpha_models") or {}
        if isinstance(models, list):  # allow a bare list of names -> equal weight
            models = {name: 1.0 for name in models}
        if not isinstance(models, dict):
            raise MandateError("alpha_models must be a mapping of name -> weight, or a list of names")
        m.alpha_models = {str(k): float(v) for k, v in models.items()}

        m.risk = _fill(RiskLimits(), raw.get("risk"))
        m.costs = _fill(Costs(), raw.get("costs"))
        m.llm = _fill(LLMConfig(), raw.get("llm"))
        m.validate()
        return m

    @classmethod
    def load(cls, path: str | Path) -> Mandate:
        p = Path(path).expanduser()
        if not p.exists():
            raise MandateError(f"mandate file not found: {p}")
        with p.open() as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "starting_capital": self.starting_capital,
            "benchmark": self.benchmark,
            "rebalance": self.rebalance,
            "lookback_days": self.lookback_days,
            "data_provider": self.data_provider,
            "seed": self.seed,
            "alpha_models": self.alpha_models,
            "risk": vars(self.risk),
            "costs": vars(self.costs),
            "llm": vars(self.llm),
        }

    def dump(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)
        return p

    # ---- validation -------------------------------------------------------

    def validate(self) -> None:
        if self.starting_capital <= 0:
            raise MandateError("starting_capital must be positive")
        if self.rebalance not in REBALANCE_CADENCES:
            raise MandateError(f"rebalance must be one of {sorted(REBALANCE_CADENCES)}")
        if not self.alpha_models:
            raise MandateError("a mandate needs at least one alpha model")
        if any(w < 0 for w in self.alpha_models.values()):
            raise MandateError("alpha model weights must be non-negative")
        if sum(self.alpha_models.values()) <= 0:
            raise MandateError("alpha model weights must sum to something positive")
        if self.lookback_days < 60:
            raise MandateError("lookback_days must be at least 60 for the models to have signal")
        self.risk.validate()

    def normalized_weights(self) -> dict[str, float]:
        total = sum(self.alpha_models.values())
        return {k: v / total for k, v in self.alpha_models.items()}

    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-") or "desk"


REBALANCE_CADENCES = {"daily", "weekly", "monthly", "quarterly"}
CADENCE_DAYS = {"daily": 1, "weekly": 5, "monthly": 21, "quarterly": 63}


def _fill(obj: Any, raw: Any) -> Any:
    """Overlay a dict onto a dataclass instance, rejecting unknown keys."""
    if not raw:
        return obj
    if not isinstance(raw, dict):
        raise MandateError(f"expected a mapping for {type(obj).__name__.lower()}, got {type(raw).__name__}")
    known = set(vars(obj))
    unknown = set(raw) - known
    if unknown:
        raise MandateError(f"unknown {type(obj).__name__} keys: {sorted(unknown)}")
    for k, v in raw.items():
        setattr(obj, k, v)
    return obj


DEFAULT_MANDATE = {
    "name": "Balanced Multi-Strategy",
    "description": "Quality + value core, momentum overlay, valuation gate.",
    "starting_capital": 1_000_000,
    "benchmark": "SPY",
    "rebalance": "monthly",
    "lookback_days": 400,
    "data_provider": "synthetic",
    "alpha_models": {
        "quality": 1.5,
        "value": 1.2,
        "valuation": 1.0,
        "momentum": 1.0,
        "growth": 0.8,
        "sentiment": 0.5,
    },
    "risk": {
        "max_position_weight": 0.15,
        "max_gross_exposure": 1.0,
        "max_net_exposure": 1.0,
        "max_names": 12,
        "allow_shorts": False,
        "cash_floor": 0.03,
        "max_drawdown_stop": 0.25,
    },
    "costs": {"commission_bps": 1.0, "slippage_bps": 5.0},
    "llm": {"enabled": False, "model": "claude-sonnet-4-6", "weight": 0.2},
}
