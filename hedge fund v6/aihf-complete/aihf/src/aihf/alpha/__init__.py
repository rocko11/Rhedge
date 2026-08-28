"""Pluggable alpha models.

Register a new one with @register and it becomes usable from any mandate by
name — no changes anywhere else in the codebase.
"""

from __future__ import annotations

from .base import AlphaContext, AlphaModel, Scorecard
from .llm import LLMAnalystModel, LLMClient, build_fact_sheet
from .models import (
    DeepValueModel,
    GrowthModel,
    MomentumModel,
    QualityModel,
    SentimentModel,
    ValuationModel,
)

REGISTRY: dict[str, type[AlphaModel]] = {}


def register(cls: type[AlphaModel]) -> type[AlphaModel]:
    REGISTRY[cls.key] = cls
    return cls


for _cls in (
    DeepValueModel,
    QualityModel,
    GrowthModel,
    MomentumModel,
    ValuationModel,
    SentimentModel,
    LLMAnalystModel,
):
    register(_cls)


def build_model(key: str, llm_client: LLMClient | None = None) -> AlphaModel:
    if key not in REGISTRY:
        raise KeyError(f"unknown alpha model {key!r}; available: {sorted(REGISTRY)}")
    cls = REGISTRY[key]
    if cls is LLMAnalystModel:
        return LLMAnalystModel(client=llm_client)
    return cls()


def describe_models() -> list[tuple[str, str, str]]:
    return sorted((k, c.label, c.description) for k, c in REGISTRY.items())


__all__ = [
    "AlphaContext",
    "AlphaModel",
    "LLMAnalystModel",
    "LLMClient",
    "REGISTRY",
    "Scorecard",
    "build_fact_sheet",
    "build_model",
    "describe_models",
    "register",
]
