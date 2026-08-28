"""Provider registry."""

from __future__ import annotations

from .base import CachingProvider, DataProvider
from .browser import DEFAULT_PROXY, ProxiedFinancialDatasets, in_browser
from .remote import FinancialDatasetsProvider, ProviderUnavailable, YFinanceProvider
from .synthetic import SyntheticProvider

__all__ = [
    "CachingProvider",
    "DataProvider",
    "FinancialDatasetsProvider",
    "ProviderUnavailable",
    "DEFAULT_PROXY",
    "ProxiedFinancialDatasets",
    "SyntheticProvider",
    "in_browser",
    "YFinanceProvider",
    "get_provider",
    "PROVIDERS",
]

PROVIDERS = ("synthetic", "financialdatasets", "yfinance")


def get_provider(name: str, *, seed: int = 7, cache: bool = True) -> DataProvider:
    """Build a provider by name.

    Raises ProviderUnavailable with an actionable message rather than falling
    back silently — a backtest that quietly ran on fake data would be worse
    than one that refused to start.
    """
    name = (name or "synthetic").lower()
    if name == "synthetic":
        provider: DataProvider = SyntheticProvider(seed=seed)
    elif name in ("financialdatasets", "fd", "financial_datasets"):
        # In the browser there is no key and no sockets; go through the
        # same-origin proxy instead. Same parsing, different transport.
        provider = ProxiedFinancialDatasets() if in_browser() else FinancialDatasetsProvider()
    elif name in ("yfinance", "yahoo", "yf"):
        provider = YFinanceProvider()
    else:
        raise ValueError(f"unknown data provider {name!r}; choose from {PROVIDERS}")
    return CachingProvider(provider) if cache else provider
