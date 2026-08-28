"""Live-provider adapter tests.

These exercise the response *mapping* against recorded-shape payloads with the
HTTP layer stubbed. That is the part most likely to be silently wrong — a
mis-keyed field yields None, which the scorecards treat as "no data" and
quietly downgrade to low conviction rather than erroring. A test that only
checked "it didn't crash" would pass on a completely broken adapter.
"""

from __future__ import annotations

import json as json_mod
from datetime import date

import pytest

from aihf.data.remote import FinancialDatasetsProvider, ProviderUnavailable

# The adapter needs `requests`, which ships in the [live] extra. Skip cleanly
# rather than erroring out a bare install.
requests = pytest.importorskip("requests", reason="install .[live] or .[dev] to test live adapters")

AS_OF = date(2024, 6, 28)

PRICES = {
    "prices": [
        {"time": "2024-06-26T00:00:00Z", "open": 100.5, "high": 102.0, "low": 99.5, "close": 101.25, "volume": 1_200_000},
        {"time": "2024-06-27T00:00:00Z", "open": 101.3, "high": 103.4, "low": 101.0, "close": 103.10, "volume": 980_000},
        {"date": "2024-06-28", "open": 103.0, "high": 104.1, "low": 102.2, "close": 102.80, "volume": 1_050_000},
    ]
}

METRICS = {
    "financial_metrics": [
        {
            "market_cap": 2.4e12,
            "revenue": 3.85e11,
            "revenue_growth": 0.082,
            "gross_margin": 0.451,
            "operating_margin": 0.302,
            "net_income": 1.01e11,
            "free_cash_flow": 1.09e11,
            "total_debt": 1.05e11,
            "cash_and_equivalents": 6.15e10,
            "shareholders_equity": 7.4e10,
            "return_on_equity": 1.47,
            "return_on_invested_capital": 0.56,
            "earnings_per_share": 6.42,
            "current_assets": 1.25e11,
            "current_liabilities": 1.33e11,
        }
    ]
}

NEWS = {"news": [{"date": "2024-06-20", "title": "Quarterly results", "source": "wire", "sentiment": "positive"}]}
INSIDERS = {"insider_trades": [{"filing_date": "2024-06-10", "transaction_shares": -5000, "transaction_value": -515000}]}


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("FINANCIAL_DATASETS_API_KEY", "test-key")
    p = FinancialDatasetsProvider()
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append((url, params or {}, headers or {}))
        if "/prices/" in url:
            return FakeResponse(PRICES)
        if "/financial-metrics/" in url:
            return FakeResponse(METRICS)
        if "/news/" in url:
            return FakeResponse(NEWS)
        if "/insider-trades/" in url:
            return FakeResponse(INSIDERS)
        return FakeResponse({}, 404)

    monkeypatch.setattr(requests, "get", fake_get)
    p.calls = calls
    return p


def test_missing_key_is_a_readable_error(monkeypatch):
    monkeypatch.delenv("FINANCIAL_DATASETS_API_KEY", raising=False)
    with pytest.raises(ProviderUnavailable, match="FINANCIAL_DATASETS_API_KEY"):
        FinancialDatasetsProvider()


def test_key_travels_in_the_header_never_the_query(provider):
    provider.prices("AAPL", date(2024, 1, 1), AS_OF)
    _url, params, headers = provider.calls[0]
    assert headers["X-API-KEY"] == "test-key"
    assert "test-key" not in str(params), "an API key in a query string ends up in server logs"


def test_prices_parse_both_timestamp_shapes(provider):
    bars = provider.prices("AAPL", date(2024, 1, 1), AS_OF)
    assert [b.day for b in bars] == [date(2024, 6, 26), date(2024, 6, 27), date(2024, 6, 28)]
    assert bars[0].close == 101.25 and bars[-1].volume == 1_050_000
    assert bars == sorted(bars, key=lambda b: b.day)


def test_price_window_is_passed_to_the_vendor(provider):
    provider.prices("AAPL", date(2024, 1, 1), AS_OF)
    _url, params, _headers = provider.calls[0]
    assert params["ticker"] == "AAPL"
    assert params["start_date"] == "2024-01-01" and params["end_date"] == "2024-06-28"


def test_fundamentals_map_onto_every_field_the_models_read(provider):
    f = provider.fundamentals("AAPL", AS_OF)
    assert f is not None
    # Each of these drives at least one scorecard check; a None here would
    # silently drop that check rather than fail.
    assert f.market_cap == 2.4e12
    assert f.revenue_growth == pytest.approx(0.082)
    assert f.gross_margin == pytest.approx(0.451)
    assert f.free_cash_flow == 1.09e11
    assert f.cash == 6.15e10, "cash_and_equivalents must map to .cash"
    assert f.book_value == 7.4e10, "shareholders_equity must map to .book_value"
    assert f.return_on_invested_capital == pytest.approx(0.56)
    assert f.current_ratio == pytest.approx(1.25e11 / 1.33e11)


def test_fundamentals_are_requested_as_of_the_backtest_date(provider):
    """Point-in-time discipline: asking for the latest report without an
    upper bound would leak the future into every historical cycle."""
    provider.fundamentals("AAPL", AS_OF)
    _url, params, _headers = provider.calls[0]
    assert params["report_period_lte"] == "2024-06-28"


def test_derived_metrics_compute_from_mapped_fields(provider):
    f = provider.fundamentals("AAPL", AS_OF)
    assert f.enterprise_value == pytest.approx(2.4e12 + 1.05e11 - 6.15e10)
    assert f.net_debt_to_equity == pytest.approx((1.05e11 - 6.15e10) / 7.4e10)


def test_empty_metrics_response_yields_none_not_an_exception(provider, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse({"financial_metrics": []}))
    assert provider.fundamentals("AAPL", AS_OF) is None


def test_news_sentiment_labels_become_numbers(provider):
    items = provider.news("AAPL", date(2024, 6, 1), AS_OF)
    assert len(items) == 1 and items[0].sentiment == pytest.approx(0.6)


def test_insider_sells_stay_negative(provider):
    trades = provider.insider_trades("AAPL", date(2024, 6, 1), AS_OF)
    assert trades[0].shares == -5000, "a sale must not be recorded as a purchase"


def test_auth_and_rate_limit_get_actionable_messages(provider, monkeypatch):
    for code, fragment in ((401, "API key"), (429, "rate limit")):
        monkeypatch.setattr(requests, "get", lambda *a, _c=code, **k: FakeResponse({}, _c))
        with pytest.raises(ProviderUnavailable, match=fragment):
            provider.prices("AAPL", date(2024, 1, 1), AS_OF)


def test_optional_endpoints_degrade_instead_of_failing_the_cycle(provider, monkeypatch):
    """News and insider data are nice-to-have; losing them must not take down
    a rebalance that the price and fundamental models could still run."""
    def boom(*a, **k):
        raise RuntimeError("vendor down")

    monkeypatch.setattr(requests, "get", boom)
    assert provider.news("AAPL", date(2024, 6, 1), AS_OF) == []
    assert provider.insider_trades("AAPL", date(2024, 6, 1), AS_OF) == []


def test_a_full_cycle_runs_on_vendor_shaped_data(provider, monkeypatch):
    """End to end: real adapter, stubbed transport, real models and risk."""
    # 3 bars is below every model's min_history, so extend the price series.
    import aihf.data.synthetic as syn
    from aihf.data.base import CachingProvider
    from aihf.engine import Fund
    from aihf.mandate import DEFAULT_MANDATE, Mandate

    synth = syn.SyntheticProvider(seed=3)
    monkeypatch.setattr(provider, "prices", lambda t, s, e: synth.prices(t, s, e))

    mandate = Mandate.from_dict({**DEFAULT_MANDATE, "data_provider": "financialdatasets"})
    fund = Fund(mandate, provider=CachingProvider(provider))
    record = fund.run_cycle(["AAPL", "MSFT"], AS_OF)

    assert {d.ticker for d in record.decisions} == {"AAPL", "MSFT"}
    # The vendor fundamentals must actually reach the scorecards.
    quality = next(s for s in record.signals if s.model == "quality" and s.ticker == "AAPL")
    assert quality.metrics["coverage"] > 0.5, "vendor fundamentals did not reach the models"


# ---- browser proxy --------------------------------------------------------


def test_proxied_provider_refuses_to_run_outside_the_browser():
    from aihf.data.browser import ProxiedFinancialDatasets

    with pytest.raises(ProviderUnavailable, match="only runs inside the browser"):
        ProxiedFinancialDatasets()


def test_proxied_provider_reuses_the_real_parsing(monkeypatch):
    """The transport differs; the field mapping must not fork, or the browser
    would silently parse vendor data differently from the server."""
    import sys
    import types

    from aihf.data.browser import ProxiedFinancialDatasets

    sent = {}

    class FakeXHR:
        status = 200
        responseText = json_mod.dumps(METRICS)

        @classmethod
        def new(cls):
            return cls()

        def open(self, method, url, is_async):
            sent["url"] = url
            sent["async"] = is_async

        def send(self):
            pass

    monkeypatch.setitem(sys.modules, "js", types.SimpleNamespace(XMLHttpRequest=FakeXHR))
    p = ProxiedFinancialDatasets()
    f = p.fundamentals("AAPL", AS_OF)

    assert f is not None and f.market_cap == 2.4e12 and f.cash == 6.15e10
    assert "/.netlify/functions/vendor?" in sent["url"]
    assert "__path=%2Ffinancial-metrics%2F" in sent["url"]
    assert "report_period_lte=2024-06-28" in sent["url"], "point-in-time bound must survive the proxy"
    assert sent["async"] is False, "the engine is synchronous; an async XHR would return nothing"


@pytest.mark.parametrize(
    "status,fragment",
    [(503, "no API key configured"), (404, "no data proxy"), (401, "rejected"), (429, "rate limit")],
)
def test_proxy_failures_are_actionable(monkeypatch, status, fragment):
    import sys
    import types

    from aihf.data.browser import ProxiedFinancialDatasets

    class FakeXHR:
        responseText = "{}"

        @classmethod
        def new(cls):
            return cls()

        def open(self, *a):
            pass

        def send(self):
            pass

    FakeXHR.status = status
    monkeypatch.setitem(sys.modules, "js", types.SimpleNamespace(XMLHttpRequest=FakeXHR))
    with pytest.raises(ProviderUnavailable, match=fragment):
        ProxiedFinancialDatasets().prices("AAPL", date(2024, 1, 1), AS_OF)


def test_vendor_function_never_becomes_an_open_forwarder():
    """An unrestricted proxy lets anyone route arbitrary requests through the
    site owner's API key."""
    from aihf.static_build import WEB_ROOT

    js = (WEB_ROOT / "functions" / "vendor.js").read_text()
    assert "ALLOWED" in js and "unsupported vendor path" in js
    assert "X-API-KEY" in js
    assert "FINANCIAL_DATASETS_API_KEY" in js
    # The key must never be echoed back to the caller.
    assert "key)" not in js.split("return new Response(text")[1]


def test_build_ships_the_proxy_function(tmp_path):
    from aihf.static_build import build

    out = build(tmp_path / "d")
    assert (out / "netlify" / "functions" / "vendor.js").is_file()
    assert 'functions = "netlify/functions"' in (out / "netlify.toml").read_text()
    bridge = (out / "aihf-bridge.js").read_text()
    assert "'synthetic', 'financialdatasets'" in bridge


def test_remote_build_omits_the_proxy(tmp_path):
    """With a real backend the key lives there; a second key path would be a
    second thing to leak."""
    from aihf.static_build import build

    out = build(tmp_path / "r", api_base="https://desk.example")
    assert not (out / "netlify").exists()
