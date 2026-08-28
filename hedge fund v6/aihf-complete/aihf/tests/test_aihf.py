from __future__ import annotations

from datetime import date, timedelta

import pytest

from aihf.alpha import AlphaContext, build_model, describe_models
from aihf.alpha.base import Scorecard
from aihf.backtest import run_backtest
from aihf.data import SyntheticProvider, get_provider
from aihf.engine import Fund
from aihf.mandate import DEFAULT_MANDATE, Mandate, MandateError
from aihf.portfolio import Executor, PortfolioManager
from aihf.risk import RiskManager
from aihf.types import Portfolio, Position, Signal

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
AS_OF = date(2024, 6, 28)


@pytest.fixture
def mandate() -> Mandate:
    return Mandate.from_dict(DEFAULT_MANDATE)


@pytest.fixture
def provider() -> SyntheticProvider:
    return SyntheticProvider(seed=7)


# ---- mandate --------------------------------------------------------------


def test_mandate_roundtrips_through_yaml(mandate, tmp_path):
    path = mandate.dump(tmp_path / "m.yaml")
    assert Mandate.load(path).to_dict() == mandate.to_dict()


def test_mandate_rejects_nonsense():
    with pytest.raises(MandateError):
        Mandate.from_dict({**DEFAULT_MANDATE, "alpha_models": {}})
    with pytest.raises(MandateError):
        Mandate.from_dict({**DEFAULT_MANDATE, "rebalance": "hourly"})
    with pytest.raises(MandateError):
        Mandate.from_dict({**DEFAULT_MANDATE, "starting_capital": -1})
    with pytest.raises(MandateError):
        Mandate.from_dict({**DEFAULT_MANDATE, "risk": {"nonexistent_limit": 1}})


def test_alpha_model_list_form_is_equal_weighted():
    m = Mandate.from_dict({**DEFAULT_MANDATE, "alpha_models": ["value", "momentum"]})
    assert m.normalized_weights() == {"value": 0.5, "momentum": 0.5}


# ---- data -----------------------------------------------------------------


def test_synthetic_provider_is_deterministic():
    a = SyntheticProvider(seed=42).prices("AAA", date(2023, 1, 1), AS_OF)
    b = SyntheticProvider(seed=42).prices("AAA", date(2023, 1, 1), AS_OF)
    assert [x.close for x in a] == [x.close for x in b]
    assert SyntheticProvider(seed=43).prices("AAA", date(2023, 1, 1), AS_OF)[-1].close != a[-1].close


def test_provider_never_returns_the_future(provider):
    bars = provider.prices("AAA", date(2023, 1, 1), AS_OF)
    assert bars and max(b.day for b in bars) <= AS_OF


def test_synthetic_names_share_a_market_factor(provider):
    """Without a common factor a synthetic universe has no beta to manage."""
    import numpy as np

    series = []
    for t in TICKERS:
        c = np.array([b.close for b in provider.prices(t, date(2021, 1, 1), AS_OF)])
        series.append(np.diff(c) / c[:-1])
    n = min(len(s) for s in series)
    corr = np.corrcoef(np.vstack([s[:n] for s in series]))
    off_diag = corr[~np.eye(len(TICKERS), dtype=bool)]
    assert off_diag.mean() > 0.15


def test_caching_provider_collapses_repeat_calls():
    cached = get_provider("synthetic", seed=7)
    for _ in range(5):
        cached.prices("AAA", date(2023, 1, 1), AS_OF)
    assert cached.calls <= 2


# ---- alpha ----------------------------------------------------------------


def _ctx(provider: SyntheticProvider, ticker: str = "AAA") -> AlphaContext:
    return AlphaContext(
        ticker=ticker,
        as_of=AS_OF,
        bars=provider.prices(ticker, AS_OF - timedelta(days=800), AS_OF),
        fundamentals=provider.fundamentals(ticker, AS_OF),
        news=provider.news(ticker, AS_OF - timedelta(days=60), AS_OF),
        insiders=provider.insider_trades(ticker, AS_OF - timedelta(days=180), AS_OF),
    )


@pytest.mark.parametrize("key", [k for k, _, _ in describe_models() if k != "llm_analyst"])
def test_every_model_returns_a_well_formed_signal(key, provider):
    sig = build_model(key)(_ctx(provider))
    assert sig.model == key
    assert sig.direction in ("bullish", "bearish", "neutral")
    assert 0.0 <= sig.conviction <= 1.0
    assert -1.0 <= sig.score <= 1.0
    assert sig.rationale


def test_models_abstain_without_history(provider):
    thin = AlphaContext(ticker="AAA", as_of=AS_OF, bars=provider.prices("AAA", AS_OF - timedelta(days=20), AS_OF))
    sig = build_model("momentum")(thin)
    assert sig.direction == "neutral" and sig.conviction == 0.0


def test_a_broken_model_does_not_take_down_the_fund(provider):
    model = build_model("value")
    model.evaluate = lambda ctx: 1 / 0  # type: ignore[assignment]
    sig = model(_ctx(provider))
    assert sig.direction == "neutral" and "model error" in sig.rationale


def test_llm_analyst_degrades_to_neutral_without_a_key(monkeypatch, provider):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sig = build_model("llm_analyst")(_ctx(provider))
    assert sig.direction == "neutral" and sig.conviction == 0.0


def test_missing_inputs_lower_coverage_rather_than_scoring_zero():
    card = Scorecard(model="t", ticker="AAA")
    card.check("known good", True, weight=1)
    card.check("unknown", None, weight=3)
    assert card.ratio == 1.0
    assert card.coverage == 0.25
    # Thin coverage caps conviction even on a perfect score.
    assert card.to_signal().conviction < 0.7


# ---- portfolio construction ----------------------------------------------


def test_blend_ignores_abstentions(mandate):
    pm = PortfolioManager(mandate)
    strong = Signal(model="quality", ticker="AAA", direction="bullish", conviction=0.8)
    abstain = Signal(model="value", ticker="AAA", direction="neutral", conviction=0.0)
    score, _ = pm.blend([strong, abstain])
    assert score == pytest.approx(0.8)


def test_long_only_mandate_never_proposes_a_short(mandate):
    pm = PortfolioManager(mandate)
    sigs = {t: [Signal(model="quality", ticker=t, direction="bearish", conviction=0.9)] for t in TICKERS}
    targets, _ = pm.propose(sigs, Portfolio(cash=1e6), {t: 100.0 for t in TICKERS})
    assert targets == {}


# ---- risk -----------------------------------------------------------------


def test_position_cap_binds_and_budget_is_redistributed(mandate):
    rm = RiskManager(mandate)
    proposed = {"AAA": 0.40, "BBB": 0.15, "CCC": 0.12, "DDD": 0.10,
                "EEE": 0.08, "FFF": 0.06, "GGG": 0.05, "HHH": 0.04}
    out = rm.apply(proposed, Portfolio(cash=1e6), {t: 100.0 for t in proposed}).targets
    cap = mandate.risk.max_position_weight
    assert max(out.values()) <= cap + 1e-9
    # The cap must not quietly move the excess into cash.
    budget = min(mandate.risk.max_gross_exposure, 1 - mandate.risk.cash_floor, len(proposed) * cap)
    assert sum(out.values()) == pytest.approx(min(sum(proposed.values()), budget), rel=1e-6)
    # Ranking survives the cap.
    assert out["CCC"] >= out["DDD"] >= out["EEE"] >= out["FFF"] >= out["HHH"]


def test_gross_exposure_respects_the_cash_floor(mandate):
    rm = RiskManager(mandate)
    out = rm.apply({t: 0.5 for t in TICKERS}, Portfolio(cash=1e6), {t: 100.0 for t in TICKERS})
    assert sum(abs(w) for w in out.targets.values()) <= 1 - mandate.risk.cash_floor + 1e-9


def test_name_count_cap_keeps_the_largest(mandate):
    mandate.risk.max_names = 2
    rm = RiskManager(mandate)
    proposed = {"AAA": 0.30, "BBB": 0.20, "CCC": 0.05, "DDD": 0.01}
    out = rm.apply(proposed, Portfolio(cash=1e6), {t: 100.0 for t in proposed}).targets
    assert set(out) == {"AAA", "BBB"}


def test_drawdown_stop_halves_gross(mandate):
    mandate.risk.max_drawdown_stop = 0.20
    rm = RiskManager(mandate)
    curve = [1_000_000, 900_000, 700_000]  # -30% from peak
    report = rm.apply({"AAA": 0.10, "BBB": 0.10}, Portfolio(cash=1e6), {"AAA": 100.0, "BBB": 100.0}, equity_curve=curve)
    assert "max_drawdown_stop" in report.breached
    assert sum(report.targets.values()) == pytest.approx(0.10)


def test_shorts_are_zeroed_when_disallowed(mandate):
    mandate.risk.allow_shorts = False
    report = RiskManager(mandate).apply({"AAA": -0.2, "BBB": 0.1}, Portfolio(cash=1e6), {"AAA": 100.0, "BBB": 100.0})
    assert "AAA" not in report.targets


# ---- execution ------------------------------------------------------------


def test_execution_conserves_value_net_of_costs(mandate):
    prices = {t: 100.0 for t in TICKERS}
    pf = Portfolio(cash=1_000_000.0)
    ex = Executor(mandate.costs)
    before = pf.value(prices)
    _orders, fills = ex.rebalance(pf, {t: 0.15 for t in TICKERS}, prices)
    after = pf.value(prices)
    drag = sum(f.commission + f.slippage for f in fills)
    assert after == pytest.approx(before - drag, rel=1e-6)


def test_executor_never_overdraws_cash(mandate):
    prices = {t: 100.0 for t in TICKERS}
    pf = Portfolio(cash=10_000.0)
    Executor(mandate.costs).rebalance(pf, {t: 0.90 for t in TICKERS}, prices)
    assert pf.cash >= -1e-6


def test_orders_are_whole_shares_by_default(mandate):
    pf = Portfolio(cash=100_000.0)
    orders, _ = Executor(mandate.costs).rebalance(pf, {"AAA": 0.5}, {"AAA": 33.33})
    assert orders and orders[0].shares == int(orders[0].shares)


def test_selling_realizes_pnl(mandate):
    pf = Portfolio(cash=0.0, positions={"AAA": Position("AAA", shares=100, cost_basis=50.0)})
    Executor(mandate.costs).rebalance(pf, {"AAA": 0.0}, {"AAA": 75.0})
    assert pf.realized_pnl > 2000
    assert "AAA" not in pf.positions


# ---- engine and backtest --------------------------------------------------


def test_cycle_produces_a_complete_audit_trail(mandate):
    fund = Fund(mandate)
    rec = fund.run_cycle(TICKERS, AS_OF)
    assert {d.ticker for d in rec.decisions} == set(TICKERS)
    assert rec.signals and rec.risk_notes
    for d in rec.decisions:
        assert d.rationale
        assert len(d.signals) == len(mandate.alpha_models)


def test_backtest_metrics_are_internally_consistent(mandate):
    mandate.rebalance = "monthly"
    res = run_backtest(mandate, TICKERS, date(2021, 1, 1), date(2024, 1, 1))
    m = res.metrics
    assert len(res.equity) == len(res.dates) > 200
    assert m["end_equity"] == pytest.approx(res.equity[-1], abs=0.01)
    assert m["total_return"] == pytest.approx(res.equity[-1] / res.equity[0] - 1, rel=1e-6)
    assert -1.0 <= m["max_drawdown"] <= 0.0
    assert m["volatility"] >= 0
    assert m["cycles"] > 20


def test_backtest_is_reproducible(mandate):
    a = run_backtest(mandate, TICKERS, date(2022, 1, 1), date(2023, 6, 1)).equity
    b = run_backtest(mandate, TICKERS, date(2022, 1, 1), date(2023, 6, 1)).equity
    assert a == b


def test_costs_reduce_returns(mandate):
    cheap = Mandate.from_dict({**DEFAULT_MANDATE, "costs": {"commission_bps": 0.0, "slippage_bps": 0.0}})
    dear = Mandate.from_dict({**DEFAULT_MANDATE, "costs": {"commission_bps": 20.0, "slippage_bps": 60.0}})
    window = (date(2021, 1, 1), date(2024, 1, 1))
    lo = run_backtest(cheap, TICKERS, *window).metrics["total_return"]
    hi = run_backtest(dear, TICKERS, *window).metrics["total_return"]
    assert lo > hi


def test_backtest_refuses_a_window_too_short_to_mean_anything(mandate):
    with pytest.raises(ValueError, match="trading days"):
        run_backtest(mandate, TICKERS, date(2023, 1, 1), date(2023, 1, 20))


def test_tearsheet_renders(mandate, tmp_path):
    from aihf.report import render_html

    res = run_backtest(mandate, TICKERS, date(2022, 1, 1), date(2023, 6, 1))
    out = render_html(res, tmp_path / "t.html")
    body = out.read_text()
    assert "<svg" in body and mandate.name in body
    assert "no investment advice" in body.lower() or "investment advice" in body.lower()


def test_vol_targeting_cannot_scale_a_name_back_over_the_cap(mandate):
    mandate.risk.vol_target = 0.60  # far above realized vol -> scale up
    mandate.risk.max_position_weight = 0.10
    rm = RiskManager(mandate)
    proposed = {t: 0.09 for t in TICKERS}
    vols = {t: 0.10 for t in TICKERS}
    out = rm.apply(proposed, Portfolio(cash=1e6), {t: 100.0 for t in TICKERS}, vol_estimates=vols).targets
    assert max(out.values()) <= 0.10 + 1e-9
