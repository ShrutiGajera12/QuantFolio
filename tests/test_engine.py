import numpy as np
import pandas as pd
import pytest

import app.main as main_module
from app.engine.backtest import run_backtest
from app.engine.scorer import score_and_allocate


def _sample_prices(days: int = 80) -> pd.DataFrame:
    """Generates deterministic synthetic prices for offline unit testing."""
    dates = pd.bdate_range(end="2026-11-30", periods=days)
    t = np.arange(days)
    data = {
        # Low-volatility steady compounder
        "STEADY": 1000.0 * np.cumprod(1 + np.where(t % 2 == 0, 0.0020, -0.0008)),
        # High-return, higher-volatility momentum stock
        "ROCKET": 500.0 * np.cumprod(1 + np.where(t % 2 == 0, 0.0140, -0.0090)),
        # Moderate balanced stock
        "BALANCED": 1500.0 * np.cumprod(1 + np.where(t % 2 == 0, 0.0050, -0.0025)),
        # Declining stock
        "LAGGARD": 800.0 * np.cumprod(1 + np.where(t % 2 == 0, 0.0010, -0.0030)),
    }
    return pd.DataFrame(data, index=dates)


def test_scorer_weights_and_budget_allocation():
    prices = _sample_prices()
    budget = 100000.0
    alloc = score_and_allocate(prices, budget=budget, risk_profile="moderate", top_n=3)

    assert len(alloc) == 3
    assert np.isclose(alloc["weight"].sum(), 1.0, atol=1e-3)
    assert np.isclose(alloc["allocated_inr"].sum(), budget, atol=10.0)
    assert (alloc["virtual_shares"] * alloc["last_price"] <= alloc["allocated_inr"] + 1e-6).all()


def test_scorer_risk_profiles_differentiate():
    prices = _sample_prices(days=120)
    cons_top2 = score_and_allocate(prices, budget=100000, risk_profile="conservative", top_n=2).set_index("symbol")
    aggr_top2 = score_and_allocate(prices, budget=100000, risk_profile="aggressive", top_n=2).set_index("symbol")

    # Conservative top-2 favors low-volatility STEADY and excludes volatile ROCKET
    assert cons_top2.index[0] == "STEADY"
    assert "ROCKET" not in cons_top2.index

    # Aggressive top-2 ranks high-momentum ROCKET at #1
    assert aggr_top2.index[0] == "ROCKET"

    # Across all 4 stocks, capital weights flip between conservative and aggressive profiles
    cons_all = score_and_allocate(prices, budget=100000, risk_profile="conservative", top_n=4).set_index("symbol")
    aggr_all = score_and_allocate(prices, budget=100000, risk_profile="aggressive", top_n=4).set_index("symbol")
    assert cons_all.loc["STEADY", "weight"] > cons_all.loc["ROCKET", "weight"]
    assert aggr_all.loc["ROCKET", "weight"] > aggr_all.loc["STEADY", "weight"]


def test_scorer_empty_dataframe_raises():
    with pytest.raises(ValueError, match="Price table is empty"):
        score_and_allocate(pd.DataFrame(), budget=100000)


def test_backtest_max_drawdown_calculation():
    dates = pd.bdate_range(end="2026-11-30", periods=4)
    # Rises from 100 -> 120, drops to 90 (-25% peak-to-trough), recovers to 110
    prices = pd.DataFrame(
        {"TCS": [100.0, 120.0, 90.0, 110.0], "INFY": [100.0, 100.0, 100.0, 100.0]},
        index=dates,
    )
    allocation = pd.DataFrame({"symbol": ["TCS"], "weight": [1.0]})

    result = run_backtest(prices, allocation, budget=100000.0, years=1)
    metrics = result["portfolio_metrics"]

    assert metrics["final_value_inr"] == 110000.0
    assert metrics["max_drawdown_pct"] == -25.0


def test_recommend_endpoint_offline(monkeypatch):
    monkeypatch.setattr(main_module, "get_price_dataframe", lambda: _sample_prices())
    monkeypatch.setattr(main_module, "get_api_calls_used", lambda: 8)

    req = main_module.RecommendRequest(budget=50000, risk_profile="moderate", years=1, top_n=3)
    payload = main_module.recommend_portfolio(req)

    assert len(payload["allocations"]) == 3
    assert "rationale" in payload["allocations"][0]
    assert "Not SEBI-registered" in payload["disclaimer"]
    assert payload["api_calls_used"] == 8