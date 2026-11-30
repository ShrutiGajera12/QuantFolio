import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.0725  # ~7.25% India 10-year G-Sec yield proxy
TRADING_DAYS = 252


def _compute_metrics(daily_ret: pd.Series, curve: pd.Series, initial_budget: float) -> dict:
    """Calculates Final Value, CAGR, Max Drawdown, and Sharpe Ratio."""
    n_years = max(len(daily_ret) / TRADING_DAYS, 1 / TRADING_DAYS)
    final_value = float(curve.iloc[-1])
    cagr = (final_value / initial_budget) ** (1 / n_years) - 1

    rolling_peak = curve.cummax()
    drawdown = (curve - rolling_peak) / rolling_peak
    max_drawdown = float(drawdown.min())

    ann_vol = float(daily_ret.std() * np.sqrt(TRADING_DAYS))
    sharpe = (cagr - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0.0

    return {
        "final_value_inr": round(final_value, 2),
        "cagr_pct": round(cagr * 100, 2),
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
    }


def run_backtest(
    prices: pd.DataFrame,
    allocation: pd.DataFrame,
    budget: float,
    years: int = 3,
) -> dict:
    """Replays historical growth of the recommended portfolio vs. an equal-weight basket."""
    if prices.empty or allocation.empty:
        raise ValueError("Prices and allocation cannot be empty.")

    window_prices = prices.tail(years * TRADING_DAYS)
    daily_rets = window_prices.pct_change().dropna(how="all").fillna(0.0)

    # Portfolio daily returns using recommended weights
    weights = allocation.set_index("symbol")["weight"]
    port_daily_ret = daily_rets[weights.index].mul(weights, axis=1).sum(axis=1)

    # Benchmark: equal weight across all 8 cached stocks (0 extra API calls)
    bench_daily_ret = daily_rets.mean(axis=1)

    port_curve = budget * (1 + port_daily_ret).cumprod()
    bench_curve = budget * (1 + bench_daily_ret).cumprod()

    equity_curve = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "portfolio_value": round(float(port_curve.loc[idx]), 2),
            "benchmark_value": round(float(bench_curve.loc[idx]), 2),
        }
        for idx in port_curve.index
    ]

    return {
        "portfolio_metrics": _compute_metrics(port_daily_ret, port_curve, budget),
        "benchmark_metrics": _compute_metrics(bench_daily_ret, bench_curve, budget),
        "equity_curve": equity_curve,
    }