import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.0725  # ~7.25% India 10-year G-Sec benchmark yield
TRADING_DAYS = 252


def score_and_allocate(
    prices: pd.DataFrame,
    budget: float,
    risk_profile: str = "moderate",
    top_n: int = 5,
) -> pd.DataFrame:
    """Scores cached NSE stocks and returns a risk-weighted portfolio table."""
    if prices.empty:
        raise ValueError("Price table is empty. Run Step 2 cache fetch first.")

    daily_returns = prices.pct_change().dropna(how="all")

    records = []
    for symbol in prices.columns:
        series = prices[symbol].dropna()
        ret = daily_returns[symbol].dropna()
        if len(series) < 30 or ret.empty:
            continue

        ann_return = (1 + ret.mean()) ** TRADING_DAYS - 1
        ann_vol = ret.std() * np.sqrt(TRADING_DAYS)
        sharpe = (ann_return - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0.0

        dma_50 = series.rolling(50, min_periods=20).mean().iloc[-1]
        dma_200 = series.rolling(200, min_periods=50).mean().iloc[-1]
        uptrend = bool(dma_50 > dma_200)

        records.append({
            "symbol": symbol,
            "last_price": round(float(series.iloc[-1]), 2),
            "ann_return_pct": round(float(ann_return * 100), 2),
            "ann_vol_pct": round(float(ann_vol * 100), 2),
            "sharpe": round(float(sharpe), 3),
            "uptrend": uptrend,
        })

    df = pd.DataFrame(records)
    profile = risk_profile.strip().lower()

    if profile == "conservative":
        # Prioritize low volatility and positive risk-adjusted return
        df["score"] = (100 / df["ann_vol_pct"].clip(lower=1.0)) * 0.6 + df["sharpe"].clip(lower=0) * 0.4
    elif profile == "aggressive":
        # Prioritize high annualized return and upward moving-average trend
        df["score"] = (df["ann_return_pct"] / 100) * 0.7 + df["uptrend"].astype(float) * 0.3
    else:  # moderate
        df["score"] = df["sharpe"] * 0.7 + df["uptrend"].astype(float) * 0.3

    top = df.sort_values("score", ascending=False).head(min(top_n, len(df))).copy()

    if profile == "conservative":
        raw_weights = 1 / top["ann_vol_pct"].clip(lower=1.0)
    else:
        raw_weights = top["score"].clip(lower=0.01)

    top["weight"] = (raw_weights / raw_weights.sum()).round(4)
    top["allocated_inr"] = (top["weight"] * budget).round(2)
    top["virtual_shares"] = (top["allocated_inr"] // top["last_price"]).astype(int)

    return top[
        [
            "symbol",
            "last_price",
            "ann_return_pct",
            "ann_vol_pct",
            "sharpe",
            "uptrend",
            "weight",
            "allocated_inr",
            "virtual_shares",
        ]
    ]