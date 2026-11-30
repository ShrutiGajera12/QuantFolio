from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.services.market_data import get_price_dataframe, get_api_calls_used
from app.engine.scorer import score_and_allocate
from app.engine.backtest import run_backtest

app = FastAPI(
    title="Invest Quant for Beginner",
    description="Risk-aware Indian equity portfolio recommendation and backtesting API.",
    version="1.0.0",
)


class RecommendRequest(BaseModel):
    budget: float = Field(default=100000, gt=0, description="Virtual investment budget in INR")
    risk_profile: Literal["conservative", "moderate", "aggressive"] = "moderate"
    years: Literal[1, 3] = 3
    top_n: int = Field(default=5, ge=3, le=8)


def _generate_rationale(stock: dict, risk_profile: str) -> str:
    """Builds a grounded plain-English explanation strictly from calculated numbers."""
    trend_text = (
        "trading in an upward trend (50-day average above 200-day average)"
        if stock["uptrend"]
        else "currently below its long-term moving-average trend"
    )
    risk_note = (
        "Higher price swings require tolerance for short-term dips."
        if stock["ann_vol_pct"] >= 25.0
        else "Relatively steady historical volatility helps cushion sharp drawdowns."
    )
    return (
        f"Selected for your {risk_profile} profile with {stock['ann_return_pct']}% annualized return, "
        f"{stock['ann_vol_pct']}% volatility, and a {stock['sharpe']} Sharpe ratio; it is {trend_text}. "
        f"{risk_note}"
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "project": "invest_quant_for_beginner",
        "api_calls_used": get_api_calls_used(),
        "monthly_quota_limit": 500,
    }


@app.post("/recommend")
def recommend_portfolio(req: RecommendRequest):
    try:
        prices = get_price_dataframe()
        allocation_df = score_and_allocate(
            prices=prices,
            budget=req.budget,
            risk_profile=req.risk_profile,
            top_n=req.top_n,
        )
        backtest_result = run_backtest(
            prices=prices,
            allocation=allocation_df,
            budget=req.budget,
            years=req.years,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    allocations = allocation_df.to_dict(orient="records")
    for item in allocations:
        item["rationale"] = _generate_rationale(item, req.risk_profile)

    return {
        "input": req.model_dump(),
        "allocations": allocations,
        "backtest": backtest_result,
        "api_calls_used": get_api_calls_used(),
        "disclaimer": (
            "Educational simulation using historical NSE data and virtual capital only. "
            "Not SEBI-registered investment advice."
        ),
    }