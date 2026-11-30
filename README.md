# Invest Quant for Beginner

A risk-aware Indian equity portfolio recommendation and historical backtesting engine built with **FastAPI**, **Pandas/NumPy**, **SQLite**, and **Streamlit**. Designed as a read-only virtual capital simulator for NSE large-cap equities.

---

## Key Engineering Highlights

- **Quota-Safe Market Data Layer:** Fetches 3-year historical daily prices via `indianapi.in` and persists payloads in SQLite (`market_cache.db`) with an automated request counter and hard safety cap (30 calls), reducing repeated portfolio generation latency to sub-second local reads.
- **Deterministic Quantitative Scoring:** Evaluates equities across annualized return, annualized volatility, Sharpe ratio (benchmarked against a 7.25% Indian 10Y G-Sec yield proxy), and 50/200-day moving-average trend signals.
- **Risk-Profile Weighting & Backtesting:** Dynamically adjusts stock selection and capital weights across `conservative`, `moderate`, and `aggressive` profiles, benchmarking cumulative returns, CAGR, Max Drawdown, and Sharpe Ratio against an equal-weight basket.
- **Grounded Explainability & Compliance Framing:** Generates plain-English stock rationales strictly from computed quantitative metrics alongside explicit educational/non-SEBI-advisory disclaimers.

---

## System Architecture

```text
┌────────────────────┐      POST /recommend       ┌──────────────────────────┐
│  Streamlit +       │ ─────────────────────────► │  FastAPI Backend         │
│  Plotly Dashboard  │ ◄───────────────────────── │  (Pydantic Validation)   │
└────────────────────┘   Allocations + Curve      └────────────┬─────────────┘
                                                               │
                         ┌─────────────────────────────────────┼─────────────────────────────────────┐
                         ▼                                     ▼                                     ▼
          ┌──────────────────────────────┐      ┌──────────────────────────────┐      ┌──────────────────────────────┐
          │  SQLite Cache & Quota Guard  │      │  Quant Scorer (Pandas/NumPy) │      │  Historical Backtester       │
          │  (market_cache.db)           │ ───► │  Sharpe, Volatility, DMA     │ ───► │  CAGR, Max Drawdown, Curve   │
          └──────────────┬───────────────┘      └──────────────────────────────┘      └──────────────────────────────┘
                         │ (Cache miss only, capped)
                         ▼
          ┌──────────────────────────────┐
          │  indianapi.in REST API       │
          └──────────────────────────────┘
```

# Quantitative Methodology

Each cached stock is evaluated over trailing daily closing prices using a 252-day trading year and a 7.25% risk-free rate proxy. Portfolio construction adapts to the selected risk appetite (illustrative weighting rules):

| Risk Profile | Composite Scoring Formula | Capital Allocation Weighting | Portfolio Objective |
| :--- | :--- | :--- | :--- |
| **Conservative** | `0.6 × (100 / Volatility%) + 0.4 × max(Sharpe, 0)` | Inverse-volatility weighting (`1 / Volatility%`) | Dampen drawdowns and favor steady compounders |
| **Moderate** | `0.7 × Sharpe + 0.3 × Uptrend_Signal` | Score-proportional weighting | Balance risk-adjusted return with moving-average momentum |
| **Aggressive** | `0.7 × Annualized_Return + 0.3 × Uptrend_Signal` | Score-proportional weighting | Concentrate capital in high-momentum, high-growth equities |

Uptrend_Signal evaluates to 1.0 when the 50-day moving average exceeds the 200-day moving average, and 0.0 otherwise.

# Project Structure

invest_quant_for_beginner/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI routes, Pydantic schemas & grounded rationale builder
│   ├── services/
│   │   ├── __init__.py
│   │   └── market_data.py       # indianapi.in client, SQLite cache & API quota guard
│   └── engine/
│       ├── __init__.py
│       ├── scorer.py            # Multi-factor stock scoring & risk-adjusted allocation
│       └── backtest.py          # Historical portfolio vs. equal-weight benchmark simulation
├── tests/
│   ├── __init__.py
│   └── test_engine.py           # Offline pytest suite for scoring, drawdown & API responses
├── dashboard.py                 # Interactive Streamlit & Plotly frontend
├── .gitignore
└── README.md


### 1. Configure Environment Variable
Create a `.env` file in the project root:
```env
INDIAN_API_KEY=your_indianapi_key_here
```

### 2. Run Offline Unit Tests
```bash
pytest -v
```

### 3. Launch Backend & Dashboard
Open two terminals with `venv` activated:
```bash
# Terminal 1: Start FastAPI backend (Swagger UI at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs))
uvicorn app.main:app --reload

# Terminal 2: Start Streamlit dashboard (UI at http://localhost:8501)
streamlit run dashboard.py
```
