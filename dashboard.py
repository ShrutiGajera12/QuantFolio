import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Invest Quant | Portfolio & Backtest Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Header ---
st.title("Invest Quant")
st.caption("Risk-Aware Indian Equity Portfolio Allocation & Historical Backtesting Engine")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Portfolio Parameters")
    budget = st.number_input(
        "Simulated Capital (₹)",
        min_value=10000,
        max_value=10000000,
        value=100000,
        step=10000,
    )
    risk_profile = st.selectbox(
        "Risk Appetite",
        options=["conservative", "moderate", "aggressive"],
        index=1,
        format_func=lambda x: x.capitalize(),
    )
    years = st.radio(
        "Backtest Horizon",
        options=[1, 3],
        index=1,
        format_func=lambda y: f"{y} Year{'s' if y > 1 else ''}",
        horizontal=True,
    )
    top_n = st.slider("Portfolio Basket Size", min_value=3, max_value=8, value=5)

    st.divider()
    st.markdown(
        "**Methodology**\n"
        "- **Scoring:** Sharpe Ratio, Annualized Volatility & 50/200-DMA Trend\n"
        "- **Benchmark:** Equal-Weight Large-Cap Basket\n"
        "- **Risk-Free Proxy:** 7.25% (10Y G-Sec)"
    )

# --- Fetch Recommendation from FastAPI ---
try:
    response = requests.post(
        f"{API_URL}/recommend",
        json={
            "budget": float(budget),
            "risk_profile": risk_profile,
            "years": years,
            "top_n": top_n,
        },
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
except requests.exceptions.ConnectionError:
    st.error("Portfolio engine service is offline. Please start the backend service and refresh.")
    st.stop()
except Exception:
    st.error("Unable to compute portfolio analytics at the moment. Please try again.")
    st.stop()

alloc_df = pd.DataFrame(data["allocations"])
port_m = data["backtest"]["portfolio_metrics"]
bench_m = data["backtest"]["benchmark_metrics"]
curve_df = pd.DataFrame(data["backtest"]["equity_curve"])

# --- Top KPI Strip ---
st.subheader("Performance & Risk Summary")
k1, k2, k3, k4 = st.columns(4)

net_gain = port_m["final_value_inr"] - budget
cagr_alpha = port_m["cagr_pct"] - bench_m["cagr_pct"]

k1.metric(
    label=f"{years}Y Simulated Value",
    value=f"₹{port_m['final_value_inr']:,.0f}",
    delta=f"₹{net_gain:+,.0f} Net Gain",
)
k2.metric(
    label="Portfolio CAGR",
    value=f"{port_m['cagr_pct']:.2f}%",
    delta=f"{cagr_alpha:+.2f}% vs Benchmark",
)
k3.metric(
    label="Max Drawdown",
    value=f"{port_m['max_drawdown_pct']:.2f}%",
    delta=f"Benchmark: {bench_m['max_drawdown_pct']:.2f}%",
    delta_color="off",
)
k4.metric(
    label="Sharpe Ratio",
    value=f"{port_m['sharpe_ratio']:.2f}",
    delta=f"Benchmark: {bench_m['sharpe_ratio']:.2f}",
    delta_color="off",
)

st.divider()

# --- Analytics Visualizations ---
col_left, col_right = st.columns([1, 1.55], gap="large")

with col_left:
    st.subheader("Capital Allocation")
    fig_pie = px.pie(
        alloc_df,
        names="symbol",
        values="allocated_inr",
        hole=0.52,
        color_discrete_sequence=px.colors.sequential.Blues_r,
    )
    fig_pie.update_traces(
        textposition="inside",
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Allocation: ₹%{value:,.2f}<br>Weight: %{percent}<extra></extra>",
    )
    fig_pie.update_layout(
        showlegend=False,
        margin=dict(t=10, b=10, l=10, r=10),
        height=360,
    )
    st.plotly_chart(fig_pie, width="stretch")

with col_right:
    st.subheader(f"{years}-Year Cumulative Growth vs. Benchmark")
    plot_df = curve_df.rename(
        columns={
            "portfolio_value": "Recommended Portfolio",
            "benchmark_value": "Equal-Weight Basket",
        }
    )
    fig_line = px.line(
        plot_df,
        x="date",
        y=["Recommended Portfolio", "Equal-Weight Basket"],
        color_discrete_map={
            "Recommended Portfolio": "#1D4ED8",
            "Equal-Weight Basket": "#94A3B8",
        },
    )
    fig_line.update_traces(line=dict(width=2.3))
    fig_line.update_layout(
        hovermode="x unified",
        yaxis_title="Portfolio Value (₹)",
        xaxis_title="",
        yaxis_tickprefix="₹",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=30, b=10, l=10, r=10),
        height=360,
    )
    st.plotly_chart(fig_line, width="stretch")

st.divider()

# --- Detailed Holdings & Rationale Tabs ---
tab_table, tab_rationale = st.tabs(["Holdings & Risk Metrics", "Quantitative Selection Rationale"])

with tab_table:
    table_df = alloc_df.copy()
    table_df["weight_pct"] = table_df["weight"] * 100
    table_df["trend_signal"] = table_df["uptrend"].map(
        {True: "Bullish (50D > 200D)", False: "Consolidating"}
    )

    display_cols = [
        "symbol",
        "last_price",
        "ann_return_pct",
        "ann_vol_pct",
        "sharpe",
        "trend_signal",
        "weight_pct",
        "allocated_inr",
        "virtual_shares",
    ]

    st.dataframe(
        table_df[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "symbol": st.column_config.TextColumn("NSE Ticker"),
            "last_price": st.column_config.NumberColumn("Last Close", format="₹%.2f"),
            "ann_return_pct": st.column_config.NumberColumn("Ann. Return", format="%.2f%%"),
            "ann_vol_pct": st.column_config.NumberColumn("Volatility", format="%.2f%%"),
            "sharpe": st.column_config.NumberColumn("Sharpe Ratio", format="%.2f"),
            "trend_signal": st.column_config.TextColumn("Trend Signal"),
            "weight_pct": st.column_config.ProgressColumn(
                "Weight", format="%.1f%%", min_value=0, max_value=100
            ),
            "allocated_inr": st.column_config.NumberColumn("Allocated Capital", format="₹%.2f"),
            "virtual_shares": st.column_config.NumberColumn("Simulated Qty", format="%d"),
        },
    )

with tab_rationale:
    for row in data["allocations"]:
        with st.container(border=True):
            top_row_l, top_row_r = st.columns([3, 1])
            top_row_l.markdown(f"**{row['symbol']}** — Weight: **{row['weight'] * 100:.1f}%**")
            top_row_r.markdown(
                f"<div style='text-align:right; color:#1D4ED8; font-weight:600;'>"
                f"₹{row['allocated_inr']:,.2f} ({row['virtual_shares']} shares)</div>",
                unsafe_allow_html=True,
            )
            st.write(row["rationale"])

st.caption(f"Disclaimer: {data['disclaimer']}")