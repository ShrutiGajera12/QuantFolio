import json
import os
import sqlite3
from datetime import datetime
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://stock.indianapi.in"
DB_PATH = "market_cache.db"
SAFETY_CAP = 30  # Hard stop so you never burn through your 500/month limit

# 8 liquid Nifty 50 stocks = only 8 API calls total
STOCKS = [
    "TCS", "RELIANCE", "HDFCBANK", "ICICIBANK",
    "INFY", "ITC", "LT", "SUNPHARMA"
]


def _headers() -> dict:
    api_key = os.getenv("INDIAN_API_KEY", "").strip()
    if not api_key:
        raise ValueError("INDIAN_API_KEY is missing in your .env file.")
    return {"X-Api-Key": api_key}


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS history_cache ("
        "symbol TEXT PRIMARY KEY, "
        "history_json TEXT, "
        "updated_at TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS details_cache ("
        "symbol TEXT PRIMARY KEY, "
        "details_json TEXT, "
        "updated_at TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS api_usage ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "endpoint TEXT, "
        "symbol TEXT, "
        "called_at TEXT)"
    )


def get_api_calls_used() -> int:
    with sqlite3.connect(DB_PATH) as conn:
        _init_db(conn)
        row = conn.execute("SELECT COUNT(*) FROM api_usage").fetchone()
        return int(row[0]) if row else 0


def _guarded_get(conn: sqlite3.Connection, endpoint: str, params: dict, symbol: str) -> dict:
    used = conn.execute("SELECT COUNT(*) FROM api_usage").fetchone()[0]
    if used >= SAFETY_CAP:
        raise RuntimeError(f"Safety cap reached ({used}/{SAFETY_CAP} requests used). Using cache only.")

    res = requests.get(f"{BASE_URL}{endpoint}", params=params, headers=_headers(), timeout=15)
    conn.execute(
        "INSERT INTO api_usage (endpoint, symbol, called_at) VALUES (?, ?, ?)",
        (endpoint, symbol, datetime.now().isoformat()),
    )
    conn.commit()
    res.raise_for_status()
    return res.json()


def fetch_history_cache(force_refresh: bool = False) -> dict:
    """Fetches 3Y price history once per stock (8 calls total) and caches permanently."""
    results = {}
    with sqlite3.connect(DB_PATH) as conn:
        _init_db(conn)
        for symbol in STOCKS:
            row = conn.execute(
                "SELECT history_json FROM history_cache WHERE symbol = ?",
                (symbol,),
            ).fetchone()

            if row and not force_refresh:
                results[symbol] = json.loads(row[0])
                continue

            hist_data = _guarded_get(
                conn,
                "/historical_data",
                {"stock_name": symbol, "period": "3yr", "filter": "price"},
                symbol,
            )
            conn.execute(
                "INSERT OR REPLACE INTO history_cache (symbol, history_json, updated_at) "
                "VALUES (?, ?, ?)",
                (symbol, json.dumps(hist_data), datetime.now().isoformat()),
            )
            conn.commit()
            results[symbol] = hist_data

    return results


def get_price_dataframe(force_refresh: bool = False) -> pd.DataFrame:
    """Converts cached historical JSON into a Pandas DataFrame of daily closing prices."""
    raw = fetch_history_cache(force_refresh=force_refresh)
    series_map = {}

    for symbol, payload in raw.items():
        datasets = payload.get("datasets", [])
        if not datasets:
            continue
        price_ds = next(
            (d for d in datasets if str(d.get("metric", "")).lower() == "price"),
            datasets[0],
        )
        values = price_ds.get("values", [])
        if not values:
            continue

        df_s = pd.DataFrame(values, columns=["Date", symbol])
        df_s["Date"] = pd.to_datetime(df_s["Date"])
        df_s[symbol] = pd.to_numeric(df_s[symbol], errors="coerce")
        series_map[symbol] = df_s.set_index("Date")[symbol]

    if not series_map:
        return pd.DataFrame()

    return pd.DataFrame(series_map).sort_index().ffill().dropna(how="all")