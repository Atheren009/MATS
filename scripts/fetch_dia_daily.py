"""
scripts/fetch_dia_daily.py
=========================
Fetch clean daily historical bars of Dow Jones Industrial Average (DIA ETF).
Covers 2015-01-01 to present (~11.8 years).

- Combines 2015 data via yfinance with 2016-2026 official Alpaca SIP/IEX bars.
- Cleanly formats timestamps to UTC.
- Deduplicates and sorts bars.
- Saves to Price Feed/DIA_daily_2015-2026.csv.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from alpaca.data.enums import DataFeed
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("fetch_dia_daily")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_system.config import (
    ALPACA_API_KEY,
    ALPACA_SECRET_KEY,
    validate_alpaca_credentials,
)

PRICE_FEED_DIR = ROOT / "Price Feed"
PRICE_FEED_DIR.mkdir(exist_ok=True)
OUTPUT_FILE = PRICE_FEED_DIR / "DIA_daily_2015-2026.csv"


def fetch_dia_daily() -> pd.DataFrame:
    dfs: list[pd.DataFrame] = []

    # 1. Fetch 2015 bars via yfinance
    try:
        import yfinance as yf
        log.info("Fetching 2015 DIA daily bars via yfinance (unadjusted)...")
        df_yf = yf.download("DIA", start="2015-01-01", end="2016-01-04", auto_adjust=False, progress=False)
        if isinstance(df_yf.columns, pd.MultiIndex):
            df_yf.columns = [col[0].lower() for col in df_yf.columns]
        else:
            df_yf.columns = [c.lower() for c in df_yf.columns]
        df_yf.index = pd.to_datetime(df_yf.index, utc=True)
        keep = ["open", "high", "low", "close", "volume"]
        df_yf = df_yf[[c for c in keep if c in df_yf.columns]].copy()
        log.info("Fetched %d bars for 2015 (%s to %s)", len(df_yf), df_yf.index[0].date(), df_yf.index[-1].date())
        dfs.append(df_yf)
    except Exception as exc:
        log.warning("2015 yfinance fetch warning: %s", exc)

    # 2. Fetch 2016-present via Alpaca SIP
    validate_alpaca_credentials()
    client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    now_utc = datetime.now(timezone.utc)
    sip_safe_end = now_utc - timedelta(days=2)

    try:
        log.info("Fetching 2016-present DIA daily bars via Alpaca SIP...")
        req_sip = StockBarsRequest(
            symbol_or_symbols=["DIA"],
            timeframe=TimeFrame.Day,
            start=datetime(2016, 1, 1, tzinfo=timezone.utc),
            end=sip_safe_end,
            feed=DataFeed.SIP,
            limit=10000,
        )
        bars_sip = client.get_stock_bars(req_sip)
        if bars_sip.df is not None and not bars_sip.df.empty:
            df_sip = bars_sip.df
            if isinstance(df_sip.index, pd.MultiIndex):
                df_sip = df_sip.xs("DIA", level="symbol") if "DIA" in df_sip.index.levels[0] else df_sip.reset_index(level=0, drop=True)
            log.info("Fetched %d daily bars via Alpaca SIP (%s to %s)", len(df_sip), df_sip.index[0].date(), df_sip.index[-1].date())
            dfs.append(df_sip)
    except Exception as exc:
        log.warning("Alpaca SIP fetch failed: %s", exc)

    # 3. Fetch recent bars via Alpaca IEX
    try:
        req_iex = StockBarsRequest(
            symbol_or_symbols=["DIA"],
            timeframe=TimeFrame.Day,
            start=sip_safe_end - timedelta(days=5),
            end=now_utc,
            feed=DataFeed.IEX,
            limit=1000,
        )
        bars_iex = client.get_stock_bars(req_iex)
        if bars_iex.df is not None and not bars_iex.df.empty:
            df_iex = bars_iex.df
            if isinstance(df_iex.index, pd.MultiIndex):
                df_iex = df_iex.xs("DIA", level="symbol") if "DIA" in df_iex.index.levels[0] else df_iex.reset_index(level=0, drop=True)
            log.info("Fetched %d recent daily bars via IEX (%s to %s)", len(df_iex), df_iex.index[0].date(), df_iex.index[-1].date())
            dfs.append(df_iex)
    except Exception as exc:
        log.warning("Alpaca IEX fetch failed: %s", exc)

    if not dfs:
        raise RuntimeError("No DIA daily bars fetched.")

    combined = pd.concat(dfs).sort_index()
    # Normalize index to timezone UTC
    combined.index = pd.to_datetime(combined.index, utc=True)
    # Deduplicate on date level
    combined["_date"] = combined.index.date
    combined = combined.drop_duplicates(subset=["_date"], keep="last").drop(columns=["_date"])

    keep_cols = ["open", "high", "low", "close", "volume", "trade_count", "vwap"]
    avail_cols = [c for c in keep_cols if c in combined.columns]
    combined = combined[avail_cols]

    combined.to_csv(OUTPUT_FILE)
    log.info("Saved %d clean DIA daily bars to %s (%s to %s)",
             len(combined), OUTPUT_FILE, combined.index[0].date(), combined.index[-1].date())
    return combined


if __name__ == "__main__":
    df = fetch_dia_daily()
    print("\nSample DIA Daily Bars:")
    print(df.head(3))
    print(df.tail(3))
