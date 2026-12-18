"""
scripts/fetch_gold_5min.py
==========================
Fetch 5-minute bars for Gold from 2023-01-01 to present:
1. Primary: SPDR Gold Shares (GLD ETF, institutional gold bullion proxy) via Alpaca SIP.
2. Futures: COMEX Gold Futures (GC=F) via yfinance for the available 60-day window.
Saves to:
  - Price Feed/GLD_5min_2023-2026.csv
  - Price Feed/GC_5min_recent.csv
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
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("fetch_gold_5min")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_system.config import (
    ALPACA_API_KEY,
    ALPACA_SECRET_KEY,
    validate_alpaca_credentials,
)

FEED_DIR = ROOT / "Price Feed"
FEED_DIR.mkdir(exist_ok=True)

GLD_OUTPUT = FEED_DIR / "GLD_5min_2023-2026.csv"
GC_OUTPUT = FEED_DIR / "GC_5min_recent.csv"


def fetch_gld_5min_from_2023(
    start_date: datetime = datetime(2023, 1, 1, tzinfo=timezone.utc),
    end_date: datetime = datetime(2026, 10, 10, tzinfo=timezone.utc),
    chunk_days: int = 60,
) -> pd.DataFrame:
    validate_alpaca_credentials()
    client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    tf = TimeFrame(5, TimeFrameUnit.Minute)
    now_utc = datetime.now(timezone.utc)
    sip_safe_end = min(end_date, now_utc - timedelta(days=2))

    log.info("Fetching GLD 5-min bars from %s to %s", start_date.date(), end_date.date())
    curr_start = start_date
    dfs: list[pd.DataFrame] = []

    while curr_start < sip_safe_end:
        curr_end = min(curr_start + timedelta(days=chunk_days), sip_safe_end)
        try:
            req = StockBarsRequest(
                symbol_or_symbols=["GLD"],
                timeframe=tf,
                start=curr_start,
                end=curr_end,
                feed=DataFeed.SIP,
                limit=10000,
            )
            bars = client.get_stock_bars(req)
            if bars.df is not None and not bars.df.empty:
                df_chunk = bars.df
                if isinstance(df_chunk.index, pd.MultiIndex):
                    df_chunk = df_chunk.xs("GLD", level="symbol") if "GLD" in df_chunk.index.levels[0] else df_chunk.reset_index(level=0, drop=True)
                dfs.append(df_chunk)
                log.info("  %s → %s: %d bars (SIP)", curr_start.date(), curr_end.date(), len(df_chunk))
        except Exception as exc:
            log.warning("Chunk %s to %s failed: %s", curr_start.date(), curr_end.date(), exc)
        curr_start = curr_end

    # Fetch recent bars via IEX
    if sip_safe_end < end_date:
        try:
            req_recent = StockBarsRequest(
                symbol_or_symbols=["GLD"],
                timeframe=tf,
                start=sip_safe_end - timedelta(days=3),
                end=end_date,
                feed=DataFeed.IEX,
                limit=10000,
            )
            bars_iex = client.get_stock_bars(req_recent)
            if bars_iex.df is not None and not bars_iex.df.empty:
                df_iex = bars_iex.df
                if isinstance(df_iex.index, pd.MultiIndex):
                    df_iex = df_iex.xs("GLD", level="symbol") if "GLD" in df_iex.index.levels[0] else df_iex.reset_index(level=0, drop=True)
                dfs.append(df_iex)
                log.info("  Recent IEX bars: %d", len(df_iex))
        except Exception as exc:
            log.warning("Recent IEX fetch failed: %s", exc)

    if not dfs:
        raise RuntimeError("No GLD bars fetched.")

    combined = pd.concat(dfs).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    keep_cols = ["open", "high", "low", "close", "volume", "trade_count", "vwap"]
    combined = combined[[c for c in keep_cols if c in combined.columns]]

    combined.to_csv(GLD_OUTPUT)
    log.info("Saved %d clean GLD 5-min bars to %s (%s to %s)",
             len(combined), GLD_OUTPUT, combined.index[0].date(), combined.index[-1].date())
    return combined


def fetch_gc_futures_5min_recent() -> pd.DataFrame:
    try:
        import yfinance as yf
        log.info("Fetching GC=F 5-min futures bars for 60-day window via yfinance...")
        df = yf.download("GC=F", interval="5m", period="60d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0].lower() for c in df.columns]
        else:
            df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index, utc=True)
        keep = ["open", "high", "low", "close", "volume"]
        df = df[[c for c in keep if c in df.columns]].copy()
        df.to_csv(GC_OUTPUT)
        log.info("Saved %d GC futures 5-min bars to %s (%s to %s)",
                 len(df), GC_OUTPUT, df.index[0].date(), df.index[-1].date())
        return df
    except Exception as exc:
        log.warning("GC=F fetch failed: %s", exc)
        return pd.DataFrame()


def main():
    fetch_gld_5min_from_2023()
    fetch_gc_futures_5min_recent()


if __name__ == "__main__":
    main()
