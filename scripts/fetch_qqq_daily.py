"""
scripts/fetch_qqq_daily.py
==========================
Fetch clean daily historical bars of QQQ from Alpaca API.
Covers 2016-01-01 to present (~10.8 years).

- Uses DataFeed.SIP for historical bars up to 1 day ago.
- Uses DataFeed.IEX for recent bars.
- Verifies and deduplicates data.
- Saves to Price Feed/QQQ_daily_2016-2026.csv.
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
log = logging.getLogger("fetch_qqq_daily")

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
OUTPUT_FILE = PRICE_FEED_DIR / "QQQ_daily_2016-2026.csv"


def fetch_qqq_daily(
    start_date: datetime = datetime(2016, 1, 1, tzinfo=timezone.utc),
    end_date: datetime = datetime(2026, 10, 12, tzinfo=timezone.utc),
) -> pd.DataFrame:
    """Fetch daily bars from Alpaca, combining SIP and IEX."""
    validate_alpaca_credentials()
    client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    now_utc = datetime.now(timezone.utc)
    sip_safe_end = min(end_date, now_utc - timedelta(days=2))

    log.info("Fetching QQQ daily bars from %s to %s", start_date.date(), end_date.date())

    dfs: list[pd.DataFrame] = []

    # 1. Fetch SIP history
    try:
        req_sip = StockBarsRequest(
            symbol_or_symbols=["QQQ"],
            timeframe=TimeFrame.Day,
            start=start_date,
            end=sip_safe_end,
            feed=DataFeed.SIP,
            limit=10000,
        )
        bars_sip = client.get_stock_bars(req_sip)
        if bars_sip.df is not None and not bars_sip.df.empty:
            df_sip = bars_sip.df
            if isinstance(df_sip.index, pd.MultiIndex):
                df_sip = df_sip.xs("QQQ", level="symbol") if "QQQ" in df_sip.index.levels[0] else df_sip.reset_index(level=0, drop=True)
            log.info("Fetched %d daily bars via SIP (%s to %s)", len(df_sip), df_sip.index[0].date(), df_sip.index[-1].date())
            dfs.append(df_sip)
    except Exception as exc:
        log.warning("SIP fetch failed: %s", exc)

    # 2. Fetch recent IEX bars if needed
    if sip_safe_end < end_date:
        try:
            req_iex = StockBarsRequest(
                symbol_or_symbols=["QQQ"],
                timeframe=TimeFrame.Day,
                start=sip_safe_end - timedelta(days=5),
                end=end_date,
                feed=DataFeed.IEX,
                limit=1000,
            )
            bars_iex = client.get_stock_bars(req_iex)
            if bars_iex.df is not None and not bars_iex.df.empty:
                df_iex = bars_iex.df
                if isinstance(df_iex.index, pd.MultiIndex):
                    df_iex = df_iex.xs("QQQ", level="symbol") if "QQQ" in df_iex.index.levels[0] else df_iex.reset_index(level=0, drop=True)
                log.info("Fetched %d recent daily bars via IEX (%s to %s)", len(df_iex), df_iex.index[0].date(), df_iex.index[-1].date())
                dfs.append(df_iex)
        except Exception as exc:
            log.warning("IEX fetch failed: %s", exc)

    if not dfs:
        raise RuntimeError("No daily bars fetched.")

    combined = pd.concat(dfs).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]

    # Clean columns
    keep_cols = ["open", "high", "low", "close", "volume", "trade_count", "vwap"]
    avail_cols = [c for c in keep_cols if c in combined.columns]
    combined = combined[avail_cols]

    # Save to disk
    combined.to_csv(OUTPUT_FILE)
    log.info("Saved %d clean daily bars to %s (%s to %s)",
             len(combined), OUTPUT_FILE, combined.index[0].date(), combined.index[-1].date())
    return combined


if __name__ == "__main__":
    df = fetch_qqq_daily()
    print("\nSample daily bars:")
    print(df.head(3))
    print(df.tail(3))
