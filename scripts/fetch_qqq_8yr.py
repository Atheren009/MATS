"""
scripts/fetch_qqq_8yr.py
========================
Fetch 8 full years of QQQ 15-minute historical bars from Alpaca API.
Covers 2018-10-12 to 2026-10-12.

- Uses 90-day chunking to avoid Alpaca's 10,000 bar single-request ceiling.
- Uses DataFeed.SIP for historical depth (back to 2016).
- Switches to DataFeed.IEX for recent bars if within SIP delay window.
- Saves clean, deduplicated, sorted bars to Price Feed/QQQ_15min_2018-2026.csv.
"""

from __future__ import annotations

import logging
import sys
import time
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
log = logging.getLogger("fetch_qqq_8yr")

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

OUTPUT_FILE = PRICE_FEED_DIR / "QQQ_15min_2018-2026.csv"


def fetch_qqq_8_years(
    start_date: datetime,
    end_date: datetime,
    chunk_days: int = 90,
) -> pd.DataFrame:
    """Fetch 15-minute bars in chunks from Alpaca."""
    validate_alpaca_credentials()
    client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    tf = TimeFrame(15, TimeFrameUnit.Minute)

    all_dfs: list[pd.DataFrame] = []
    current_start = start_date
    now_utc = datetime.now(timezone.utc)
    sip_safe_cutoff = now_utc - timedelta(days=1)

    chunk_idx = 0
    total_chunks = int(np.ceil((end_date - start_date).days / chunk_days))

    log.info("Starting Alpaca 8-year QQQ 15-min fetch: %s to %s (~%d chunks)",
             start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"), total_chunks)

    while current_start < end_date:
        chunk_idx += 1
        current_end = min(current_start + timedelta(days=chunk_days), end_date)

        # Decide feed: SIP is allowed for history older than 1 day on free tier; IEX for recent
        feeds_to_try = [DataFeed.SIP, DataFeed.IEX] if current_end <= sip_safe_cutoff else [DataFeed.IEX, DataFeed.SIP]

        chunk_df = None
        for feed in feeds_to_try:
            try:
                req = StockBarsRequest(
                    symbol_or_symbols=["QQQ"],
                    timeframe=tf,
                    start=current_start,
                    end=current_end,
                    feed=feed,
                    limit=10000,
                )
                bars = client.get_stock_bars(req)
                if bars.df is not None and not bars.df.empty:
                    chunk_df = bars.df
                    log.info(
                        "[%d/%d] %s → %s: fetched %d bars via %s",
                        chunk_idx, total_chunks,
                        current_start.strftime("%Y-%m-%d"),
                        current_end.strftime("%Y-%m-%d"),
                        len(chunk_df), feed.value,
                    )
                    break
            except Exception as exc:
                log.warning("Chunk [%d/%d] feed %s failed: %s", chunk_idx, total_chunks, feed.value, exc)

        if chunk_df is not None and not chunk_df.empty:
            if isinstance(chunk_df.index, pd.MultiIndex):
                chunk_df = chunk_df.droplevel("symbol")
            all_dfs.append(chunk_df)
        else:
            log.warning("[%d/%d] %s → %s: 0 bars returned",
                        chunk_idx, total_chunks,
                        current_start.strftime("%Y-%m-%d"),
                        current_end.strftime("%Y-%m-%d"))

        current_start = current_end
        # Polite pause to respect rate limits
        time.sleep(0.3)

    if not all_dfs:
        raise RuntimeError("No data could be retrieved from Alpaca!")

    combined = pd.concat(all_dfs, axis=0)
    combined.index = pd.to_datetime(combined.index, utc=True)
    combined.index.name = "timestamp"

    # Deduplicate and sort
    combined = combined[~combined.index.duplicated(keep="last")]
    combined = combined.sort_index()

    # Standardize column names
    col_map = {
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "trade_count": "trade_count",
        "vwap": "vwap",
    }
    rename_dict = {c: col_map[c] for c in combined.columns if c in col_map}
    combined = combined[list(rename_dict.keys())].rename(columns=rename_dict)

    return combined


def main():
    now_utc = datetime.now(timezone.utc)
    # Exactly 8 years back
    start_dt = now_utc - timedelta(days=8 * 365 + 2)  # accounts for leap years
    end_dt = now_utc

    log.info("Requesting QQQ 15-minute bars from Alpaca for 8 years...")
    log.info("Target window: %s to %s", start_dt.strftime("%Y-%m-%d %H:%M:%S UTC"), end_dt.strftime("%Y-%m-%d %H:%M:%S UTC"))

    df = fetch_qqq_8_years(start_dt, end_dt, chunk_days=90)

    log.info("=" * 65)
    log.info("DATA FETCH COMPLETE")
    log.info("Total 15-min bars : %d", len(df))
    log.info("Date range        : %s to %s", df.index[0], df.index[-1])
    log.info("Trading days      : %d", len(np.unique(df.index.date)))
    log.info("Price range       : $%.2f - $%.2f", df["low"].min(), df["high"].max())
    log.info("First bar close   : $%.2f (%s)", df["close"].iloc[0], df.index[0].date())
    log.info("Last bar close    : $%.2f (%s)", df["close"].iloc[-1], df.index[-1].date())
    log.info("=" * 65)

    # Save to CSV
    df.to_csv(OUTPUT_FILE)
    log.info("Saved 8-year dataset to %s (%.2f MB)", OUTPUT_FILE, OUTPUT_FILE.stat().st_size / (1024 * 1024))

    # Also display regular session bars count
    et = df.index.tz_convert("US/Eastern")
    hm = et.hour * 100 + et.minute
    rth_mask = (hm >= 930) & (hm <= 1600)
    log.info("Regular Trading Hours (RTH) 09:30-16:00 ET bars: %d", rth_mask.sum())


if __name__ == "__main__":
    main()
