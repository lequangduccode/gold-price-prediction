"""
src/data_pipeline.py
Thu thập, làm sạch và đồng bộ dữ liệu giá vàng, DXY, và lãi suất FED.

Tasks covered:
  1.2 – Trích xuất dữ liệu giá vàng (GC=F, 10 năm, daily)
  1.3 – Thu thập chỉ số DXY (DX-Y.NYB) và lãi suất FED (^TNX)
  1.4 – Làm sạch & Đồng bộ dữ liệu
"""

import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

from src.utils import DATA_RAW, get_logger, save_processed_data

logger = get_logger("data_pipeline")

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
END_DATE   = datetime.today().strftime("%Y-%m-%d")
START_DATE = (datetime.today() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")

GOLD_TICKER  = "GC=F"       # Gold Futures
DXY_TICKER   = "DX-Y.NYB"  # US Dollar Index
FED_TICKER   = "^TNX"       # 10-Year US Treasury Yield (proxy for FED rate)


# ──────────────────────────────────────────────────────────────
# 1. Fetch individual datasets
# ──────────────────────────────────────────────────────────────
def fetch_gold_data(
    start: str = START_DATE,
    end: str   = END_DATE,
    save_raw: bool = True,
) -> pd.DataFrame:
    """
    Tải dữ liệu giá vàng (GC=F) từ Yahoo Finance.

    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume
    """
    logger.info(f"Fetching gold data  [{start} → {end}]")
    df = yf.download(GOLD_TICKER, start=start, end=end, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError("Gold data download returned empty DataFrame.")

    # Flatten multi-index columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index.name = "Date"
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    if save_raw:
        path = DATA_RAW / "gold_raw.csv"
        df.to_csv(path)
        logger.info(f"  Saved → {path}  ({len(df)} rows)")

    return df


def fetch_dxy_data(
    start: str = START_DATE,
    end: str   = END_DATE,
    save_raw: bool = True,
) -> pd.DataFrame:
    """
    Tải chỉ số DXY (Dollar Index) từ Yahoo Finance.

    Returns
    -------
    pd.DataFrame with column: DXY_Close
    """
    logger.info(f"Fetching DXY data   [{start} → {end}]")
    df = yf.download(DXY_TICKER, start=start, end=end, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError("DXY data download returned empty DataFrame.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Close"]].rename(columns={"Close": "DXY_Close"})
    df.index.name = "Date"

    if save_raw:
        path = DATA_RAW / "dxy_raw.csv"
        df.to_csv(path)
        logger.info(f"  Saved → {path}  ({len(df)} rows)")

    return df


def fetch_fed_rate_data(
    start: str = START_DATE,
    end: str   = END_DATE,
    save_raw: bool = True,
) -> pd.DataFrame:
    """
    Tải lãi suất US 10-Year Treasury (^TNX) làm proxy cho lãi suất FED.

    Returns
    -------
    pd.DataFrame with column: FED_Rate
    """
    logger.info(f"Fetching FED rate   [{start} → {end}]  (proxy: ^TNX)")
    df = yf.download(FED_TICKER, start=start, end=end, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError("FED rate data download returned empty DataFrame.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Close"]].rename(columns={"Close": "FED_Rate"})
    df.index.name = "Date"

    if save_raw:
        path = DATA_RAW / "fed_rate_raw.csv"
        df.to_csv(path)
        logger.info(f"  Saved → {path}  ({len(df)} rows)")

    return df


# ──────────────────────────────────────────────────────────────
# 2. Merge & Clean
# ──────────────────────────────────────────────────────────────
def merge_and_clean(
    gold_df: pd.DataFrame,
    dxy_df: pd.DataFrame,
    fed_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Gộp ba DataFrame, xử lý NaN bằng interpolation.

    Steps:
      - Join on Date index (inner join to keep only trading days)
      - Forward-fill then linear-interpolate any remaining NaN
      - Drop any remaining NaN rows
      - Remove rows where Gold Volume == 0 (market closed)

    Returns
    -------
    pd.DataFrame: Merged, clean dataset indexed by Date
    """
    logger.info("Merging datasets...")

    # Ensure datetime index
    for df in [gold_df, dxy_df, fed_df]:
        df.index = pd.to_datetime(df.index)

    # Merge: gold is the base (trading days define the timeline)
    merged = gold_df.join(dxy_df, how="left").join(fed_df, how="left")

    # Drop rows where market is closed (Volume = 0 or NaN)
    pre_drop = len(merged)
    merged = merged[merged["Volume"] > 0].copy()
    logger.info(f"  Removed {pre_drop - len(merged)} closed-market rows.")

    # Fill NaN in macro columns: forward-fill then interpolate
    macro_cols = ["DXY_Close", "FED_Rate"]
    merged[macro_cols] = merged[macro_cols].ffill().interpolate(method="linear")

    # Drop any remaining NaN rows
    merged.dropna(inplace=True)

    logger.info(f"  Final dataset: {len(merged)} rows × {len(merged.columns)} columns")
    logger.info(f"  Date range: {merged.index[0].date()} → {merged.index[-1].date()}")

    return merged


# ──────────────────────────────────────────────────────────────
# 3. Main pipeline
# ──────────────────────────────────────────────────────────────
def run_data_pipeline(
    start: str = START_DATE,
    end: str   = END_DATE,
    save: bool = True,
) -> pd.DataFrame:
    """
    Chạy toàn bộ pipeline thu thập dữ liệu.

    Returns
    -------
    pd.DataFrame: Dữ liệu sạch, sẵn sàng cho feature engineering.
    """
    gold_df = fetch_gold_data(start=start, end=end)
    dxy_df  = fetch_dxy_data(start=start, end=end)
    fed_df  = fetch_fed_rate_data(start=start, end=end)

    merged = merge_and_clean(gold_df, dxy_df, fed_df)

    if save:
        save_processed_data(merged, "gold_merged.csv")

    return merged


if __name__ == "__main__":
    df = run_data_pipeline()
    print(df.tail(5))
    print(f"\nShape: {df.shape}")
    print(f"NaN count:\n{df.isna().sum()}")
