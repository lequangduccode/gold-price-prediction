"""
src/feature_engineering.py
Tính toán các chỉ báo kỹ thuật và gán nhãn mục tiêu.

Tasks covered:
  2.1 – RSI(14), MACD(12,26,9), Bollinger Bands(20,2), EMA(20,50,200)
  2.3 – Gán nhãn Target: 1 nếu Close(t+1) > Close(t), else 0

No look-ahead bias: tất cả chỉ báo chỉ dùng dữ liệu tại t hoặc trước đó.
Target dựa trên Close(t+1) – shift(-1) – sau đó loại bỏ hàng NaN cuối.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import pandas_ta as ta

from src.utils import get_logger, load_processed_data, save_processed_data

logger = get_logger("feature_engineering")


# ──────────────────────────────────────────────────────────────
# 1. Technical Indicators (Task 2.1)
# ──────────────────────────────────────────────────────────────
def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính toán các chỉ báo kỹ thuật sử dụng pandas-ta.
    Không có look-ahead bias: chỉ dùng dữ liệu từ t về trước.

    Indicators added:
      - RSI(14)
      - MACD(12, 26, 9)  → MACD line, Signal line, Histogram
      - Bollinger Bands(20, 2) → BBL (lower), BBM (mid), BBU (upper), BBB (bandwidth), BBP (%B)
      - EMA(20), EMA(50), EMA(200)
      - ROC(5)  – Rate of Change (momentum)
      - ATR(14) – Average True Range (volatility)
      - OBV     – On-Balance Volume

    Parameters
    ----------
    df : pd.DataFrame with columns [Open, High, Low, Close, Volume]

    Returns
    -------
    pd.DataFrame with all original columns + indicator columns
    """
    df = df.copy()
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    vol   = df["Volume"]

    logger.info("Computing RSI(14)...")
    df["RSI_14"] = ta.rsi(close, length=14)

    logger.info("Computing MACD(12,26,9)...")
    macd_df = ta.macd(close, fast=12, slow=26, signal=9)
    if macd_df is not None:
        df["MACD"]        = macd_df.iloc[:, 0]   # MACD line
        df["MACD_Signal"] = macd_df.iloc[:, 1]   # Signal line
        df["MACD_Hist"]   = macd_df.iloc[:, 2]   # Histogram

    logger.info("Computing Bollinger Bands(20,2)...")
    bb_df = ta.bbands(close, length=20, std=2)
    if bb_df is not None:
        cols = bb_df.columns.tolist()
        df["BB_Lower"] = bb_df[cols[0]]   # BBL
        df["BB_Mid"]   = bb_df[cols[1]]   # BBM
        df["BB_Upper"] = bb_df[cols[2]]   # BBU
        df["BB_Band"]  = bb_df[cols[3]]   # BBB (bandwidth)
        df["BB_Pct"]   = bb_df[cols[4]]   # BBP (%B)

    logger.info("Computing EMA(20, 50, 200)...")
    df["EMA_20"]  = ta.ema(close, length=20)
    df["EMA_50"]  = ta.ema(close, length=50)
    df["EMA_200"] = ta.ema(close, length=200)

    logger.info("Computing ROC(5), ATR(14), OBV...")
    df["ROC_5"] = ta.roc(close, length=5)
    df["ATR_14"] = ta.atr(high, low, close, length=14)
    df["OBV"] = ta.obv(close, vol)

    # Price-derived features (no look-ahead)
    df["Returns_1d"]  = close.pct_change(1)
    df["Returns_5d"]  = close.pct_change(5)
    df["Returns_20d"] = close.pct_change(20)
    df["High_Low_Pct"] = (high - low) / close  # Daily range
    df["Price_DXY_Ratio"] = close / df["DXY_Close"]

    # EMA crossover signals
    df["EMA_20_50_Cross"]  = (df["EMA_20"] > df["EMA_50"]).astype(int)
    df["EMA_50_200_Cross"] = (df["EMA_50"] > df["EMA_200"]).astype(int)

    logger.info(f"  Added {len(df.columns)} total columns (including original).")
    return df


# ──────────────────────────────────────────────────────────────
# 2. Target Label (Task 2.3)
# ──────────────────────────────────────────────────────────────
def create_target_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo cột Target:
      Target = 1 nếu Close(t+1) > Close(t)   → Giá tăng ngày mai
      Target = 0 nếu Close(t+1) <= Close(t)  → Giá giảm hoặc đứng
    
    Hàng cuối cùng sẽ bị NaN vì không có t+1, loại bỏ trước khi trả về.
    """
    df = df.copy()
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(float)
    # Shift(-1) for the last row creates NaN → drop it
    df.dropna(subset=["Target"], inplace=True)
    df["Target"] = df["Target"].astype(int)

    up_count   = (df["Target"] == 1).sum()
    down_count = (df["Target"] == 0).sum()
    total      = len(df)
    logger.info(f"  Class balance → UP: {up_count} ({up_count/total*100:.1f}%)  "
                f"DOWN: {down_count} ({down_count/total*100:.1f}%)")
    return df


# ──────────────────────────────────────────────────────────────
# 3. Feature Selection
# ──────────────────────────────────────────────────────────────
FEATURE_COLS = [
    # Price-based
    "Returns_1d", "Returns_5d", "Returns_20d",
    "High_Low_Pct", "Price_DXY_Ratio",
    # Momentum
    "RSI_14", "ROC_5",
    # Trend
    "MACD", "MACD_Signal", "MACD_Hist",
    "EMA_20_50_Cross", "EMA_50_200_Cross",
    # Volatility
    "BB_Pct", "BB_Band", "ATR_14",
    # Volume
    "OBV",
    # Macro
    "DXY_Close", "FED_Rate",
]

TARGET_COL = "Target"


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Extract feature matrix X and target vector y.

    Returns
    -------
    (X, y): DataFrames ready for model training
    """
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(available_features)
    if missing:
        logger.warning(f"  Missing feature columns: {missing}")

    X = df[available_features].copy()
    y = df[TARGET_COL].copy()

    # Drop rows with NaN in features (from indicator warm-up period)
    valid_mask = X.notna().all(axis=1)
    X = X[valid_mask]
    y = y[valid_mask]

    logger.info(f"  Feature matrix: {X.shape}  |  Target: {y.shape}")
    return X, y


# ──────────────────────────────────────────────────────────────
# 4. Main pipeline
# ──────────────────────────────────────────────────────────────
def run_feature_pipeline(
    input_file: str = "gold_merged.csv",
    output_file: str = "gold_features.csv",
) -> pd.DataFrame:
    """
    Chạy toàn bộ pipeline feature engineering.
    Load → Compute Indicators → Create Target → Save.
    """
    logger.info("=== Feature Engineering Pipeline ===")
    df = load_processed_data(input_file)

    df = compute_technical_indicators(df)
    df = create_target_label(df)

    # Drop rows with NaN from indicator warm-up (EMA_200 needs 200 bars)
    n_before = len(df)
    df.dropna(inplace=True)
    n_after = len(df)
    logger.info(f"  Dropped {n_before - n_after} warm-up rows (NaN from indicators).")

    save_processed_data(df, output_file)
    logger.info(f"  Final dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    df = run_feature_pipeline()
    print(df[FEATURE_COLS + [TARGET_COL]].tail(5))
