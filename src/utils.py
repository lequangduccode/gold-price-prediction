"""
src/utils.py
Utility functions shared across the project.
"""

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent.parent
DATA_RAW   = ROOT_DIR / "data" / "raw"
DATA_PROC  = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

for _p in [DATA_RAW, DATA_PROC, MODELS_DIR]:
    _p.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
def get_logger(name: str = "gold_prediction") -> logging.Logger:
    """Return a configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ─────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────
def load_processed_data(filename: str = "gold_features.csv") -> pd.DataFrame:
    """Load a CSV from the processed data directory."""
    path = DATA_PROC / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Processed file not found: {path}\n"
            "Run notebooks/01_data_collection.ipynb first."
        )
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


def save_processed_data(df: pd.DataFrame, filename: str = "gold_features.csv") -> None:
    """Save a DataFrame to the processed data directory."""
    path = DATA_PROC / filename
    df.to_csv(path)
    get_logger().info(f"Saved processed data → {path}")


def load_raw_data(filename: str) -> pd.DataFrame:
    """Load a CSV from the raw data directory."""
    path = DATA_RAW / filename
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


# ─────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────
def safe_div(a: float, b: float, default: float = 0.0) -> float:
    """Division safe against zero."""
    return a / b if b != 0 else default


def max_drawdown(equity_curve: np.ndarray) -> float:
    """
    Compute the Maximum Drawdown of an equity curve.

    Parameters
    ----------
    equity_curve : array-like of portfolio values over time.

    Returns
    -------
    float : Max drawdown as a negative fraction (e.g. -0.12 = -12%).
    """
    equity_curve = np.asarray(equity_curve, dtype=float)
    cummax = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - cummax) / cummax
    return float(np.min(drawdowns))


def compute_roi(initial_capital: float, final_capital: float) -> float:
    """Return ROI as a percentage."""
    return (final_capital - initial_capital) / initial_capital * 100


# ─────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────
def print_section(title: str, char: str = "═", width: int = 60) -> None:
    """Print a section separator."""
    print(f"\n{char * width}")
    padding = (width - len(title) - 2) // 2
    print(f"{char * padding} {title} {char * padding}")
    print(f"{char * width}\n")
