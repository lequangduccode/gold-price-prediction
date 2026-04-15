"""
src/evaluation.py
Đánh giá mô hình, giải thích XAI với SHAP, và mô phỏng backtesting.

Tasks covered:
  4.1 – Metrics: Precision, Recall, F1, Confusion Matrix
  4.2 – SHAP: summary_plot cho RF & SVM
  4.3 – Backtesting với vốn €8,475.08, tính ROI & Max Drawdown
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import shap
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
)

from src.utils import get_logger, max_drawdown, compute_roi, ROOT_DIR

logger = get_logger("evaluation")

FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────
# 1. Performance Metrics (Task 4.1)
# ──────────────────────────────────────────────────────────────
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    y_prob: np.ndarray | None = None,
) -> dict:
    """
    Tính toán đầy đủ các chỉ số hiệu suất phân loại.

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, auc_roc, report
    """
    acc       = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc_roc   = roc_auc_score(y_true, y_prob) if y_prob is not None else None
    report    = classification_report(y_true, y_pred, output_dict=True)

    logger.info(f"\n{'─'*50}")
    logger.info(f"Metrics: {model_name}")
    logger.info(f"  Accuracy  : {acc:.4f}")
    logger.info(f"  Precision : {precision:.4f}")
    logger.info(f"  Recall    : {recall:.4f}")
    logger.info(f"  F1-Score  : {f1:.4f}")
    if auc_roc is not None:
        logger.info(f"  AUC-ROC   : {auc_roc:.4f}")

    return {
        "model_name": model_name,
        "accuracy":   acc,
        "precision":  precision,
        "recall":     recall,
        "f1_score":   f1,
        "auc_roc":    auc_roc,
        "report":     report,
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save: bool = True,
) -> plt.Figure:
    """Vẽ Confusion Matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["DOWN (0)", "UP (1)"],
        yticklabels=["DOWN (0)", "UP (1)"],
        ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fp = FIGURES_DIR / f"cm_{model_name.replace(' ', '_').lower()}.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved confusion matrix → {fp}")
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    save: bool = True,
) -> plt.Figure:
    """Vẽ ROC Curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#4f86c6", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#4f86c6")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title(f"ROC Curve – {model_name}", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        fp = FIGURES_DIR / f"roc_{model_name.replace(' ', '_').lower()}.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
    return fig


# ──────────────────────────────────────────────────────────────
# 2. SHAP Analysis (Task 4.2)
# ──────────────────────────────────────────────────────────────
def shap_analysis_rf(
    model,
    X_test: pd.DataFrame,
    max_display: int = 15,
    save: bool = True,
) -> dict:
    """
    SHAP analysis cho Random Forest.
    Sử dụng TreeExplainer (rất nhanh với tree models).

    Returns
    -------
    dict with shap_values and explainer
    """
    logger.info("Computing SHAP values for Random Forest...")

    # Nếu model là Pipeline, lấy RF bên trong
    if hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf", model)
    else:
        clf = model

    explainer   = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test)

    # For binary classification, shap_values has shape (2, n_samples, n_features)
    # or (n_samples, n_features) depending on version
    if isinstance(shap_values, list):
        sv_for_plot = shap_values[1]  # Class 1 (UP)
    else:
        sv_for_plot = shap_values

    # Summary plot (beeswarm)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        sv_for_plot, X_test,
        max_display=max_display,
        show=False, plot_type="dot",
    )
    plt.title("SHAP Feature Importance – Random Forest\n(Impact on UP prediction)",
              fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    if save:
        fp = FIGURES_DIR / "shap_rf_summary.png"
        plt.savefig(fp, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved SHAP summary → {fp}")
    plt.close()

    # Bar plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        sv_for_plot, X_test,
        max_display=max_display,
        show=False, plot_type="bar",
    )
    plt.title("SHAP Mean |Value| – Random Forest", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        fp2 = FIGURES_DIR / "shap_rf_bar.png"
        plt.savefig(fp2, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved SHAP bar chart → {fp2}")
    plt.close()

    return {
        "explainer":   explainer,
        "shap_values": sv_for_plot,
        "X_test":      X_test,
    }


def shap_analysis_svm(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    n_background: int = 100,
    max_display: int = 15,
    save: bool = True,
) -> dict:
    """
    SHAP analysis cho SVM sử dụng KernelExplainer (model-agnostic).
    Chậm hơn TreeExplainer – dùng subset của training data làm background.
    """
    logger.info("Computing SHAP values for SVM (KernelExplainer)...")
    logger.info(f"  (Using {n_background} background samples – may take a minute)")

    # Sample background
    bg_data = shap.sample(X_train, n_background, random_state=42)

    if hasattr(model, "predict_proba"):
        predict_fn = lambda x: model.predict_proba(x)[:, 1]
    else:
        predict_fn = lambda x: model.predict(x)

    explainer   = shap.KernelExplainer(predict_fn, bg_data)
    shap_values = explainer.shap_values(X_test.iloc[:200], silent=True)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_test.iloc[:200], show=False, max_display=max_display)
    plt.title("SHAP Feature Importance – SVM", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        fp = FIGURES_DIR / "shap_svm_summary.png"
        plt.savefig(fp, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved SHAP summary → {fp}")
    plt.close()

    return {
        "explainer":   explainer,
        "shap_values": shap_values,
        "X_test":      X_test.iloc[:200],
    }


# ──────────────────────────────────────────────────────────────
# 3. Backtesting (Task 4.3)
# ──────────────────────────────────────────────────────────────
def backtest_strategy(
    df_test: pd.DataFrame,
    y_pred: np.ndarray,
    initial_capital: float = 8475.08,
    commission: float      = 0.001,   # 0.1% per trade
    verbose: bool          = True,
) -> dict:
    """
    Mô phỏng chiến lược giao dịch dựa trên tín hiệu từ mô hình.

    Logic:
      - Nếu dự đoán = 1 (UP), mua vào đầu ngày kế tiếp
      - Nếu dự đoán = 0 (DOWN), giữ tiền mặt
      - Không mua/bán ngắn (no short selling)
      - Tính phí giao dịch (commission) mỗi lần mua/bán

    Parameters
    ----------
    df_test          : DataFrame của tập test (phải có cột 'Close')
    y_pred           : Nhãn dự đoán (0 hoặc 1)
    initial_capital  : Vốn ban đầu (€8,475.08 theo đề bài)
    commission       : Phí giao dịch (fraction)

    Returns
    -------
    dict: equity_curve, roi, max_drawdown, n_trades, buy_and_hold_roi
    """
    df_bt = df_test.copy().reset_index()
    df_bt["Signal"] = y_pred

    capital      = initial_capital
    position     = 0.0      # số lượng vàng đang nắm giữ
    equity_curve = [capital]
    n_trades     = 0
    in_position  = False

    for i in range(len(df_bt) - 1):
        close      = float(df_bt.loc[i, "Close"])
        signal     = int(df_bt.loc[i, "Signal"])
        next_close = float(df_bt.loc[i + 1, "Close"])

        if signal == 1 and not in_position:
            # Mua vào
            units       = (capital * (1 - commission)) / close
            position    = units
            capital     = 0.0
            in_position = True
            n_trades   += 1

        elif signal == 0 and in_position:
            # Bán ra
            capital     = position * close * (1 - commission)
            position    = 0.0
            in_position = False
            n_trades   += 1

        # Portfolio value tại cuối ngày i+1
        if in_position:
            portfolio_val = position * next_close
        else:
            portfolio_val = capital

        equity_curve.append(portfolio_val)

    # Đóng vị thế cuối cùng
    last_close = float(df_bt.iloc[-1]["Close"])
    if in_position:
        capital   = position * last_close * (1 - commission)
        n_trades += 1

    final_capital = capital if not in_position else position * last_close
    roi           = compute_roi(initial_capital, final_capital)
    mdd           = max_drawdown(np.array(equity_curve))

    # Buy & Hold benchmark
    bh_final  = initial_capital * (float(df_bt.iloc[-1]["Close"]) / float(df_bt.iloc[0]["Close"]))
    bh_roi    = compute_roi(initial_capital, bh_final)

    if verbose:
        logger.info(f"\n{'═'*50}")
        logger.info("Backtesting Results")
        logger.info(f"{'═'*50}")
        logger.info(f"  Initial Capital   : €{initial_capital:,.2f}")
        logger.info(f"  Final Capital     : €{final_capital:,.2f}")
        logger.info(f"  ROI (Strategy)    : {roi:+.2f}%")
        logger.info(f"  ROI (Buy & Hold)  : {bh_roi:+.2f}%")
        logger.info(f"  Max Drawdown      : {mdd*100:.2f}%")
        logger.info(f"  Number of Trades  : {n_trades}")
        logger.info(f"{'─'*50}")

    return {
        "initial_capital": initial_capital,
        "final_capital":   final_capital,
        "roi":             roi,
        "buy_hold_roi":    bh_roi,
        "max_drawdown":    mdd,
        "n_trades":        n_trades,
        "equity_curve":    equity_curve,
    }


def plot_equity_curve(
    bt_result: dict,
    df_test: pd.DataFrame,
    model_name: str = "Model",
    save: bool = True,
) -> plt.Figure:
    """Vẽ Equity Curve so sánh với Buy & Hold."""
    equity     = np.array(bt_result["equity_curve"])
    initial    = bt_result["initial_capital"]
    dates      = df_test.index

    # Buy & Hold equity
    close_prices = df_test["Close"].values
    bh_equity    = initial * (close_prices / close_prices[0])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9),
                                    gridspec_kw={"height_ratios": [3, 1]})

    # --- Top: Equity curve ---
    color_strategy = "#00c9a7"
    color_bh       = "#f6737a"

    ax1.plot(dates[:len(equity)], equity, color=color_strategy,
             lw=2, label=f"Strategy ({model_name})")
    ax1.plot(dates[:len(bh_equity)], bh_equity, color=color_bh,
             lw=1.5, linestyle="--", label="Buy & Hold")
    ax1.fill_between(dates[:len(equity)], initial, equity,
                     where=(equity >= initial), alpha=0.15, color=color_strategy)
    ax1.fill_between(dates[:len(equity)], initial, equity,
                     where=(equity < initial),  alpha=0.15, color="red")
    ax1.axhline(initial, color="gray", lw=0.8, linestyle=":")
    ax1.set_ylabel("Portfolio Value (€)", fontsize=12)
    ax1.set_title(f"Equity Curve – {model_name}\n"
                  f"ROI: {bt_result['roi']:+.2f}%  |  "
                  f"Max Drawdown: {bt_result['max_drawdown']*100:.2f}%  |  "
                  f"Trades: {bt_result['n_trades']}",
                  fontsize=13, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)

    # --- Bottom: Drawdown ---
    running_max = np.maximum.accumulate(equity)
    drawdown    = (equity - running_max) / running_max * 100
    ax2.fill_between(dates[:len(drawdown)], 0, drawdown,
                     color="red", alpha=0.4, label="Drawdown")
    ax2.set_ylabel("Drawdown (%)", fontsize=11)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    if save:
        fp = FIGURES_DIR / f"equity_{model_name.replace(' ', '_').lower()}.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved equity curve → {fp}")
    return fig


def compare_models_table(results_list: list[dict]) -> pd.DataFrame:
    """
    Tạo bảng so sánh tất cả mô hình.

    Parameters
    ----------
    results_list : list of dicts from compute_metrics()

    Returns
    -------
    pd.DataFrame
    """
    rows = []
    for r in results_list:
        rows.append({
            "Model":     r["model_name"],
            "Accuracy":  f"{r['accuracy']:.4f}",
            "Precision": f"{r['precision']:.4f}",
            "Recall":    f"{r['recall']:.4f}",
            "F1-Score":  f"{r['f1_score']:.4f}",
            "AUC-ROC":   f"{r['auc_roc']:.4f}" if r.get("auc_roc") else "N/A",
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Evaluation module loaded. Use functions individually or via notebooks.")
