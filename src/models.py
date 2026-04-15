"""
src/models.py
Xây dựng, huấn luyện và tối ưu các mô hình ML.

Tasks covered:
  2.4 – TimeSeriesSplit (80/20, không shuffle)
  3.1 – Baseline: Logistic Regression
  3.2 – SVM Classifier (RBF & Linear kernel)
  3.3 – Random Forest (100-500 cây)
  3.5 – Tối ưu siêu tham số với GridSearchCV / Optuna
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import time
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.utils import MODELS_DIR, get_logger
from src.feature_engineering import FEATURE_COLS, TARGET_COL, prepare_features, load_processed_data

logger = get_logger("models")


# ──────────────────────────────────────────────────────────────
# 1. Train / Test Split (Time-Series Safe)
# ──────────────────────────────────────────────────────────────
def time_series_train_test_split(
    df: pd.DataFrame,
    test_ratio: float = 0.20,
) -> tuple:
    """
    Phân chia dữ liệu theo thứ tự thời gian (không shuffle).
    80% → Train,  20% → Test.

    Returns
    -------
    X_train, X_test, y_train, y_test, df_train, df_test
    """
    X, y = prepare_features(df)
    split_idx = int(len(X) * (1 - test_ratio))

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    df_train        = df.loc[X_train.index]
    df_test         = df.loc[X_test.index]

    logger.info(f"Time-series split:")
    logger.info(f"  Train: {len(X_train)} rows  "
                f"[{X_train.index[0].date()} → {X_train.index[-1].date()}]")
    logger.info(f"  Test : {len(X_test)} rows  "
                f"[{X_test.index[0].date()} → {X_test.index[-1].date()}]")
    return X_train, X_test, y_train, y_test, df_train, df_test


# ──────────────────────────────────────────────────────────────
# 2. Baseline – Logistic Regression (Task 3.1)
# ──────────────────────────────────────────────────────────────
def train_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save: bool = True,
) -> dict:
    """
    Huấn luyện Logistic Regression để làm baseline.
    Dùng StandardScaler vì LR nhạy với scale.
    """
    logger.info("─" * 50)
    logger.info("Training Baseline: Logistic Regression")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, random_state=42)),
    ])

    t0 = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred  = pipeline.predict(X_test)
    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred, average="weighted")
    report  = classification_report(y_test, y_pred, output_dict=True)

    logger.info(f"  Accuracy : {acc:.4f}")
    logger.info(f"  F1-Score : {f1:.4f}")
    logger.info(f"  Train time: {train_time:.2f}s")

    if save:
        path = MODELS_DIR / "baseline_lr.joblib"
        joblib.dump(pipeline, path)
        logger.info(f"  Saved → {path}")

    return {
        "model_name":  "Logistic Regression (Baseline)",
        "model":       pipeline,
        "accuracy":    acc,
        "f1_score":    f1,
        "report":      report,
        "train_time":  train_time,
        "y_pred":      y_pred,
    }


# ──────────────────────────────────────────────────────────────
# 3. SVM Classifier (Task 3.2)
# ──────────────────────────────────────────────────────────────
def train_svm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str = "scale",
    save: bool = True,
) -> dict:
    """
    Huấn luyện SVM Classifier.
    StandardScaler bắt buộc để SVM hoạt động tốt.

    Parameters
    ----------
    kernel : 'rbf' | 'linear'
    C      : Regularisation parameter
    gamma  : Kernel coefficient ('scale' | 'auto' | float)
    """
    logger.info("─" * 50)
    logger.info(f"Training SVM  [kernel={kernel}, C={C}, gamma={gamma}]")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    SVC(kernel=kernel, C=C, gamma=gamma,
                       probability=True, random_state=42)),
    ])

    t0 = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred  = pipeline.predict(X_test)
    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred, average="weighted")
    report  = classification_report(y_test, y_pred, output_dict=True)

    logger.info(f"  Accuracy : {acc:.4f}")
    logger.info(f"  F1-Score : {f1:.4f}")
    logger.info(f"  Train time: {train_time:.2f}s")

    if save:
        fname = f"svm_{kernel}.joblib"
        path  = MODELS_DIR / fname
        joblib.dump(pipeline, path)
        logger.info(f"  Saved → {path}")

    return {
        "model_name":  f"SVM (kernel={kernel})",
        "model":       pipeline,
        "accuracy":    acc,
        "f1_score":    f1,
        "report":      report,
        "train_time":  train_time,
        "y_pred":      y_pred,
        "kernel":      kernel,
    }


# ──────────────────────────────────────────────────────────────
# 4. Random Forest (Task 3.3)
# ──────────────────────────────────────────────────────────────
def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_estimators: int = 300,
    max_depth: int | None = None,
    save: bool = True,
) -> dict:
    """
    Huấn luyện Random Forest Classifier.
    Không cần StandardScaler (tree-based models scale-invariant).
    Xuất Feature Importance.

    Parameters
    ----------
    n_estimators : Số lượng cây (100-500)
    max_depth    : Độ sâu tối đa (None = không giới hạn)
    """
    logger.info("─" * 50)
    logger.info(f"Training Random Forest  [n_estimators={n_estimators}, max_depth={max_depth}]")

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    )

    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred  = clf.predict(X_test)
    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred, average="weighted")
    report  = classification_report(y_test, y_pred, output_dict=True)

    # Feature importance
    importances = pd.Series(
        clf.feature_importances_,
        index=X_train.columns,
    ).sort_values(ascending=False)

    logger.info(f"  Accuracy : {acc:.4f}")
    logger.info(f"  F1-Score : {f1:.4f}")
    logger.info(f"  Train time: {train_time:.2f}s")
    logger.info(f"  Top-5 features:\n{importances.head(5).to_string()}")

    if save:
        path = MODELS_DIR / "random_forest.joblib"
        joblib.dump(clf, path)
        logger.info(f"  Saved → {path}")

    return {
        "model_name":    "Random Forest",
        "model":         clf,
        "accuracy":      acc,
        "f1_score":      f1,
        "report":        report,
        "train_time":    train_time,
        "y_pred":        y_pred,
        "feature_importances": importances,
    }


# ──────────────────────────────────────────────────────────────
# 5. Hyperparameter Optimisation (Task 3.5)
# ──────────────────────────────────────────────────────────────
def optimize_svm_grid(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> dict:
    """
    GridSearchCV cho SVM trên tập train sử dụng TimeSeriesSplit.
    Trả về best params và best score.
    """
    logger.info("─" * 50)
    logger.info("GridSearchCV: SVM Hyperparameter Optimisation")

    param_grid = {
        "clf__C":      [0.1, 1.0, 10.0, 100.0],
        "clf__gamma":  ["scale", "auto", 0.001, 0.01],
        "clf__kernel": ["rbf", "linear"],
    }
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    SVC(probability=True, random_state=42)),
    ])
    tscv = TimeSeriesSplit(n_splits=n_splits)

    grid = GridSearchCV(
        pipe, param_grid,
        cv=tscv, scoring="f1_weighted",
        n_jobs=-1, verbose=1,
    )
    grid.fit(X_train, y_train)

    logger.info(f"  Best params : {grid.best_params_}")
    logger.info(f"  Best CV F1  : {grid.best_score_:.4f}")

    # Save best model
    path = MODELS_DIR / "svm_optimised.joblib"
    joblib.dump(grid.best_estimator_, path)
    logger.info(f"  Saved → {path}")

    return {
        "best_params": grid.best_params_,
        "best_score":  grid.best_score_,
        "best_model":  grid.best_estimator_,
        "cv_results":  pd.DataFrame(grid.cv_results_),
    }


def optimize_rf_grid(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> dict:
    """
    GridSearchCV cho Random Forest trên tập train sử dụng TimeSeriesSplit.
    """
    logger.info("─" * 50)
    logger.info("GridSearchCV: Random Forest Hyperparameter Optimisation")

    param_grid = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth":    [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
    }
    clf  = RandomForestClassifier(n_jobs=-1, random_state=42, class_weight="balanced")
    tscv = TimeSeriesSplit(n_splits=n_splits)

    grid = GridSearchCV(
        clf, param_grid,
        cv=tscv, scoring="f1_weighted",
        n_jobs=-1, verbose=1,
    )
    grid.fit(X_train, y_train)

    logger.info(f"  Best params : {grid.best_params_}")
    logger.info(f"  Best CV F1  : {grid.best_score_:.4f}")

    path = MODELS_DIR / "rf_optimised.joblib"
    joblib.dump(grid.best_estimator_, path)
    logger.info(f"  Saved → {path}")

    return {
        "best_params": grid.best_params_,
        "best_score":  grid.best_score_,
        "best_model":  grid.best_estimator_,
        "cv_results":  pd.DataFrame(grid.cv_results_),
    }


# ──────────────────────────────────────────────────────────────
# 6. Load saved model
# ──────────────────────────────────────────────────────────────
def load_model(model_name: str):
    """
    Load a saved model from the models directory.
    model_name: 'baseline_lr' | 'svm_rbf' | 'svm_linear' |
                'random_forest' | 'svm_optimised' | 'rf_optimised'
    """
    path = MODELS_DIR / f"{model_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    model = joblib.load(path)
    logger.info(f"Loaded model from {path}")
    return model


# ──────────────────────────────────────────────────────────────
# 7. Convenience: train all models
# ──────────────────────────────────────────────────────────────
def train_all_models(df: pd.DataFrame) -> dict:
    """
    Huấn luyện Baseline + SVM(rbf) + SVM(linear) + Random Forest.
    Trả về dict với kết quả của từng mô hình.
    """
    X_train, X_test, y_train, y_test, df_train, df_test = \
        time_series_train_test_split(df)

    results = {}
    results["baseline"] = train_baseline(X_train, y_train, X_test, y_test)
    results["svm_rbf"]  = train_svm(X_train, y_train, X_test, y_test, kernel="rbf")
    results["svm_lin"]  = train_svm(X_train, y_train, X_test, y_test, kernel="linear")
    results["rf"]       = train_random_forest(X_train, y_train, X_test, y_test)

    # Summary table
    logger.info("\n" + "=" * 60)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("=" * 60)
    for k, v in results.items():
        logger.info(f"  {v['model_name']:<35} "
                    f"Acc={v['accuracy']:.4f}  F1={v['f1_score']:.4f}  "
                    f"Time={v['train_time']:.1f}s")

    return {
        "results":  results,
        "X_train":  X_train,
        "X_test":   X_test,
        "y_train":  y_train,
        "y_test":   y_test,
        "df_train": df_train,
        "df_test":  df_test,
    }


if __name__ == "__main__":
    from src.utils import load_processed_data
    df = load_processed_data("gold_features.csv")
    out = train_all_models(df)
