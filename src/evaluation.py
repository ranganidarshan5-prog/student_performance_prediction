"""Model evaluation utilities for regression and classification tasks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def evaluate_regression(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute standard regression metrics: MAE, MSE, RMSE, R2."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def evaluate_classification(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute classification metrics, confusion matrix, and classification report."""
    y_true_arr = np.asarray(y_true, dtype=str)
    y_pred_arr = np.asarray(y_pred, dtype=str)

    if labels is None:
        labels = sorted(list(set(y_true_arr.tolist()) | set(y_pred_arr.tolist())))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    prec_w = float(precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    prec_m = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    rec_m = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_m = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()
    report = classification_report(
        y_true_arr, y_pred_arr, labels=labels, output_dict=True, zero_division=0
    )

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision_weighted": round(prec_w, 4),
        "recall_weighted": round(rec_w, 4),
        "f1_weighted": round(f1_w, 4),
        "precision_macro": round(prec_m, 4),
        "recall_macro": round(rec_m, 4),
        "f1_macro": round(f1_m, 4),
        "labels": labels,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def compute_feature_importance_df(
    pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    scoring: str = "r2",
    random_state: int = 42,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Compute permutation feature importance on the original input feature columns.

    Permutation importance works cleanly for any Scikit-learn Pipeline and avoids
    fragmenting categorical variables across one-hot columns. Note: importance
    indicates statistical model associations, NOT proof of causation.
    """
    result = permutation_importance(
        pipeline,
        X_eval,
        y_eval,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": list(X_eval.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    return importance_df.reset_index(drop=True)
