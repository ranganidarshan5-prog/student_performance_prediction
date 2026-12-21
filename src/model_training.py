"""Leak-free ML training pipeline for regression and classification tasks.

Trains and compares:
  A. Final Score Prediction (Regression):
     Linear Regression, Decision Tree, Random Forest, Gradient Boosting
  B. Performance Level Prediction (Multi-class Classification):
     Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
  C. Pass/Fail Prediction (Binary Classification):
     Logistic Regression, Decision Tree, Random Forest, Gradient Boosting

Uses Scikit-learn Pipelines fit strictly on training data, stratified splits
for classification, class-imbalance handling, cross-validation on training
data for model selection, and Joblib persistence.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.class_weight import compute_sample_weight

# Allow running directly as `python src/model_training.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    PERFORMANCE_ORDER,
    PROJECT_ROOT,
    build_preprocessor,
    detect_data_issues,
    load_dataset,
    prepare_features_and_targets,
)
from src.database import DEFAULT_DB_PATH, log_model_runs, sync_students_from_csv
from src.evaluation import (
    compute_feature_importance_df,
    evaluate_classification,
    evaluate_regression,
)

MODELS_DIR = PROJECT_ROOT / "models"
SCORE_MODEL_PATH = MODELS_DIR / "score_model.pkl"
PERF_MODEL_PATH = MODELS_DIR / "performance_model.pkl"
RESULT_MODEL_PATH = MODELS_DIR / "result_model.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def _can_stratify(y: pd.Series) -> bool:
    counts = y.value_counts()
    return len(counts) > 1 and int(counts.min()) >= 2


def _safe_n_splits(y: pd.Series, max_splits: int = 5) -> int:
    min_count = int(y.value_counts().min())
    return max(2, min(max_splits, min_count))


def _train_regression_task(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train, cross-validate, compare, and evaluate regression models."""
    candidates: List[Tuple[str, bool, Any]] = [
        ("Linear Regression", True, LinearRegression()),
        (
            "Decision Tree Regressor",
            False,
            DecisionTreeRegressor(
                max_depth=6, min_samples_leaf=8, random_state=RANDOM_STATE
            ),
        ),
        (
            "Random Forest Regressor",
            False,
            RandomForestRegressor(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=4,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "Gradient Boosting Regressor",
            False,
            GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.85,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_predictions: Dict[str, np.ndarray] = {}

    for name, scale_num, estimator in candidates:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=scale_num)),
                ("model", estimator),
            ]
        )
        # Select based on validation CV (never training score)
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        cv_rmse = -cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
        )

        pipe.fit(X_train, y_train)
        y_pred_test = np.clip(pipe.predict(X_test), 0.0, 100.0)
        y_pred_train = np.clip(pipe.predict(X_train), 0.0, 100.0)

        test_metrics = evaluate_regression(y_test, y_pred_test)
        train_metrics = evaluate_regression(y_train, y_pred_train)

        row = {
            "model_name": name,
            "cv_r2_mean": round(float(cv_r2.mean()), 4),
            "cv_r2_std": round(float(cv_r2.std()), 4),
            "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
            "train_r2": train_metrics["r2"],
            **test_metrics,
        }
        comparison.append(row)
        fitted_pipelines[name] = pipe
        test_predictions[name] = y_pred_test

    # Choose best model using CV R2 (highest validation R2)
    comparison.sort(key=lambda r: (r["cv_r2_mean"], -r["cv_rmse_mean"]), reverse=True)
    best_name = comparison[0]["model_name"]
    best_pipe = fitted_pipelines[best_name]
    best_row = comparison[0]
    best_preds = test_predictions[best_name]

    # Permutation feature importance on held-out test data
    perm_df = compute_feature_importance_df(
        best_pipe, X_test, y_test, scoring="r2", random_state=RANDOM_STATE, n_repeats=12
    )

    # Also compute Random Forest feature importance explicitly if RF was trained
    rf_perm_df = compute_feature_importance_df(
        fitted_pipelines["Random Forest Regressor"],
        X_test,
        y_test,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_repeats=12,
    )

    info = {
        "task_type": "regression",
        "target": "final_score",
        "selection_metric": "5-fold CV R² (higher is better)",
        "best_model": best_name,
        "best_metrics": best_row,
        "model_comparison": comparison,
        "y_test": [round(float(v), 2) for v in y_test.tolist()],
        "y_pred_test": [round(float(v), 2) for v in best_preds.tolist()],
        "feature_importance": perm_df.to_dict(orient="records"),
        "rf_feature_importance": rf_perm_df.to_dict(orient="records"),
    }
    return best_pipe, info


def _train_classification_task(
    task_target: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    ordered_labels: List[str],
    class_distribution: Dict[str, int],
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train, cross-validate, compare, and evaluate classification models.

    Handles class imbalance using balanced class/sample weights and evaluates
    with both weighted and macro metrics so minority classes are visible.
    """
    candidates: List[Tuple[str, bool, bool, Any]] = [
        (
            "Logistic Regression",
            True,
            False,
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Decision Tree Classifier",
            False,
            False,
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Random Forest Classifier",
            False,
            False,
            RandomForestClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "Gradient Boosting Classifier",
            False,
            True,  # uses sample_weight during fit
            GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    present_labels = [lbl for lbl in ordered_labels if lbl in set(y_train) | set(y_test)]
    for extra_lbl in sorted(set(y_train) | set(y_test)):
        if extra_lbl not in present_labels:
            present_labels.append(extra_lbl)

    n_splits = _safe_n_splits(y_train, max_splits=5)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    comparison: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    eval_details: Dict[str, Dict[str, Any]] = {}

    for name, scale_num, needs_sample_weight, estimator in candidates:
        # Manual CV loop so sample_weight works cleanly for GradientBoostingClassifier
        cv_f1_macro: List[float] = []
        cv_f1_weighted: List[float] = []
        cv_bal_acc: List[float] = []

        for tr_idx, val_idx in cv.split(X_train, y_train):
            X_tr_fold, X_val_fold = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr_fold, y_val_fold = y_train.iloc[tr_idx], y_train.iloc[val_idx]

            fold_pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=scale_num)),
                    (
                        "model",
                        estimator.__class__(**estimator.get_params()),
                    ),
                ]
            )
            if needs_sample_weight:
                sw = compute_sample_weight("balanced", y_tr_fold)
                fold_pipe.fit(X_tr_fold, y_tr_fold, model__sample_weight=sw)
            else:
                fold_pipe.fit(X_tr_fold, y_tr_fold)

            val_preds = fold_pipe.predict(X_val_fold)
            fold_eval = evaluate_classification(y_val_fold, val_preds, labels=present_labels)
            cv_f1_macro.append(fold_eval["f1_macro"])
            cv_f1_weighted.append(fold_eval["f1_weighted"])
            cv_bal_acc.append(fold_eval["balanced_accuracy"])

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=scale_num)),
                ("model", estimator),
            ]
        )
        if needs_sample_weight:
            sw_full = compute_sample_weight("balanced", y_train)
            pipe.fit(X_train, y_train, model__sample_weight=sw_full)
        else:
            pipe.fit(X_train, y_train)

        y_pred_test = pipe.predict(X_test)
        y_pred_train = pipe.predict(X_train)

        test_eval = evaluate_classification(y_test, y_pred_test, labels=present_labels)
        train_eval = evaluate_classification(y_train, y_pred_train, labels=present_labels)

        # Combine CV F1 macro & weighted in reporting; select on CV balanced_accuracy / f1_weighted
        # For heavily imbalanced targets (minority <= 20), F1 macro avoids trivially favoring majority class.
        row = {
            "model_name": name,
            "cv_f1_macro": round(float(np.mean(cv_f1_macro)), 4),
            "cv_f1_weighted": round(float(np.mean(cv_f1_weighted)), 4),
            "cv_balanced_accuracy": round(float(np.mean(cv_bal_acc)), 4),
            "train_accuracy": train_eval["accuracy"],
            "accuracy": test_eval["accuracy"],
            "balanced_accuracy": test_eval["balanced_accuracy"],
            "precision_weighted": test_eval["precision_weighted"],
            "recall_weighted": test_eval["recall_weighted"],
            "f1_weighted": test_eval["f1_weighted"],
            "precision_macro": test_eval["precision_macro"],
            "recall_macro": test_eval["recall_macro"],
            "f1_macro": test_eval["f1_macro"],
        }
        comparison.append(row)
        fitted_pipelines[name] = pipe
        eval_details[name] = test_eval

    # Select best model based on validation CV F1-weighted + balanced accuracy trade-off
    # Using CV macro-F1 (primary) rewards minority class detection under severe imbalance.
    comparison.sort(
        key=lambda r: (r["cv_f1_macro"], r["cv_balanced_accuracy"], r["cv_f1_weighted"]),
        reverse=True,
    )
    best_name = comparison[0]["model_name"]
    best_pipe = fitted_pipelines[best_name]
    best_row = comparison[0]
    best_eval = eval_details[best_name]

    perm_df = compute_feature_importance_df(
        best_pipe,
        X_test,
        y_test,
        scoring="f1_weighted",
        random_state=RANDOM_STATE,
        n_repeats=10,
    )

    info = {
        "task_type": "classification",
        "target": task_target,
        "cv_folds": n_splits,
        "selection_metric": f"{n_splits}-fold Stratified CV Macro F1 (imbalance-aware)",
        "class_imbalance_handling": "Balanced class weights / balanced sample weights",
        "class_distribution_full": class_distribution,
        "class_distribution_train": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "class_distribution_test": {str(k): int(v) for k, v in y_test.value_counts().items()},
        "best_model": best_name,
        "best_metrics": best_row,
        "model_comparison": comparison,
        "labels": best_eval["labels"],
        "confusion_matrix": best_eval["confusion_matrix"],
        "classification_report": best_eval["classification_report"],
        "feature_importance": perm_df.to_dict(orient="records"),
    }
    return best_pipe, info


def train_all_models(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    sync_db: bool = True,
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Run the full ML training workflow, save models and metadata, and return summary."""
    df_raw = load_dataset(dataset_path)
    issues = detect_data_issues(df_raw)
    X, y_score, y_level, y_result = prepare_features_and_targets(df_raw)

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Regression split (using fixed random_state)
    X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(
        X, y_score, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    score_pipe, score_info = _train_regression_task(X_tr_r, X_te_r, y_tr_r, y_te_r)

    # 2. Performance Level stratified split
    strat_level = y_level if _can_stratify(y_level) else None
    X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
        X, y_level, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat_level
    )
    level_dist = {str(k): int(v) for k, v in y_level.value_counts().items()}
    perf_pipe, perf_info = _train_classification_task(
        task_target="performance_level",
        X_train=X_tr_l,
        X_test=X_te_l,
        y_train=y_tr_l,
        y_test=y_te_l,
        ordered_labels=PERFORMANCE_ORDER,
        class_distribution=level_dist,
    )

    # 3. Pass/Fail stratified split
    strat_res = y_result if _can_stratify(y_result) else None
    X_tr_p, X_te_p, y_tr_p, y_te_p = train_test_split(
        X, y_result, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat_res
    )
    result_dist = {str(k): int(v) for k, v in y_result.value_counts().items()}
    res_pipe, res_info = _train_classification_task(
        task_target="result",
        X_train=X_tr_p,
        X_test=X_te_p,
        y_train=y_tr_p,
        y_test=y_te_p,
        ordered_labels=["Pass", "Fail"],
        class_distribution=result_dist,
    )

    # Save trained pipelines with Joblib
    joblib.dump(score_pipe, models_dir / "score_model.pkl")
    joblib.dump(perf_pipe, models_dir / "performance_model.pkl")
    joblib.dump(res_pipe, models_dir / "result_model.pkl")

    metadata: Dict[str, Any] = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "random_state": RANDOM_STATE,
        "test_size": int(len(X_te_r)),
        "train_size": int(len(X_tr_r)),
        "test_fraction": TEST_SIZE,
        "dataset_rows": int(len(X)),
        "dataset_source": str(Path(dataset_path).name),
        "feature_columns": FEATURE_COLUMNS,
        "excluded_columns": ["student_id", "final_score", "performance_level", "result"],
        "data_quality": issues,
        "tasks": {
            "score_regression": score_info,
            "performance_classification": perf_info,
            "result_classification": res_info,
        },
    }

    (models_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if sync_db:
        sync_students_from_csv(dataset_path, db_path)
        log_model_runs(metadata, db_path)

    return metadata


if __name__ == "__main__":
    print("Training Student Performance Prediction models...")
    meta = train_all_models()
    print(f"Dataset rows: {meta['dataset_rows']} | Train: {meta['train_size']} | Test: {meta['test_size']}")
    reg = meta["tasks"]["score_regression"]
    print(f"\n[Regression - final_score] Best: {reg['best_model']}")
    for r in reg["model_comparison"]:
        print(f"  {r['model_name']:30s} | CV R2={r['cv_r2_mean']:.4f} | Test R2={r['r2']:.4f} | RMSE={r['rmse']:.4f} | MAE={r['mae']:.4f}")
    perf = meta["tasks"]["performance_classification"]
    print(f"\n[Classification - performance_level] Best: {perf['best_model']}")
    for r in perf["model_comparison"]:
        print(f"  {r['model_name']:30s} | CV F1(M)={r['cv_f1_macro']:.4f} | Acc={r['accuracy']:.4f} | BalAcc={r['balanced_accuracy']:.4f} | F1(W)={r['f1_weighted']:.4f} | F1(M)={r['f1_macro']:.4f}")
    res = meta["tasks"]["result_classification"]
    print(f"\n[Classification - result] Best: {res['best_model']}")
    for r in res["model_comparison"]:
        print(f"  {r['model_name']:30s} | CV F1(M)={r['cv_f1_macro']:.4f} | Acc={r['accuracy']:.4f} | BalAcc={r['balanced_accuracy']:.4f} | F1(W)={r['f1_weighted']:.4f} | F1(M)={r['f1_macro']:.4f}")
    print("\nSaved models to:", MODELS_DIR)
