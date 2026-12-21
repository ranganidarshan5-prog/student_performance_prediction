"""Data loading, validation, cleaning, and Scikit-learn preprocessing pipelines."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Canonical schema matching the uploaded dataset
ID_COLUMN = "student_id"
TARGET_SCORE = "final_score"
TARGET_LEVEL = "performance_level"
TARGET_RESULT = "result"

NUMERIC_FEATURES: List[str] = [
    "age",
    "class_grade",
    "study_hours_per_day",
    "attendance_percentage",
    "previous_exam_score",
    "assignment_completion_percentage",
    "class_participation_score_1_to_10",
    "revision_days_per_week",
    "sleep_hours_per_day",
    "extracurricular_hours_per_week",
]

CATEGORICAL_FEATURES: List[str] = [
    "subject_stream",
    "internet_access",
    "extra_tuition",
]

FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMNS: List[str] = [TARGET_SCORE, TARGET_LEVEL, TARGET_RESULT]
REQUIRED_COLUMNS: List[str] = [ID_COLUMN] + FEATURE_COLUMNS + TARGET_COLUMNS

PERFORMANCE_ORDER: List[str] = [
    "At Risk",
    "Needs Improvement",
    "Average",
    "Good",
    "Excellent",
]

PERFORMANCE_DISPLAY_ORDER: List[str] = [
    "Excellent",
    "Good",
    "Average",
    "Needs Improvement",
    "At Risk",
]

NUMERIC_RANGES: Dict[str, Tuple[float, float]] = {
    "age": (10.0, 25.0),
    "class_grade": (1.0, 12.0),
    "study_hours_per_day": (0.0, 16.0),
    "attendance_percentage": (0.0, 100.0),
    "previous_exam_score": (0.0, 100.0),
    "assignment_completion_percentage": (0.0, 100.0),
    "class_participation_score_1_to_10": (1.0, 10.0),
    "revision_days_per_week": (0.0, 7.0),
    "sleep_hours_per_day": (0.0, 16.0),
    "extracurricular_hours_per_week": (0.0, 40.0),
    "final_score": (0.0, 100.0),
}

DEFAULT_STREAM_OPTIONS = ["Science", "Commerce", "Arts", "General"]
DEFAULT_BINARY_OPTIONS = ["Yes", "No"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "student_dataset.csv"


def load_dataset(source: Union[str, Path, bytes, BytesIO, StringIO]) -> pd.DataFrame:
    """Load the student CSV dataset from a file path, raw bytes, or file-like object."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        df = pd.read_csv(path)
    elif isinstance(source, bytes):
        df = pd.read_csv(BytesIO(source))
    else:
        df = pd.read_csv(source)

    # Trim whitespace from column names and string values safely
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

    return df


def validate_schema(df: pd.DataFrame, require_targets: bool = True) -> List[str]:
    """Return a list of missing required columns (empty if valid)."""
    expected = REQUIRED_COLUMNS if require_targets else [ID_COLUMN] + FEATURE_COLUMNS
    return [c for c in expected if c not in df.columns]


def detect_data_issues(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect dataset quality without altering the original dataframe."""
    missing_cols = validate_schema(df, require_targets=True)
    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    total_missing = int(df.isna().sum().sum())
    exact_duplicates = int(df.duplicated().sum())
    duplicate_ids = (
        int(df[ID_COLUMN].duplicated().sum()) if ID_COLUMN in df.columns else 0
    )

    out_of_range: Dict[str, int] = {}
    for col, (lo, hi) in NUMERIC_RANGES.items():
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            invalid_cnt = int(((series < lo) | (series > hi)).sum())
            if invalid_cnt > 0:
                out_of_range[col] = invalid_cnt

    return {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "missing_schema_columns": missing_cols,
        "missing_values_by_column": missing_by_col,
        "total_missing_values": total_missing,
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_student_ids": duplicate_ids,
        "out_of_range_counts": out_of_range,
    }


def clean_dataset(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Return a cleaned copy of the dataset suitable for analytics and EDA.

    Note: Does NOT leak target statistics into ML training. For ML modeling,
    always use ``build_preprocessor`` inside a Scikit-learn ``Pipeline`` fit
    strictly on ``X_train``.
    """
    cleaned = df.copy()
    missing_cols = validate_schema(cleaned, require_targets=True)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().copy()
        cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN], keep="first").copy()

    # Coerce numeric columns and clip valid domain ranges
    for col in NUMERIC_FEATURES + [TARGET_SCORE]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        lo, hi = NUMERIC_RANGES[col]
        cleaned[col] = cleaned[col].clip(lower=lo, upper=hi)

    # For display/EDA copy only, fill missing predictor values cleanly
    for col in NUMERIC_FEATURES:
        if cleaned[col].isna().any():
            median_val = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_val if not np.isnan(median_val) else 0.0)

    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].astype("object")
        if cleaned[col].isna().any():
            mode_vals = cleaned[col].mode(dropna=True)
            fill_val = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_val)
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Drop rows without valid targets (never fabricate targets)
    cleaned = cleaned.dropna(subset=TARGET_COLUMNS).copy()
    for col in [TARGET_LEVEL, TARGET_RESULT]:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned["age"] = cleaned["age"].round().astype(int)
    cleaned["class_grade"] = cleaned["class_grade"].round().astype(int)
    cleaned["revision_days_per_week"] = cleaned["revision_days_per_week"].round().astype(int)
    cleaned["class_participation_score_1_to_10"] = (
        cleaned["class_participation_score_1_to_10"].round().astype(int)
    )
    cleaned["assignment_completion_percentage"] = (
        cleaned["assignment_completion_percentage"].round(1)
    )
    cleaned = cleaned.reset_index(drop=True)
    return cleaned


def prepare_features_and_targets(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Extract leakage-free feature matrix X and the three target vectors.

    Explicitly excludes ``student_id``, ``final_score``, ``performance_level``,
    and ``result`` from ``X``. Keeps missing feature values intact so the
    Scikit-learn Pipeline imputes them strictly on training data.
    """
    missing_cols = validate_schema(df, require_targets=True)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    work = df.drop_duplicates().copy()
    work = work.drop_duplicates(subset=[ID_COLUMN], keep="first").copy()

    for col in NUMERIC_FEATURES + [TARGET_SCORE]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
        lo, hi = NUMERIC_RANGES[col]
        work[col] = work[col].clip(lower=lo, upper=hi)

    for col in CATEGORICAL_FEATURES:
        work[col] = work[col].where(work[col].notna(), np.nan)
        work[col] = work[col].apply(lambda v: str(v).strip() if pd.notna(v) else np.nan)

    # Drop only rows where any target is missing
    work = work.dropna(subset=TARGET_COLUMNS).copy().reset_index(drop=True)

    X = work[FEATURE_COLUMNS].copy()
    y_score = work[TARGET_SCORE].astype(float).copy()
    y_level = work[TARGET_LEVEL].astype(str).str.strip().copy()
    y_result = work[TARGET_RESULT].astype(str).str.strip().copy()

    # Safety assertion against leakage
    forbidden = {ID_COLUMN, TARGET_SCORE, TARGET_LEVEL, TARGET_RESULT}
    assert forbidden.isdisjoint(set(X.columns)), "Data leakage detected in feature matrix!"

    return X, y_score, y_level, y_result


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create a leak-free Scikit-learn ColumnTransformer.

    - Numeric features: median imputation (+ StandardScaler when requested).
    - Categorical features: most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    numeric_steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(steps=categorical_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def validate_student_input(student_data: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate a single student's prediction input dictionary.

    Returns ``(is_valid, error_messages, normalized_data)``.
    """
    errors: List[str] = []
    normalized: Dict[str, Any] = {}

    for col in NUMERIC_FEATURES:
        if col not in student_data or student_data[col] is None or student_data[col] == "":
            errors.append(f"Missing required field: {col}")
            continue
        try:
            val = float(student_data[col])
        except (TypeError, ValueError):
            errors.append(f"Invalid numeric value for {col}: {student_data[col]!r}")
            continue
        if np.isnan(val) or np.isinf(val):
            errors.append(f"Value for {col} must be a finite number.")
            continue
        lo, hi = NUMERIC_RANGES[col]
        if val < lo or val > hi:
            errors.append(f"{col} must be between {lo:g} and {hi:g} (got {val:g}).")
            continue
        normalized[col] = val

    for col in CATEGORICAL_FEATURES:
        if col not in student_data or student_data[col] is None or str(student_data[col]).strip() == "":
            errors.append(f"Missing required field: {col}")
            continue
        val_str = str(student_data[col]).strip()
        if col in ("internet_access", "extra_tuition") and val_str not in ("Yes", "No"):
            errors.append(f"{col} must be 'Yes' or 'No' (got {val_str!r}).")
            continue
        normalized[col] = val_str

    return len(errors) == 0, errors, normalized


def get_dataset_summary_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core dashboard KPIs directly from the actual dataset."""
    return {
        "total_students": int(len(df)),
        "total_columns": int(len(df.columns)),
        "avg_previous_score": float(df["previous_exam_score"].mean()),
        "avg_final_score": float(df["final_score"].mean()),
        "avg_attendance": float(df["attendance_percentage"].mean()),
        "avg_study_hours": float(df["study_hours_per_day"].mean()),
        "avg_assignment_completion": float(df["assignment_completion_percentage"].mean()),
        "pass_rate": float((df["result"] == "Pass").mean() * 100.0),
        "fail_count": int((df["result"] == "Fail").sum()),
        "pass_count": int((df["result"] == "Pass").sum()),
    }
