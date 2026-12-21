"""Automated test suite for Student Performance Prediction System."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    build_preprocessor,
    clean_dataset,
    detect_data_issues,
    load_dataset,
    prepare_features_and_targets,
    validate_schema,
    validate_student_input,
)
from src.database import (
    fetch_all_students,
    fetch_prediction_history,
    log_prediction,
    sync_students_from_csv,
)
from src.evaluation import evaluate_classification, evaluate_regression
from src.model_training import METADATA_PATH, MODELS_DIR, train_all_models
from src.prediction import models_exist, predict_student_performance
from src.recommendation import generate_recommendations
from src.report_generator import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    generate_evaluation_pdf_bytes,
    generate_student_pdf_bytes,
)


SAMPLE_STUDENT = {
    "age": 16,
    "class_grade": 10,
    "subject_stream": "Science",
    "study_hours_per_day": 3.5,
    "attendance_percentage": 84.0,
    "previous_exam_score": 72.0,
    "assignment_completion_percentage": 78.0,
    "class_participation_score_1_to_10": 7,
    "revision_days_per_week": 4,
    "sleep_hours_per_day": 7.2,
    "extracurricular_hours_per_week": 3.0,
    "internet_access": "Yes",
    "extra_tuition": "No",
}


def test_dataset_loading_and_schema():
    df = load_dataset(DEFAULT_DATASET_PATH)
    assert len(df) == 1200
    assert validate_schema(df, require_targets=True) == []
    assert set(REQUIRED_COLUMNS).issubset(df.columns)


def test_data_preprocessing_and_leakage_prevention():
    raw = load_dataset(DEFAULT_DATASET_PATH)
    issues = detect_data_issues(raw)
    assert issues["total_rows"] == 1200
    assert issues["missing_schema_columns"] == []

    cleaned = clean_dataset(raw)
    assert len(cleaned) == 1200
    assert cleaned.isna().sum().sum() == 0

    X, y_score, y_level, y_result = prepare_features_and_targets(raw)
    assert list(X.columns) == FEATURE_COLUMNS
    for forbidden in ("student_id", "final_score", "performance_level", "result"):
        assert forbidden not in X.columns
    assert len(X) == len(y_score) == len(y_level) == len(y_result) == 1200


def test_missing_value_and_duplicate_handling():
    raw = load_dataset(DEFAULT_DATASET_PATH).head(40).copy()
    # Inject a duplicate row and missing feature values
    raw_with_issues = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    raw_with_issues.loc[2, "study_hours_per_day"] = np.nan
    raw_with_issues.loc[3, "subject_stream"] = None

    issues = detect_data_issues(raw_with_issues)
    assert issues["exact_duplicate_rows"] >= 1
    assert issues["total_missing_values"] >= 2

    cleaned = clean_dataset(raw_with_issues)
    assert len(cleaned) == 40
    assert cleaned["study_hours_per_day"].isna().sum() == 0
    assert cleaned["subject_stream"].isna().sum() == 0

    # Ensure sklearn preprocessor fits cleanly on data with missing values
    X, _, _, _ = prepare_features_and_targets(raw_with_issues)
    prep = build_preprocessor(scale_numeric=True)
    transformed = prep.fit_transform(X)
    assert not np.isnan(transformed).any()


def test_trained_models_exist_and_evaluate():
    assert models_exist(MODELS_DIR), "Expected trained models in models/ directory"
    import json

    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["dataset_rows"] == 1200
    assert meta["train_size"] + meta["test_size"] == 1200

    for task_key in ("score_regression", "performance_classification", "result_classification"):
        task = meta["tasks"][task_key]
        assert len(task["model_comparison"]) == 4
        assert task["best_model"] in [r["model_name"] for r in task["model_comparison"]]


def test_evaluation_functions():
    y_true_r = np.array([50.0, 60.0, 70.0, 80.0])
    y_pred_r = np.array([52.0, 58.0, 71.0, 79.0])
    m = evaluate_regression(y_true_r, y_pred_r)
    assert set(m.keys()) == {"mae", "mse", "rmse", "r2"}
    assert m["r2"] > 0.9

    y_true_c = np.array(["Pass", "Pass", "Fail", "Pass"])
    y_pred_c = np.array(["Pass", "Fail", "Fail", "Pass"])
    mc = evaluate_classification(y_true_c, y_pred_c, labels=["Pass", "Fail"])
    assert 0.0 <= mc["accuracy"] <= 1.0
    assert len(mc["confusion_matrix"]) == 2
    assert "Pass" in mc["classification_report"]


def test_predictions_real_inference():
    pred = predict_student_performance(SAMPLE_STUDENT, models_dir=MODELS_DIR)
    assert 0.0 <= pred["predicted_final_score"] <= 100.0
    assert pred["predicted_performance_level"] in {
        "Excellent",
        "Good",
        "Average",
        "Needs Improvement",
        "At Risk",
    }
    assert pred["predicted_result"] in {"Pass", "Fail"}
    assert pred["score_interval"] is not None
    assert pred["level_probabilities"] is not None
    assert pred["result_probabilities"] is not None

    # Different student profile should yield different score prediction
    lower_student = dict(
        SAMPLE_STUDENT,
        study_hours_per_day=0.5,
        attendance_percentage=55.0,
        previous_exam_score=32.0,
        assignment_completion_percentage=35.0,
        class_participation_score_1_to_10=2,
        revision_days_per_week=0,
    )
    pred_low = predict_student_performance(lower_student, models_dir=MODELS_DIR)
    assert pred_low["predicted_final_score"] < pred["predicted_final_score"]


def test_invalid_input_handling():
    bad = dict(SAMPLE_STUDENT, attendance_percentage=140.0)
    is_valid, errs, _ = validate_student_input(bad)
    assert not is_valid
    assert len(errs) >= 1

    with pytest.raises(ValueError):
        predict_student_performance(bad, models_dir=MODELS_DIR)

    bad_cat = dict(SAMPLE_STUDENT, internet_access="Maybe")
    is_valid2, _, _ = validate_student_input(bad_cat)
    assert not is_valid2


def test_recommendations_and_reports(tmp_path):
    pred = predict_student_performance(SAMPLE_STUDENT, models_dir=MODELS_DIR)
    low_student = dict(
        SAMPLE_STUDENT,
        attendance_percentage=62.0,
        study_hours_per_day=1.0,
        assignment_completion_percentage=45.0,
        previous_exam_score=44.0,
        class_participation_score_1_to_10=3,
    )
    recs = generate_recommendations(low_student, 45.0, "Needs Improvement", "Pass")
    assert len(recs) >= 4
    titles = " ".join(r["title"].lower() for r in recs)
    assert "attendance" in titles
    assert "assignment" in titles
    assert "study" in titles

    # PDF generation
    pdf_bytes = generate_student_pdf_bytes("STU_TEST", low_student, pred, recs)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000

    # Evaluation PDF generation
    import json

    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    eval_pdf = generate_evaluation_pdf_bytes(meta)
    assert eval_pdf.startswith(b"%PDF")

    # CSV and Excel export
    df = load_dataset(DEFAULT_DATASET_PATH).head(15)
    csv_bytes = dataframe_to_csv_bytes(df)
    assert b"student_id" in csv_bytes

    xlsx_bytes = dataframe_to_excel_bytes(df, default_sheet_name="Students")
    assert len(xlsx_bytes) > 1000
    loaded_back = pd.read_excel(io.BytesIO(xlsx_bytes))
    assert len(loaded_back) == 15


def test_sqlite_database_roundtrip(tmp_path):
    db_file = tmp_path / "test_students.db"
    count = sync_students_from_csv(DEFAULT_DATASET_PATH, db_file)
    assert count == 1200

    df_db = fetch_all_students(db_file)
    assert len(df_db) == 1200

    pred = predict_student_performance(SAMPLE_STUDENT, models_dir=MODELS_DIR)
    row_id = log_prediction(SAMPLE_STUDENT, pred, "Test Student", db_file)
    assert row_id >= 1

    hist = fetch_prediction_history(limit=10, db_path=db_file)
    assert len(hist) == 1
    assert hist.iloc[0]["student_label"] == "Test Student"
