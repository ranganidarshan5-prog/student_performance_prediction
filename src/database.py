"""Separate SQLite database management for Student Performance Prediction System."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.data_preprocessing import DEFAULT_DATASET_PATH, PROJECT_ROOT, clean_dataset, load_dataset

DEFAULT_DB_PATH = PROJECT_ROOT / "student_database.db"


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection to the project database."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(db_path))


def init_database(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                age INTEGER NOT NULL,
                class_grade INTEGER NOT NULL,
                subject_stream TEXT NOT NULL,
                study_hours_per_day REAL NOT NULL,
                attendance_percentage REAL NOT NULL,
                previous_exam_score REAL NOT NULL,
                assignment_completion_percentage REAL NOT NULL,
                class_participation_score_1_to_10 INTEGER NOT NULL,
                revision_days_per_week INTEGER NOT NULL,
                sleep_hours_per_day REAL NOT NULL,
                extracurricular_hours_per_week REAL NOT NULL,
                internet_access TEXT NOT NULL,
                extra_tuition TEXT NOT NULL,
                final_score REAL NOT NULL,
                performance_level TEXT NOT NULL,
                result TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                student_label TEXT,
                age INTEGER,
                class_grade INTEGER,
                subject_stream TEXT,
                study_hours_per_day REAL,
                attendance_percentage REAL,
                previous_exam_score REAL,
                assignment_completion_percentage REAL,
                class_participation_score_1_to_10 INTEGER,
                revision_days_per_week INTEGER,
                sleep_hours_per_day REAL,
                extracurricular_hours_per_week REAL,
                internet_access TEXT,
                extra_tuition TEXT,
                predicted_final_score REAL,
                predicted_performance_level TEXT,
                predicted_result TEXT,
                model_details_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trained_at TEXT NOT NULL,
                task_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                is_best INTEGER NOT NULL,
                metrics_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def sync_students_from_csv(
    csv_path: Path = DEFAULT_DATASET_PATH,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Populate the ``students`` table from the real uploaded CSV dataset.

    Returns the number of records stored.
    """
    init_database(db_path)
    df = load_dataset(csv_path)
    cleaned = clean_dataset(df)
    with get_connection(db_path) as conn:
        cleaned.to_sql("students", conn, if_exists="replace", index=False)
        conn.commit()
    return int(len(cleaned))


def fetch_all_students(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Read all student records from the SQLite database."""
    init_database(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM students ORDER BY student_id", conn)


def log_prediction(
    student_input: Dict[str, Any],
    prediction: Dict[str, Any],
    student_label: str = "Anonymous Student",
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Store a prediction event in ``prediction_history`` and return its row ID."""
    init_database(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_history (
                created_at, student_label, age, class_grade, subject_stream,
                study_hours_per_day, attendance_percentage, previous_exam_score,
                assignment_completion_percentage, class_participation_score_1_to_10,
                revision_days_per_week, sleep_hours_per_day, extracurricular_hours_per_week,
                internet_access, extra_tuition,
                predicted_final_score, predicted_performance_level, predicted_result,
                model_details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                student_label,
                int(round(float(student_input["age"]))),
                int(round(float(student_input["class_grade"]))),
                str(student_input["subject_stream"]),
                float(student_input["study_hours_per_day"]),
                float(student_input["attendance_percentage"]),
                float(student_input["previous_exam_score"]),
                float(student_input["assignment_completion_percentage"]),
                int(round(float(student_input["class_participation_score_1_to_10"]))),
                int(round(float(student_input["revision_days_per_week"]))),
                float(student_input["sleep_hours_per_day"]),
                float(student_input["extracurricular_hours_per_week"]),
                str(student_input["internet_access"]),
                str(student_input["extra_tuition"]),
                float(prediction["predicted_final_score"]),
                str(prediction["predicted_performance_level"]),
                str(prediction["predicted_result"]),
                json.dumps(prediction.get("model_info", {})),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_prediction_history(
    limit: int = 50,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Fetch recent predictions logged in SQLite."""
    init_database(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM prediction_history ORDER BY id DESC LIMIT ?",
            conn,
            params=(int(limit),),
        )


def log_model_runs(
    metadata: Dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Save evaluated ML model comparison metrics into SQLite ``model_runs`` table."""
    init_database(db_path)
    trained_at = metadata.get("trained_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    rows: List[tuple] = []
    for task_key in ("score_regression", "performance_classification", "result_classification"):
        task = metadata.get("tasks", {}).get(task_key, {})
        best_name = task.get("best_model", "")
        for m in task.get("model_comparison", []):
            rows.append(
                (
                    trained_at,
                    task_key,
                    m["model_name"],
                    1 if m["model_name"] == best_name else 0,
                    json.dumps(m),
                )
            )
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM model_runs")
        conn.executemany(
            """
            INSERT INTO model_runs (trained_at, task_name, model_name, is_best, metrics_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


if __name__ == "__main__":
    count = sync_students_from_csv()
    print(f"Synced {count} student records into {DEFAULT_DB_PATH}")
