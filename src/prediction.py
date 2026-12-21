"""Inference utilities using saved Joblib ML models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.data_preprocessing import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    validate_student_input,
)

MODELS_DIR = PROJECT_ROOT / "models"


def models_exist(models_dir: Path = MODELS_DIR) -> bool:
    """Check whether all trained models and metadata exist on disk."""
    models_dir = Path(models_dir)
    required = [
        models_dir / "score_model.pkl",
        models_dir / "performance_model.pkl",
        models_dir / "result_model.pkl",
        models_dir / "metadata.json",
    ]
    return all(p.exists() for p in required)


def load_models_and_metadata(
    models_dir: Path = MODELS_DIR,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Load the three saved Joblib pipelines and metadata JSON."""
    models_dir = Path(models_dir)
    if not models_exist(models_dir):
        raise FileNotFoundError(
            "Trained model files are missing. Run `python src/model_training.py` first."
        )
    score_model = joblib.load(models_dir / "score_model.pkl")
    perf_model = joblib.load(models_dir / "performance_model.pkl")
    result_model = joblib.load(models_dir / "result_model.pkl")
    metadata = json.loads((models_dir / "metadata.json").read_text(encoding="utf-8"))
    return score_model, perf_model, result_model, metadata


def load_metadata(models_dir: Path = MODELS_DIR) -> Optional[Dict[str, Any]]:
    """Load metadata JSON if present."""
    path = Path(models_dir) / "metadata.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def predict_student_performance(
    student_data: Dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Validate input and run real inference with the three saved models.

    Returns predicted score (clipped to 0-100), predicted performance level,
    predicted Pass/Fail result, class probabilities (when supported), uncertainty
    interval estimate based on test RMSE, and model metadata.
    """
    is_valid, errors, normalized = validate_student_input(student_data)
    if not is_valid:
        raise ValueError("Invalid student input: " + "; ".join(errors))

    score_model, perf_model, result_model, metadata = load_models_and_metadata(models_dir)

    input_df = pd.DataFrame([normalized])[FEATURE_COLUMNS]

    raw_score = float(score_model.predict(input_df)[0])
    predicted_score = round(float(np.clip(raw_score, 0.0, 100.0)), 2)

    predicted_level = str(perf_model.predict(input_df)[0])
    predicted_result = str(result_model.predict(input_df)[0])

    # Probabilities / confidence where supported by the estimator
    level_probs: Optional[Dict[str, float]] = None
    level_confidence: Optional[float] = None
    if hasattr(perf_model, "predict_proba"):
        probs = perf_model.predict_proba(input_df)[0]
        classes = [str(c) for c in perf_model.classes_]
        level_probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        level_confidence = level_probs.get(predicted_level)

    result_probs: Optional[Dict[str, float]] = None
    result_confidence: Optional[float] = None
    if hasattr(result_model, "predict_proba"):
        probs = result_model.predict_proba(input_df)[0]
        classes = [str(c) for c in result_model.classes_]
        result_probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        result_confidence = result_probs.get(predicted_result)

    tasks = metadata.get("tasks", {})
    score_rmse = tasks.get("score_regression", {}).get("best_metrics", {}).get("rmse")
    interval_low = max(0.0, round(predicted_score - float(score_rmse), 1)) if score_rmse is not None else None
    interval_high = min(100.0, round(predicted_score + float(score_rmse), 1)) if score_rmse is not None else None

    return {
        "predicted_final_score": predicted_score,
        "predicted_performance_level": predicted_level,
        "predicted_result": predicted_result,
        "score_rmse": float(score_rmse) if score_rmse is not None else None,
        "score_interval": (interval_low, interval_high) if score_rmse is not None else None,
        "level_probabilities": level_probs,
        "level_confidence": level_confidence,
        "result_probabilities": result_probs,
        "result_confidence": result_confidence,
        "normalized_input": normalized,
        "model_info": {
            "score_model": tasks.get("score_regression", {}).get("best_model", "Unknown"),
            "performance_model": tasks.get("performance_classification", {}).get("best_model", "Unknown"),
            "result_model": tasks.get("result_classification", {}).get("best_model", "Unknown"),
            "trained_at": metadata.get("trained_at", "Unknown"),
        },
    }
