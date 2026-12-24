"""Trained models on disk, one file per subject, held-out run and pipeline."""

from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

MODEL_DIR = Path("models")


def get_model_path(subject_id: int, test_run: int, pipeline_name: str) -> Path:
    return MODEL_DIR / f"S{subject_id:03d}_R{test_run:02d}_{pipeline_name}_pipeline.joblib"


def save_model(pipeline: Pipeline, subject_id: int, test_run: int, pipeline_name: str) -> Path:
    path = get_model_path(subject_id, test_run, pipeline_name)
    path.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(subject_id: int, test_run: int, pipeline_name: str) -> Pipeline:
    path = get_model_path(subject_id, test_run, pipeline_name)
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Please train the model first.")
    return joblib.load(path)
