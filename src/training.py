"""Training on every run of a task except the held-out one."""

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import Pipeline

from src.dataset import load_dataset
from src.experiments import get_train_runs
from src.model_store import save_model
from src.pipeline.bonus_pipeline import create_wavelet_pipeline
from src.pipeline.pipeline import create_pipeline


def create_selected_pipeline(pipeline_name: str, sfreq: float) -> Pipeline:
    if pipeline_name == "csp":
        return create_pipeline()
    if pipeline_name == "wavelet":
        return create_wavelet_pipeline(sfreq=sfreq)
    raise ValueError(f"Unknown pipeline name: {pipeline_name}.")


def train_model(subject_id: int, test_run: int, pipeline_name: str) -> None:
    experiment_name, train_runs = get_train_runs(test_run)
    dataset = load_dataset(subject_id, train_runs)
    pipeline = create_selected_pipeline(pipeline_name, dataset.sfreq)

    # Each score comes from a run that the pipeline has not seen in that round.
    scores = cross_val_score(
        pipeline, dataset.X, dataset.y, groups=dataset.groups, cv=LeaveOneGroupOut()
    )
    pipeline.fit(dataset.X, dataset.y)
    model_path = save_model(pipeline, subject_id, test_run, pipeline_name)

    print(f"Experiment: {experiment_name}")
    print(f"Pipeline: {pipeline_name}")
    print(f"Subject: S{subject_id:03d}")
    print(f"Training runs: {train_runs}")
    print(f"Cross-Validation Scores: {scores}")
    print(f"Mean CV Score: {np.mean(scores):.4f}")
    print(f"Model saved to: {model_path}")
