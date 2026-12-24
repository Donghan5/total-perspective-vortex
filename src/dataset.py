"""The training data of one subject, collected from several runs."""

from dataclasses import dataclass

import numpy as np

from src.preprocessing import extract_epochs, filter_raw_eeg, load_raw_eeg


@dataclass
class EEGDataset:
    X: np.ndarray           # epochs x channels x samples
    y: np.ndarray           # class of each epoch, 0 or 1
    groups: np.ndarray      # run of each epoch, for cross-validation by run
    sfreq: float


def load_dataset(subject_id: int, run_ids: list[int]) -> EEGDataset:
    X_runs, y_runs, groups = [], [], []
    for run_id in run_ids:
        raw = load_raw_eeg(subject_id, run_id)
        X, y = extract_epochs(filter_raw_eeg(raw))
        X_runs.append(X)
        y_runs.append(y)
        groups.append(np.full(len(y), run_id))
    dataset = EEGDataset(
        X=np.concatenate(X_runs),
        y=np.concatenate(y_runs),
        groups=np.concatenate(groups),
        sfreq=float(raw.info["sfreq"]),
    )
    validate(dataset)
    return dataset


def validate(dataset: EEGDataset) -> None:
    if not np.isfinite(dataset.X).all():
        raise ValueError("The recording contains NaN or infinite values.")
    class_count = len(np.unique(dataset.y))
    if class_count != 2:
        raise ValueError(f"Expected two classes, but got {class_count}.")
