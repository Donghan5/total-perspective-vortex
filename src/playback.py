"""Simulated live stream: the model receives one epoch at a time."""

import time

import numpy as np
from sklearn.pipeline import Pipeline


def playback_epochs(X_test: np.ndarray, pipeline: Pipeline) -> tuple[list, list[float]]:
    """Return the prediction for each epoch and the seconds it took."""
    predictions, latencies = [], []
    for epoch in X_test:
        batch = epoch[np.newaxis]       # a batch of one epoch
        start = time.perf_counter()
        predictions.append(pipeline.predict(batch)[0])
        latencies.append(time.perf_counter() - start)
    return predictions, latencies
