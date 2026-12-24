"""Prediction of the held-out run with a trained model."""

import numpy as np

from src.model_store import load_model
from src.playback import playback_epochs
from src.preprocessing import preprocess_eeg_data

MAX_LATENCY_SECONDS = 2.0       # limit set by the subject


def predict_stream(subject_id: int, test_run: int, pipeline_name: str) -> None:
    pipeline = load_model(subject_id, test_run, pipeline_name)
    X_test, y_test = preprocess_eeg_data(subject_id, test_run)
    predictions, latencies = playback_epochs(X_test, pipeline)

    print("Epoch nb: [prediction] [truth] equal?")
    for i, (prediction, truth) in enumerate(zip(predictions, y_test)):
        print(f"Epoch {i:02d}: [{prediction}] [{truth}] {prediction == truth}")

    print(f"\nAccuracy: {np.mean(predictions == y_test):.4f}")
    print(f"Average Latency per Epoch: {np.mean(latencies):.4f} seconds")
    print(f"Maximum Latency for any Epoch: {np.max(latencies):.4f} seconds")
    print(f"2s latency constraint satisfied: {np.max(latencies) < MAX_LATENCY_SECONDS}")
