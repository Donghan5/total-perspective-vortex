"""Held-out evaluation of all experiments and subjects with the CSP pipeline."""

import numpy as np

from src.experiments import EXPERIMENTS, ExperimentSpec, Repetition
from src.pipeline.pipeline import create_pipeline
from src.preprocessing import SUBJECT_COUNT, preprocess_eeg_data

ALL_TASK_RUNS = tuple(sorted({
    run_id
    for experiment in EXPERIMENTS.values()
    for repetition in experiment.repetitions
    for run_id in repetition
}))

LabelledEpochs = tuple[np.ndarray, np.ndarray]
RunCache = dict[int, LabelledEpochs]


def build_subject_run_cache(subject_id: int) -> RunCache:
    """Preprocess every run once, because the experiments share them."""
    return {run_id: preprocess_eeg_data(subject_id, run_id) for run_id in ALL_TASK_RUNS}


def combine_cached_runs(run_cache: RunCache, run_ids: list[int]) -> LabelledEpochs:
    if not run_ids:
        raise ValueError("run_ids must contain at least one run.")
    missing_runs = [run_id for run_id in run_ids if run_id not in run_cache]
    if missing_runs:
        raise ValueError(f"Runs not found in cache: {missing_runs}")
    X_runs, y_runs = zip(*(run_cache[run_id] for run_id in run_ids))
    return np.concatenate(X_runs), np.concatenate(y_runs)


def combine_modality_repetitions(
        run_cache: RunCache,
        repetitions: list[Repetition],
) -> LabelledEpochs:
    """Combine (actual, imagined) pairs. Replaces the labels: 0 is actual, 1 is imagined."""
    X, _ = combine_cached_runs(run_cache, [run_id for pair in repetitions for run_id in pair])
    y = np.concatenate([
        np.full(len(run_cache[run_id][1]), modality, dtype=np.int64)
        for pair in repetitions
        for modality, run_id in enumerate(pair)
    ])
    return X, y


def load_fold(
        experiment: ExperimentSpec,
        held_out_index: int,
        run_cache: RunCache,
) -> tuple[LabelledEpochs, LabelledEpochs]:
    """Return the training data and the test data of a fold."""
    if experiment.label_strategy == "modality":
        train, test = experiment.get_fold_repetitions(held_out_index)
        return (combine_modality_repetitions(run_cache, train),
                combine_modality_repetitions(run_cache, [test]))
    train_runs, test_runs = experiment.get_fold_runs(held_out_index)
    return combine_cached_runs(run_cache, train_runs), combine_cached_runs(run_cache, test_runs)


def evaluate_held_out_fold(
        subject_id: int,
        experiment: ExperimentSpec,
        held_out_index: int,
        run_cache: RunCache,
) -> dict:
    (X_train, y_train), (X_test, y_test) = load_fold(experiment, held_out_index, run_cache)
    train_runs, test_runs = experiment.get_fold_runs(held_out_index)
    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)
    return {
        "subject_id": subject_id,
        "experiment_id": experiment.experiment_id,
        "experiment_name": experiment.name,
        "held_out_index": held_out_index,
        "train_runs": train_runs,
        "test_runs": test_runs,
        "n_train_epochs": len(y_train),
        "n_test_epochs": len(y_test),
        "accuracy": float(pipeline.score(X_test, y_test)),
    }


def evaluate_subject_experiment(
        subject_id: int,
        run_cache: RunCache,
) -> tuple[list[dict], list[dict]]:
    """Evaluate every fold of every experiment. A failing fold does not stop the others."""
    results, errors = [], []
    for experiment in EXPERIMENTS.values():
        for held_out_index, repetition in enumerate(experiment.repetitions):
            try:
                results.append(
                    evaluate_held_out_fold(subject_id, experiment, held_out_index, run_cache)
                )
            except Exception as error:
                errors.append({
                    "subject_id": subject_id,
                    "experiment_id": experiment.experiment_id,
                    "experiment_name": experiment.name,
                    "held_out_index": held_out_index,
                    "test_runs": list(repetition),
                    "error": f"Failed to evaluate held-out fold: {error}",
                })
    return results, errors


def evaluate_all_experiments(
        subject_range=range(1, SUBJECT_COUNT + 1),
) -> tuple[list[dict], list[dict]]:
    """Return the results and the errors of all subjects."""
    results, errors = [], []
    for subject_id in subject_range:
        try:
            run_cache = build_subject_run_cache(subject_id)
        except Exception as error:
            errors.append({
                "subject_id": subject_id,
                "experiment_id": None,
                "experiment_name": None,
                "held_out_index": None,
                "test_runs": None,
                "error": f"Failed to evaluate subject: {error}",
            })
            continue
        subject_results, subject_errors = evaluate_subject_experiment(subject_id, run_cache)
        results.extend(subject_results)
        errors.extend(subject_errors)
    return results, errors


def print_evaluation_summary(results: list[dict], errors: list[dict]) -> None:
    print("=== Evaluation Summary ===")
    print(f"Successful evaluations: {len(results)}")
    print(f"Errored evaluations: {len(errors)}")
    if results:
        print_accuracies(results)
    if errors:
        print("\n=== First Errors ===")
        for error in errors[:10]:
            print_error(error)


def print_accuracies(results: list[dict]) -> None:
    accuracies = [result["accuracy"] for result in results]
    print(f"Mean accuracy: {np.mean(accuracies):.4f}")
    print(f"Median accuracy: {np.median(accuracies):.4f}")
    print(f"Standard deviation: {np.std(accuracies):.4f}")
    print(f"Minimum accuracy: {np.min(accuracies):.4f}")
    print(f"Maximum accuracy: {np.max(accuracies):.4f}")

    print("\n=== Mean accuracy by experiment ===")
    experiment_means = []
    for name in sorted({result["experiment_name"] for result in results}):
        mean = np.mean([r["accuracy"] for r in results if r["experiment_name"] == name])
        experiment_means.append(mean)
        print(f"  {name}: mean accuracy = {mean:.4f}")
    print(f"Mean accuracy of {len(experiment_means)} experiments: "
          f"{np.mean(experiment_means):.4f}")


def print_error(error: dict) -> None:
    test_runs = "None"
    if error["test_runs"] is not None:
        test_runs = ", ".join(f"R{run_id:02d}" for run_id in error["test_runs"])
    print(f"Subject S{error['subject_id']:03d}, "
          f"Experiment: {error['experiment_name']}, "
          f"Test runs: {test_runs}, "
          f"Error: {error['error']}")
