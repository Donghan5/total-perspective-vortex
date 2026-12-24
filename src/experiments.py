"""The six experiments and how their runs are split into folds."""

from dataclasses import dataclass
from typing import Literal

# A repetition holds the runs that belong together: one run, or an actual run
# and the imagined run of the same task.
Repetition = tuple[int, ...]


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: int
    name: str
    # "event": T1 against T2. "modality": actual against imagined movement.
    label_strategy: Literal["event", "modality"]
    repetitions: tuple[Repetition, ...]

    def get_fold_repetitions(self, held_out_index: int) -> tuple[list[Repetition], Repetition]:
        """Return the repetitions to train on and the one to test on."""
        if not 0 <= held_out_index < len(self.repetitions):
            raise ValueError(
                f"held_out_index must be between 0 and {len(self.repetitions) - 1}."
            )
        train = [r for i, r in enumerate(self.repetitions) if i != held_out_index]
        return train, self.repetitions[held_out_index]

    def get_fold_runs(self, held_out_index: int) -> tuple[list[int], list[int]]:
        """The same split as a flat list of runs."""
        train, test = self.get_fold_repetitions(held_out_index)
        return [run_id for repetition in train for run_id in repetition], list(test)


EXPERIMENTS = {
    spec.experiment_id: spec
    for spec in (
        ExperimentSpec(0, "actual_left_vs_right_fist", "event", ((3,), (7,), (11,))),
        ExperimentSpec(1, "imagined_left_vs_right_fist", "event", ((4,), (8,), (12,))),
        ExperimentSpec(2, "actual_fists_vs_feet", "event", ((5,), (9,), (13,))),
        ExperimentSpec(3, "imagined_fists_vs_feet", "event", ((6,), (10,), (14,))),
        ExperimentSpec(4, "actual_vs_imagined_left_right", "modality", ((3, 4), (7, 8), (11, 12))),
        ExperimentSpec(5, "actual_vs_imagined_fists_feet", "modality", ((5, 6), (9, 10), (13, 14))),
    )
}


def resolve_single_run_task(test_run: int) -> tuple[str, tuple[int, ...]]:
    """Return the name and all runs of the T1/T2 task that test_run belongs to."""
    for experiment in EXPERIMENTS.values():
        if experiment.label_strategy == "event" and (test_run,) in experiment.repetitions:
            return experiment.name, tuple(run_id for (run_id,) in experiment.repetitions)
    raise ValueError(f"Unknown test_run: {test_run}. Supported runs are 3 through 14.")


def get_train_runs(test_run: int) -> tuple[str, list[int]]:
    """Return the task of test_run and its other runs, which may be used for training."""
    task_name, run_ids = resolve_single_run_task(test_run)
    return task_name, [run_id for run_id in run_ids if run_id != test_run]
