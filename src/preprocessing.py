"""From an EDF recording to labelled epochs: load, filter, cut."""

from pathlib import Path

import mne
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
DATA_ROOT = PROJECT_ROOT / "physionet.org" / "files" / "eegmmidb" / "1.0.0"

SUBJECT_COUNT = 109
RUN_COUNT = 14

LOW_FREQUENCY = 8.0     # mu and beta rhythms, in Hz
HIGH_FREQUENCY = 30.0
EPOCH_SECONDS = 4


def build_edf_path(subject_id: int, run_id: int) -> Path:
    if not 1 <= subject_id <= SUBJECT_COUNT:
        raise ValueError(f"subject_id must be between 1 and {SUBJECT_COUNT}")
    if not 1 <= run_id <= RUN_COUNT:
        raise ValueError(f"run_id must be between 1 and {RUN_COUNT}")
    subject = f"S{subject_id:03d}"
    return DATA_ROOT / subject / f"{subject}R{run_id:02d}.edf"


def load_raw_eeg(subject_id: int, run_id: int) -> mne.io.BaseRaw:
    edf_path = build_edf_path(subject_id, run_id)
    if not edf_path.exists():
        raise FileNotFoundError(
            f"EDF file not found: {edf_path}\nDownload the dataset before running code"
        )
    return mne.io.read_raw_edf(edf_path, preload=True)


def filter_raw_eeg(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    return raw.copy().filter(l_freq=LOW_FREQUENCY, h_freq=HIGH_FREQUENCY)


def extract_epochs(raw_filtered: mne.io.BaseRaw) -> tuple[np.ndarray, np.ndarray]:
    """Cut the seconds after each T1 and T2 event out of the recording.

    Returns X (epochs x channels x samples) and y (0 for T1, 1 for T2).
    """
    events, event_id = mne.events_from_annotations(raw_filtered)
    missing_events = {"T1", "T2"} - event_id.keys()
    if missing_events:
        raise ValueError(
            f"This run does not contain the required task annotations: {sorted(missing_events)}"
        )
    target_event_id = {name: event_id[name] for name in ("T1", "T2")}
    epochs = mne.Epochs(
        raw_filtered,
        events,
        event_id=target_event_id,
        tmin=0,
        tmax=EPOCH_SECONDS,
        baseline=None,
        preload=True,
    )
    return epochs.get_data(), encode_binary_labels(epochs.events[:, 2], target_event_id)


def encode_binary_labels(event_codes: np.ndarray, target_event_id: dict[str, int]) -> np.ndarray:
    """Translate the event codes of a recording to 0 (T1) and 1 (T2)."""
    event_codes = np.asarray(event_codes)
    if event_codes.ndim != 1:
        raise ValueError("event_codes must be a 1D array.")
    if event_codes.size == 0:
        raise ValueError("event_codes must not be empty.")
    if not {"T1", "T2"} <= target_event_id.keys():
        raise ValueError("target_event_id must contain both T1 and T2.")

    t1_code, t2_code = target_event_id["T1"], target_event_id["T2"]
    if t1_code == t2_code:
        raise ValueError("T1 and T2 must have different event codes.")
    invalid_codes = np.setdiff1d(event_codes, [t1_code, t2_code])
    if invalid_codes.size > 0:
        raise ValueError(f"Invalid event codes found: {invalid_codes.tolist()}.")
    return (event_codes == t2_code).astype(np.int64)


def preprocess_eeg_data(subject_id: int, run_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the labelled epochs (X, y) of one run."""
    return extract_epochs(filter_raw_eeg(load_raw_eeg(subject_id, run_id)))
