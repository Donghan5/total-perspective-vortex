"""Show a recording before and after filtering, and save its power spectrum."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.preprocessing import HIGH_FREQUENCY, LOW_FREQUENCY, filter_raw_eeg, load_raw_eeg

OUTPUT_DIR = Path("results")
BAND = f"{LOW_FREQUENCY:.0f}-{HIGH_FREQUENCY:.0f} Hz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject_id", type=int, help="subject, 1 to 109")
    parser.add_argument("run_id", type=int, help="run, 1 to 14")
    return parser.parse_args()


def plot_signals(raw, title: str) -> None:
    raw.plot(title=title, duration=10, n_channels=20, scalings="auto", block=False)


def save_spectrum(raw, recording: str) -> Path:
    figure = raw.compute_psd(fmin=LOW_FREQUENCY, fmax=HIGH_FREQUENCY).plot(
        average=True, picks="data", show=False
    )
    figure.suptitle(f"Filtered EEG PSD {BAND} - {recording}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"filtered_eeg_psd_{recording}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def main() -> None:
    args = parse_args()
    recording = f"S{args.subject_id:03d}R{args.run_id:02d}"
    raw = load_raw_eeg(args.subject_id, args.run_id)
    filtered = filter_raw_eeg(raw)

    print(f"Recording: {recording}")
    print(f"Channels: {len(raw.ch_names)}")
    print(f"Sampling rate: {raw.info['sfreq']} Hz")
    print(f"Filter: {BAND}")
    print(f"PSD image saved to: {save_spectrum(filtered, recording)}")

    plot_signals(raw, f"Raw EEG - {recording}")
    plot_signals(filtered, f"Filtered EEG ({BAND}) - {recording}")
    print("Displaying plots. Close the plot windows to exit.")
    plt.show(block=True)


if __name__ == "__main__":
    main()
