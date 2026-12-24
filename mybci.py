"""Command line of the project: train, predict, or evaluate all experiments."""

import argparse

from src.evaluation import evaluate_all_experiments, print_evaluation_summary
from src.prediction import predict_stream
from src.training import train_model

EXAMPLES = """
Examples:
  python mybci.py                               evaluate all subjects and experiments
  python mybci.py 4 14 train                    train subject 4 without run 14
  python mybci.py 4 14 predict                  predict run 14 with that model
  python mybci.py 4 14 train --pipeline wavelet
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify motor tasks in EEG recordings (PhysioNet EEGMMIDB).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EXAMPLES,
    )
    parser.add_argument("subject_id", type=int, nargs="?", metavar="SUBJECT_ID",
                        help="subject, 1 to 109")
    parser.add_argument("run_id", type=int, nargs="?", metavar="HELD_OUT_RUN",
                        help="run to predict, 3 to 14; it is never used for training")
    parser.add_argument("mode", choices=["train", "predict"], nargs="?", metavar="MODE",
                        help="train or predict")
    parser.add_argument("--pipeline", choices=["csp", "wavelet"], default="csp",
                        help="default: csp")
    args = parser.parse_args()

    # argparse fills them from the left, so the last one tells whether all are there.
    if args.subject_id is not None and args.mode is None:
        parser.error("provide SUBJECT_ID, HELD_OUT_RUN and MODE, or none of them.")
    if args.subject_id is None and args.pipeline != "csp":
        parser.error("the full evaluation always uses the csp pipeline.")
    return args


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train_model(args.subject_id, args.run_id, args.pipeline)
    elif args.mode == "predict":
        predict_stream(args.subject_id, args.run_id, args.pipeline)
    else:
        print_evaluation_summary(*evaluate_all_experiments())


if __name__ == "__main__":
    main()
