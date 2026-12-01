"""Program B. Train and score recordings. This file does not open a COM port.

`--record` opens Program A's window first. The board is released when that
window closes, and only then does training start.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common.config import MODELS_ROOT, RESULTS_ROOT, SESSIONS_ROOT
from scripts.evaluation.calibration_curve import calibration_for_participant
from scripts.evaluation.evaluate_model import evaluate_participant
from scripts.training.train_subject_specific import TrainingError, train_participant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate one participant without keeping the Cyton open.")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--record", action="store_true", help="Open the collector, then train after it closes.")
    parser.add_argument("--use-all-train", action="store_true")
    parser.add_argument("--replace-lock", action="store_true")
    parser.add_argument("--allow-deviation", action="store_true")
    parser.add_argument("--sessions-root", default="")
    parser.add_argument("--models-root", default="")
    parser.add_argument("--results-root", default="")
    args = parser.parse_args(argv)
    if args.record:
        from scripts.acquisition.ui import main as acquire

        acquire()
    sessions_root = Path(args.sessions_root) if args.sessions_root else SESSIONS_ROOT
    models_root = Path(args.models_root) if args.models_root else MODELS_ROOT
    results_root = Path(args.results_root) if args.results_root else RESULTS_ROOT
    try:
        payload = train_participant(
            args.participant,
            sessions_root=sessions_root,
            models_root=models_root,
            use_all=args.use_all_train,
            replace_lock=args.replace_lock,
            allow_deviation=args.allow_deviation,
        )
        print(f"Locked {payload['locked_model']} from {', '.join(payload['train_sessions'])}.")
        result = evaluate_participant(
            args.participant,
            sessions_root=sessions_root,
            models_root=models_root,
            results_root=results_root,
            allow_deviation=args.allow_deviation,
        )
        if result["headline_balanced_accuracy"] is None:
            print(result["note"])
        else:
            print(
                "Official pair balanced accuracy "
                f"{result['headline_balanced_accuracy']:.3f} with the saved Euclidean alignment."
            )
            if result.get("headline_balanced_accuracy_ea") is not None:
                print(
                    "Test session realigned on its own trials: "
                    f"{result['headline_balanced_accuracy_ea']:.3f}. "
                    "The menu uses the tuned tangent-space SVM after Euclidean alignment."
                )
        try:
            curve = calibration_for_participant(
                args.participant,
                sessions_root=sessions_root,
                results_root=results_root,
                allow_deviation=args.allow_deviation,
            )
            print(f"Wrote {curve['path']}.")
        except TrainingError as exc:
            print(exc)
    except TrainingError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
