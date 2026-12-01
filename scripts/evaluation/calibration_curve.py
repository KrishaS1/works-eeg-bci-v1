"""How many personal labels the two demo-eligible families need.

Fits on the first 10, 20, and 40 trials per class from the official train
session, in time order, and scores the whole later-day session. The zero-trial
point is a separate panel and is omitted from the main curve.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from scripts.common.config import RESULTS_ROOT, SESSIONS_ROOT
from scripts.evaluation.foundation.adapter import adapter_status
from scripts.preprocessing.epoch_trials import annotate_and_epoch
from scripts.preprocessing.euclidean_alignment import euclidean_align
from scripts.training.models import build_pipeline, first_n_per_class
from scripts.training.selection import load_records, official_pair
from scripts.training.train_subject_specific import TrainingError


CURVE_MODELS = ("csp_lda", "tangent_svm")
CURVE_COUNTS = (10, 20, 40)


def score_curve(x_train, y_train, x_test, y_test, counts=CURVE_COUNTS, models=CURVE_MODELS) -> list[dict]:
    """Each point is scored without alignment and with per-session Euclidean alignment.

    At n labels per class, the train alignment uses only those trials. The test
    alignment uses every test trial and no labels.
    """
    import mne

    rows = []
    y_train = np.asarray(y_train, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    previous = mne.set_log_level("ERROR", return_old_level=True)
    try:
        test_aligned = euclidean_align(x_test) if len(y_test) >= 2 else None
        for count in counts:
            index = first_n_per_class(y_train, count)
            if index is None:
                continue
            subsets = [("none", x_train[index], x_test)]
            if test_aligned is not None:
                subsets.append(("euclidean", euclidean_align(x_train[index]), test_aligned))
            for alignment, train_subset, test_subset in subsets:
                for name in models:
                    pipeline = build_pipeline(name)
                    pipeline.fit(train_subset, y_train[index])
                    predicted = pipeline.predict(test_subset)
                    rows.append(
                        {
                            "n_per_class": int(count),
                            "model": name,
                            "window": "primary",
                            "alignment": alignment,
                            "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
                            "n_test": int(len(y_test)),
                        }
                    )
    finally:
        mne.set_log_level(previous)
    return rows


def write_curve(participant_id: str, rows: list[dict], zero_trial: dict, results_root: Path) -> Path:
    folder = results_root / participant_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "calibration_curve.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["participant_id", "n_per_class", "model", "window", "alignment", "balanced_accuracy", "n_test"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({"participant_id": participant_id, **row})
    (folder / "zero_trial.json").write_text(json.dumps(zero_trial, indent=2), encoding="utf-8")
    return path


def calibration_for_participant(
    participant_id: str,
    *,
    sessions_root: Path | None = None,
    results_root: Path | None = None,
    allow_deviation: bool = False,
) -> dict:
    records = load_records(participant_id, sessions_root)
    pair = official_pair(records, allow_deviation=allow_deviation)
    results = results_root or RESULTS_ROOT
    zero_trial = adapter_status(results)
    zero_trial["caption"] = "PhysioNet-to-Cyton domain shift. Not part of the main personal-label curve."
    if pair["train"] is None or pair["heldout"] is None:
        raise TrainingError("The 10/20/40 curve needs the official train session and a later-day test.")
    train = annotate_and_epoch(pair["train"].path, processed_root=None)
    test = annotate_and_epoch(pair["heldout"].path, processed_root=None)
    rows = score_curve(train["X_primary"], train["y"], test["X_primary"], test["y"])
    path = write_curve(participant_id, rows, zero_trial, results)
    return {"curve": rows, "zero_trial": zero_trial, "path": str(path), "warnings": pair["warnings"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Personal-label curve for one participant.")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--allow-deviation", action="store_true")
    parser.add_argument("--sessions-root", default="")
    parser.add_argument("--results-root", default="")
    args = parser.parse_args(argv)
    try:
        payload = calibration_for_participant(
            args.participant,
            sessions_root=Path(args.sessions_root) if args.sessions_root else SESSIONS_ROOT,
            results_root=Path(args.results_root) if args.results_root else RESULTS_ROOT,
            allow_deviation=args.allow_deviation,
        )
    except TrainingError as exc:
        print(exc)
        return 1
    print(f"Wrote {payload['path']}")
    for warning in payload["warnings"]:
        print(warning)
    print("The zero-trial panel is separate and is not in the main curve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
