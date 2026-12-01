"""Score one person's official pair. Running with no ID does not pool people."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from scripts.common.config import MODELS_ROOT, RESULTS_ROOT, SESSIONS_ROOT, TASKS
from scripts.common.participants import list_participant_ids
from scripts.preprocessing.epoch_trials import annotate_and_epoch
from scripts.preprocessing.euclidean_alignment import apply_alignment, control_window, euclidean_align, reference_matrix
from scripts.training.models import MODEL_NAMES, TrainingError, build_pipeline
from scripts.training.selection import acquisition_signature, fit_reason, heldout_reason, load_records, official_pair
from scripts.training.eyes_model import EYES_MODEL, alpha_features, build_eyes_pipeline
from scripts.training.train_subject_specific import lock_directory, publish_heldout_result, train_participant

# A day's alignment reference is computed from its first trials only (labels unused)
# and those trials are not scored. This is the "short unlabeled block at the start of
# the day" the demo can actually do; aligning on all trials of the day is transductive.
CALIBRATION_TRIALS = 10


def results_filename(task: str = "imagery") -> str:
    return "official_pair.json" if task == "imagery" else f"{task}_official_pair.json"


def days_filename(task: str = "imagery") -> str:
    return "heldout_days.json" if task == "imagery" else f"{task}_heldout_days.json"


def roster_text(sessions_root: Path | None = None) -> str:
    root = sessions_root or SESSIONS_ROOT
    ids = list_participant_ids(root)
    if not ids:
        return "No participants yet."
    lines = ["participant  sessions  " + "  ".join(f"{task}_train/test" for task in TASKS)]
    for participant_id in ids:
        records = load_records(participant_id, root)
        cells = []
        for task in TASKS:
            trains = sum(1 for record in records if fit_reason(record, task=task) == "")
            tests = sum(1 for record in records if heldout_reason(record, task=task) == "")
            cells.append(f"{f'{trains}/{tests}':<{len(task) + 11}}")
        lines.append(f"{participant_id:<12} {len(records):<9} " + "  ".join(cells))
    return "\n".join(lines)


def _artifact_count(session_dir: Path) -> tuple[int, int]:
    import csv

    with (session_dir / "events.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("condition") in ("FISTS", "FEET")]
    flagged = sum(1 for row in rows if str(row.get("artifact_flag")).lower() == "true")
    return flagged, len(rows)


def _created_after(lock: dict, heldout) -> bool:
    """True when the lock's creation time is later than the held-out session's start."""
    from datetime import datetime

    try:
        created = datetime.fromisoformat(str(lock.get("created", "")))
        recorded = datetime.strptime(heldout.path.name[:19], "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return False
    return created > recorded


def fit_ea_scores(
    x_train, y_train, x_test, y_test, include_eyes: bool = False, calib_trials: int | None = None
) -> dict:
    """Refit each model on session-aligned train trials and score the aligned test.

    The train covariance uses only the train session. The test covariance uses
    only the test session. Neither uses class labels. The saved lock is not written.
    With ``calib_trials``, ``primary_ea_calib`` aligns the test session on its first
    ``calib_trials`` trials only and scores the trials after them.
    """
    y_train = np.asarray(y_train, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    train_aligned = euclidean_align(x_train)
    test_aligned = euclidean_align(x_test)
    test_control = control_window(test_aligned)
    calib = _calibration_split(x_test, y_test, calib_trials)
    import mne

    previous = mne.set_log_level("ERROR", return_old_level=True)
    scores = {}
    try:
        for name in MODEL_NAMES:
            try:
                pipeline = build_pipeline(name)
                pipeline.fit(train_aligned, y_train)
                scores[name] = {
                    "primary_ea": float(balanced_accuracy_score(y_test, pipeline.predict(test_aligned))),
                    "control_ea": float(balanced_accuracy_score(y_test, pipeline.predict(test_control))),
                }
                if calib is not None:
                    rest_x, rest_y = calib
                    scores[name]["primary_ea_calib"] = float(balanced_accuracy_score(rest_y, pipeline.predict(rest_x)))
            except (TypeError, AttributeError, ImportError, KeyboardInterrupt):
                raise
            except Exception:
                continue
        if include_eyes:
            # The eyes feature starts at 1.0 s, so there is no separate control window.
            pipeline = build_eyes_pipeline().fit(alpha_features(train_aligned), y_train)
            scores[EYES_MODEL] = {
                "primary_ea": float(balanced_accuracy_score(y_test, pipeline.predict(alpha_features(test_aligned))))
            }
            if calib is not None:
                rest_x, rest_y = calib
                scores[EYES_MODEL]["primary_ea_calib"] = float(
                    balanced_accuracy_score(rest_y, pipeline.predict(alpha_features(rest_x)))
                )
    finally:
        mne.set_log_level(previous)
    return scores


def _calibration_split(x_test, y_test, calib_trials: int | None):
    """Align on the first ``calib_trials`` trials (time order, labels unused) and return
    the aligned remaining trials with their labels. None when there are too few trials."""
    if not calib_trials:
        return None
    x_test = np.asarray(x_test, dtype=np.float64)
    if x_test.shape[0] <= calib_trials + 1:
        return None
    reference = reference_matrix(x_test[:calib_trials])
    rest_y = np.asarray(y_test, dtype=int)[calib_trials:]
    if len(np.unique(rest_y)) < 2:
        return None
    return apply_alignment(x_test[calib_trials:], reference), rest_y


def _score_saved(
    model_dir: Path, participant_id: str, x_primary, x_control, y, realign=None, calib_trials: int | None = None
) -> dict:
    """Score every saved model. With realign, the held-out session's own R^{-1/2} replaces
    the training alignment for the main score; the training-alignment score is kept beside it.
    With ``calib_trials``, a model that carries an alignment is also scored with the reference
    taken from the first ``calib_trials`` trials only, on the trials after them (``primary_calib``)."""
    scores = {}
    y = np.asarray(y, dtype=int)
    for name in ("csp_lda", "tangent_svm", "mdm", EYES_MODEL):
        path = model_dir / f"{name}.joblib"
        if not path.exists():
            continue
        if path.resolve().parent != model_dir.resolve():
            raise TrainingError("Refusing to load a model from outside this participant's folder.")
        decoder = joblib.load(path)
        if getattr(decoder, "participant_id", "") != participant_id:
            raise TrainingError("A saved model belongs to a different participant.")
        saved_alignment = getattr(decoder, "alignment", None)
        predicted = decoder.predict_labels(x_primary)
        trained = float(balanced_accuracy_score(y, predicted))
        scores[name] = {"primary": trained, "n_correct_primary": int(np.sum(predicted == y))}
        if realign is not None:
            scores[name]["primary_train_alignment"] = trained
            decoder.alignment = realign
            predicted = decoder.predict_labels(x_primary)
            scores[name]["primary"] = float(balanced_accuracy_score(y, predicted))
            scores[name]["n_correct_primary"] = int(np.sum(predicted == y))
        # The eyes feature already starts at 1.0 s, so it has no separate control window.
        if name != EYES_MODEL:
            scores[name]["control"] = float(balanced_accuracy_score(y, decoder.predict_labels(x_control)))
        if saved_alignment is not None and calib_trials and len(y) > calib_trials + 1:
            decoder.alignment = reference_matrix(np.asarray(x_primary)[:calib_trials])
            rest_y = y[calib_trials:]
            rest_pred = decoder.predict_labels(np.asarray(x_primary)[calib_trials:])
            scores[name]["primary_calib"] = float(balanced_accuracy_score(rest_y, rest_pred))
            scores[name]["n_correct_calib"] = int(np.sum(rest_pred == rest_y))
            scores[name]["n_scored_calib"] = int(len(rest_y))
    return scores


def evaluate_participant(
    participant_id: str,
    *,
    sessions_root: Path | None = None,
    models_root: Path | None = None,
    results_root: Path | None = None,
    allow_deviation: bool = False,
    task: str = "imagery",
    lock_dir: Path | None = None,
    calib_trials: int = CALIBRATION_TRIALS,
) -> dict:
    """Score the official pair and every later-day held-out session.

    The official pair (earliest later day) is written to ``official_pair.json`` as before.
    Every later day is added to the per-day ledger (``heldout_days.json``), keyed by lock
    and session, so a day scored by an earlier lock keeps its number when the lock changes.
    With ``lock_dir`` (for example an archived lock), only the ledger is updated.
    """
    if task not in TASKS:
        raise TrainingError(f"Unknown task {task}.")
    records = load_records(participant_id, sessions_root)
    pair = official_pair(records, allow_deviation=allow_deviation, task=task)
    model_root = Path(lock_dir) if lock_dir is not None else lock_directory(participant_id, task, models_root)
    lock_path = model_root / "lock.json"
    trained_now = not lock_path.exists() and lock_dir is None
    if trained_now:
        train_participant(
            participant_id,
            sessions_root=sessions_root,
            models_root=models_root,
            allow_deviation=allow_deviation,
            use_all=False,
            task=task,
        )
    if not lock_path.exists():
        raise TrainingError(f"No locked model for {participant_id}.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("participant_id") != participant_id:
        raise TrainingError("The lock file belongs to a different participant.")
    result = {
        "participant_id": participant_id,
        "task": task,
        "label": "official_pair",
        "train_session": None if pair["train"] is None else pair["train"].path.name,
        "heldout_session": None if pair["heldout"] is None else pair["heldout"].path.name,
        "same_day_holdout": None if pair["same_day_holdout"] is None else pair["same_day_holdout"].path.name,
        "protocols_matched": pair["protocols_matched"],
        "warnings": pair["warnings"],
        "additional": pair["additional"],
        "locked_model": lock["locked_model"],
        "headline_balanced_accuracy": None,
        "headline_control_balanced_accuracy": None,
        "headline_balanced_accuracy_ea": None,
        "headline_control_balanced_accuracy_ea": None,
        "models": {},
        "alignment_note": (
            "Euclidean alignment follows notebook 11 section D1: unsupervised, "
            "covariance X X^T / n_times, relative ridge 1e-6. The train session and "
            "the held-out session are aligned separately, without class labels. "
            "The locked model is the tuned tangent-space SVM. Its saved reference, "
            "fit on the training session only, is applied to a new session."
        ),
        "artifact_trials": 0,
        "trials_scored": 0,
        "trials_removed": 0,
        "note": "This subject-specific score is not the PhysioNet cross-subject number.",
    }
    if pair["heldout"] is None:
        result["note"] = "No later-day held-out session. No personal accuracy is claimed."
    else:
        epochs = annotate_and_epoch(pair["heldout"].path, processed_root=None)
        flagged, cues = _artifact_count(pair["heldout"].path)
        result["artifact_trials"] = flagged
        result["trials_scored"] = int(len(epochs["y"]))
        result["trials_removed"] = 0
        if result["trials_scored"] != cues:
            raise TrainingError("Scoring dropped a cue trial.")
        realign = reference_matrix(epochs["X_primary"]) if lock.get("realign_per_session") else None
        result["models"] = _score_saved(
            model_root,
            participant_id,
            epochs["X_primary"],
            epochs["X_control"],
            epochs["y"],
            realign=realign,
            calib_trials=calib_trials,
        )
        result["realigned_on_heldout"] = realign is not None
        result["lock_created_after_heldout"] = (not trained_now) and _created_after(lock, pair["heldout"])
        if result["lock_created_after_heldout"]:
            result["warnings"].append(
                "The lock was created after this held-out session was recorded, so this score is not a "
                "clean headline. Record a new later-day held-out session to test this lock."
            )
        if pair["train"] is not None:
            train_epochs = annotate_and_epoch(pair["train"].path, processed_root=None)
            ea_scores = fit_ea_scores(
                train_epochs["X_primary"],
                train_epochs["y"],
                epochs["X_primary"],
                epochs["y"],
                include_eyes=task == "eyes",
                calib_trials=calib_trials,
            )
            for name, scores in ea_scores.items():
                result["models"].setdefault(name, {}).update(scores)
        locked = result["models"].get(lock["locked_model"])
        if locked:
            result["headline_balanced_accuracy"] = locked.get("primary")
            result["headline_control_balanced_accuracy"] = locked.get("control")
            result["headline_balanced_accuracy_ea"] = locked.get("primary_ea")
            result["headline_control_balanced_accuracy_ea"] = locked.get("control_ea")
    if result.get("realigned_on_heldout"):
        result["alignment_note"] = (
            "The lock was trained on the Euclidean-aligned training session and chosen by that session's "
            "own cross-validation. The headline applies the saved models to the held-out session aligned "
            "on its own trials (notebook 11 D1, labels unused), as the demo does after a same-day realign. "
            "primary_train_alignment keeps the training session's alignment instead. The _ea fields refit "
            "on the train session and are secondary."
        )
    elif task == "eyes":
        result["alignment_note"] = (
            "The locked eyes model uses no alignment; that is the headline. The _ea fields refit each "
            "model on the Euclidean-aligned train session and score the held-out session aligned on its "
            "own trials (notebook 11 D1, no labels). They are secondary."
        )
    result["calibration_trials"] = calib_trials
    results_dir = (results_root or RESULTS_ROOT) / participant_id
    days = [
        _score_day(record, pair["train"], model_root, participant_id, lock, trained_now, calib_trials)
        for record in pair.get("later", [])
    ]
    original = lock_path.read_bytes()
    ledger = _update_ledger(results_dir / days_filename(task), participant_id, task, lock, days)
    result["heldout_days"] = days
    result["heldout_days_summary"] = ledger["summary"]
    if lock_path.read_bytes() != original:
        raise TrainingError("Scoring the held-out days changed the lock file.")
    if lock_dir is not None:
        return result
    return publish_heldout_result(lock_path, results_dir / results_filename(task), result)


def _score_day(record, train, model_root: Path, participant_id: str, lock: dict, trained_now: bool, calib_trials: int) -> dict:
    """One later-day held-out session scored by the saved lock. Clean only when the lock
    was created before the session was recorded."""
    epochs = annotate_and_epoch(record.path, processed_root=None)
    flagged, cues = _artifact_count(record.path)
    if int(len(epochs["y"])) != cues:
        raise TrainingError("Scoring dropped a cue trial.")
    realign = reference_matrix(epochs["X_primary"]) if lock.get("realign_per_session") else None
    scores = _score_saved(
        model_root, participant_id, epochs["X_primary"], epochs["X_control"], epochs["y"],
        realign=realign, calib_trials=calib_trials,
    )
    locked = scores.get(lock["locked_model"], {})
    after = (not trained_now) and _created_after(lock, record)
    return {
        "session": record.path.name,
        "date": record.calendar_date,
        "locked_model": lock["locked_model"],
        "lock_created": lock.get("created"),
        "clean": not after,
        "lock_created_after_heldout": after,
        "protocols_matched": train is not None and acquisition_signature(train.meta) == acquisition_signature(record.meta),
        "n_trials": int(len(epochs["y"])),
        "artifact_trials": flagged,
        "balanced_accuracy": locked.get("primary"),
        "n_correct": locked.get("n_correct_primary"),
        "realigned_on_heldout": realign is not None,
        "balanced_accuracy_train_alignment": locked.get("primary_train_alignment"),
        "calibration_trials": calib_trials if "primary_calib" in locked else None,
        "balanced_accuracy_calibration_block": locked.get("primary_calib"),
        "n_correct_calibration_block": locked.get("n_correct_calib"),
        "n_scored_calibration_block": locked.get("n_scored_calib"),
        "control_balanced_accuracy": locked.get("control"),
    }


def _update_ledger(path: Path, participant_id: str, task: str, lock: dict, days: list[dict]) -> dict:
    """Merge this lock's day scores into the ledger. Entries from other locks are kept."""
    entries = []
    if path.exists():
        entries = json.loads(path.read_text(encoding="utf-8")).get("entries", [])
    fresh = {(day["lock_created"], day["locked_model"], day["session"]) for day in days}
    entries = [entry for entry in entries if (entry.get("lock_created"), entry.get("locked_model"), entry.get("session")) not in fresh]
    entries.extend(days)
    entries.sort(key=lambda entry: (str(entry.get("lock_created")), str(entry.get("session"))))
    summary = {}
    for entry in entries:
        key = f"{entry.get('locked_model')} @ {entry.get('lock_created')}"
        item = summary.setdefault(key, {"days": 0, "clean_days": 0, "clean_correct": 0, "clean_trials": 0, "clean_balanced_accuracy": []})
        item["days"] += 1
        if entry.get("clean") and entry.get("n_correct") is not None:
            item["clean_days"] += 1
            item["clean_correct"] += int(entry["n_correct"])
            item["clean_trials"] += int(entry["n_trials"])
            item["clean_balanced_accuracy"].append(entry["balanced_accuracy"])
    for item in summary.values():
        values = item.pop("clean_balanced_accuracy")
        item["clean_mean_balanced_accuracy"] = float(np.mean(values)) if values else None
        item["clean_pooled_accuracy"] = item["clean_correct"] / item["clean_trials"] if item["clean_trials"] else None
    ledger = {
        "participant_id": participant_id,
        "task": task,
        "note": (
            "One entry per later-day held-out session per lock. Only entries with clean true (lock made "
            "before the session was recorded) are headline numbers. balanced_accuracy for a realign lock "
            "aligns the day on all of its own trials; balanced_accuracy_calibration_block aligns on the first "
            "calibration_trials only and scores the rest."
        ),
        "entries": entries,
        "summary": summary,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return ledger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score one participant's official train/test pair.")
    parser.add_argument("--participant", default="")
    parser.add_argument("--task", choices=TASKS, default="imagery")
    parser.add_argument("--allow-deviation", action="store_true")
    parser.add_argument("--sessions-root", default="")
    parser.add_argument("--models-root", default="")
    parser.add_argument("--results-root", default="")
    parser.add_argument(
        "--lock-dir",
        default="",
        help="Score this lock folder (for example an archived lock) on every later day; updates only the per-day ledger",
    )
    parser.add_argument(
        "--calibration-trials",
        type=int,
        default=CALIBRATION_TRIALS,
        help="Trials at the start of each held-out day used only to compute that day's alignment",
    )
    args = parser.parse_args(argv)
    sessions_root = Path(args.sessions_root) if args.sessions_root else SESSIONS_ROOT
    if not args.participant:
        print(roster_text(sessions_root))
        return 0
    result = evaluate_participant(
        args.participant,
        sessions_root=sessions_root,
        models_root=Path(args.models_root) if args.models_root else MODELS_ROOT,
        results_root=Path(args.results_root) if args.results_root else RESULTS_ROOT,
        allow_deviation=args.allow_deviation,
        task=args.task,
        lock_dir=Path(args.lock_dir) if args.lock_dir else None,
        calib_trials=args.calibration_trials,
    )
    for day in result.get("heldout_days", []):
        tag = "clean" if day["clean"] else "NOT clean (lock made after this day)"
        line = f"Held-out day {day['session']}: {day['balanced_accuracy']:.3f} ({day['n_correct']}/{day['n_trials']}), {tag}"
        if day.get("balanced_accuracy_calibration_block") is not None:
            line += (
                f"; aligned on first {day['calibration_trials']} trials only: "
                f"{day['balanced_accuracy_calibration_block']:.3f} "
                f"({day['n_correct_calibration_block']}/{day['n_scored_calibration_block']})"
            )
        print(line)
    if args.lock_dir:
        return 0
    for warning in result["warnings"]:
        print(warning)
    if result["headline_balanced_accuracy"] is None:
        print(result["note"])
    else:
        matched = "Protocols matched." if result["protocols_matched"] else "Protocols were not matched."
        if result.get("realigned_on_heldout"):
            how = "with the held-out day aligned on its own unlabeled trials"
        else:
            how = "with the saved Euclidean alignment"
        print(
            f"Headline ({result['locked_model']}) balanced accuracy "
            f"{result['headline_balanced_accuracy']:.3f} {how}. {matched}"
        )
        locked = result["models"].get(result["locked_model"], {})
        if result.get("realigned_on_heldout") and locked.get("primary_train_alignment") is not None:
            print(f"With the training day's alignment instead: {locked['primary_train_alignment']:.3f}.")
        elif result.get("headline_balanced_accuracy_ea") is not None:
            print(
                f"Test session realigned on its own trials: "
                f"{result['headline_balanced_accuracy_ea']:.3f}. "
                "The held-out day did not choose the model."
            )
        if result.get("lock_created_after_heldout"):
            print("Not a clean headline: this lock was made after the held-out session was recorded.")
        print(
            f"Flagged trials: {result['artifact_trials']} of {result['trials_scored']} "
            "(none removed)."
        )
    if result["same_day_holdout"]:
        print(f"Same-day holdout {result['same_day_holdout']} is not the next-day score.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
