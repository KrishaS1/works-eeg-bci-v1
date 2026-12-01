"""Lock a subject-specific model from eligible train sessions only.

The default fit uses the earliest eligible train session. It does not read a
held-out session, and it does not read another participant's folders. The lock
is the writeup's tuned tangent-space SVM after Euclidean alignment.

--task eyes fits the eyes closed/open alpha switch instead, from eyes-task train
sessions only, and writes it to models/subject_specific/<ID>/eyes/. The imagery
lock is not touched.

--task hand_arithmetic fits RIGHT HAND vs SUBTRACT (chosen at Gate 2, WP4) with the
WP3 c1 pipeline, the same tuned tangent SVM on the -0.5-4.0 s epoch, and writes it
to models/subject_specific/<ID>/hand_arithmetic/. Like eyes, that lock is realigned
on each day's own unlabeled trials (scripts.demo.realign).

For a realigned task, --use-all-train aligns every train day on its own reference
before pooling. The decoder keeps the latest train day's matrix as the fallback.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from scripts.common.config import MODELS_ROOT, REALIGN_TASKS, SESSIONS_ROOT, TASKS, load_demo, task_cue_labels
from scripts.preprocessing.epoch_trials import annotate_and_epoch
from scripts.training.eyes_model import EYES_MODEL, fit_eyes_model
from scripts.training.models import CLASS_NAMES, MODEL_NAMES, PIPELINE_NAMES, TrainingError, fit_models
from scripts.training.selection import (
    demo_refit_sessions,
    headline_sessions,
    load_records,
    official_pair,
    require_date,
)


def _stack(sessions, processed_root: Path | None) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Epochs of every train session, in time order, with a train-day index per trial."""
    parts_x = []
    parts_y = []
    parts_g = []
    seed = 0
    for day, record in enumerate(sorted(sessions, key=lambda item: item.sort_key)):
        epochs = annotate_and_epoch(record.path, processed_root=processed_root)
        if epochs["n_cues"] == 0 or len(epochs["y"]) != epochs["n_cues"]:
            raise TrainingError(f"{record.path.name} did not yield one epoch per cue.")
        parts_x.append(epochs["X_primary"])
        parts_y.append(epochs["y"])
        parts_g.append(np.full(len(epochs["y"]), day, dtype=int))
        seed = seed or int(record.meta.get("master_seed") or 0)
    return np.concatenate(parts_x), np.concatenate(parts_y), seed or 1, np.concatenate(parts_g)


def _write_decoders(directory: Path, decoders: dict) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in (*MODEL_NAMES, EYES_MODEL):
        decoder = decoders.get(name)
        if decoder is None:
            continue
        filename = f"{name}.joblib"
        target = directory / filename
        if target.resolve().parent != directory.resolve():
            raise TrainingError("Refusing to write a model outside the participant folder.")
        joblib.dump(decoder, target)
        files[name] = filename
    return files


def lock_directory(participant_id: str, task: str = "imagery", models_root: Path | None = None) -> Path:
    """The imagery lock stays at the participant root. Other tasks get a subfolder."""
    root = (models_root or MODELS_ROOT) / participant_id
    return root if task == "imagery" else root / task


def _sidecar(participant_id: str, fitted: dict, sessions, pair: dict, model_files: dict, task: str = "imagery") -> dict:
    train = pair["train"]
    heldout = pair["heldout"]
    if task == "eyes":
        note = (
            "Eyes closed vs open. Every candidate is Euclidean-aligned; the winner is the best "
            "training-session repeated CV (write-up model preferred on a tie). Each later day is "
            "realigned on its own unlabeled trials. A fail-safe switch, not motor imagery. "
            "within_session_debug is not the headline score."
        )
    elif task == "hand_arithmetic":
        note = (
            "RIGHT HAND (FISTS slot, code 0) vs SUBTRACT (FEET slot, code 1), chosen at Gate 2. "
            "WP3 c1 pipeline: tuned tangent-space SVM after Euclidean alignment on the -0.5-4.0 s "
            "epoch. Each later day is realigned on its own unlabeled trials; several train days are "
            "each aligned on their own reference before pooling. within_session_debug is not the "
            "headline score."
        )
    else:
        note = (
            "The menu uses the tuned tangent-space SVM after Euclidean alignment, "
            "the highest 8-channel result of the PhysioNet study (notebook 11). "
            "within_session_debug is not the headline score."
        )
    return {
        "participant_id": participant_id,
        "task": task,
        "locked_model": fitted["winner"],
        "class_names": list(CLASS_NAMES),
        "cue_labels": task_cue_labels(task),
        "within_session_debug": fitted["scores"],
        "inner_cv": fitted["scores"],
        "failed_models": fitted["failed"],
        "threshold": fitted["threshold"],
        "threshold_source": fitted["threshold_source"],
        "threshold_from_curve": fitted.get("threshold_from_curve", fitted["threshold"]),
        "coverage_curve": fitted["coverage_curve"],
        "train_sessions": [record.path.name for record in sorted(sessions, key=lambda item: item.sort_key)],
        "official_pair": {
            "train": None if train is None else train.path.name,
            "heldout": None if heldout is None else heldout.path.name,
            "protocols_matched": pair["protocols_matched"],
            "warnings": pair["warnings"],
        },
        "model_files": model_files,
        "alignment": fitted.get("alignment", "euclidean"),
        "realign_per_session": bool(fitted.get("realign_per_session", False)),
        "pipeline_name": fitted.get("pipeline_name", "writeup_v1_tuned_tangent_svm"),
        # The matrix on the decoder when no same-day realignment exists: the latest train day.
        "fallback_alignment_session": sorted(sessions, key=lambda item: item.sort_key)[-1].path.name,
        "svm_params": fitted.get("svm_params", {}),
        "created": datetime.now().isoformat(timespec="seconds"),
        "note": note,
    }


def train_participant(
    participant_id: str,
    *,
    sessions_root: Path | None = None,
    models_root: Path | None = None,
    processed_root: Path | None = None,
    use_all: bool = False,
    replace_lock: bool = False,
    allow_deviation: bool = False,
    as_of: str | None = None,
    task: str = "imagery",
    threshold: float | None = None,
) -> dict:
    if task not in TASKS:
        raise TrainingError(f"Unknown task {task}.")
    if threshold is not None and not 0.5 < float(threshold) < 1.0:
        raise TrainingError("A manual threshold must be above 0.50 and below 1.00.")
    records = load_records(participant_id, sessions_root)
    pair = official_pair(records, allow_deviation=allow_deviation, task=task)
    if use_all and not replace_lock:
        sessions = demo_refit_sessions(
            records, require_date(as_of or datetime.now().date().isoformat()), allow_deviation=allow_deviation, task=task
        )
        destination_name = "demo_refit"
    else:
        sessions = headline_sessions(records, use_all=use_all and replace_lock, allow_deviation=allow_deviation, task=task)
        destination_name = ""
    if not sessions:
        raise TrainingError(f"No eligible {task} train session for {participant_id}.")
    if any(record.meta.get("session_role") != "train" for record in sessions):
        raise TrainingError("A held-out session was offered to the fitter.")
    x_train, y_train, seed, days = _stack(sessions, processed_root)
    abstain_default = float(load_demo()["default_abstain_threshold"])
    # A realigned task aligns each train day on its own reference before pooling.
    groups = days if task in REALIGN_TASKS and len(sessions) > 1 else None
    if task == "eyes":
        fitted = fit_eyes_model(x_train, y_train, participant_id, seed, abstain_default=abstain_default, groups=groups)
    else:
        fitted = fit_models(
            x_train, y_train, participant_id, seed,
            abstain_default=abstain_default, groups=groups, pipeline_name=PIPELINE_NAMES[task],
        )
        fitted["realign_per_session"] = task in REALIGN_TASKS
    if threshold is not None:
        # Chosen by a person from the training coverage curve, never from a held-out day.
        fitted["threshold_from_curve"] = fitted["threshold"]
        fitted["threshold"] = float(threshold)
        fitted["threshold_source"] = "manual"
    root = lock_directory(participant_id, task, models_root)
    directory = root / destination_name if destination_name else root
    model_files = _write_decoders(directory, fitted["decoders"])
    payload = _sidecar(participant_id, fitted, sessions, pair, model_files, task)
    lock_path = directory / "lock.json"
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def publish_heldout_result(lock_path: Path, results_path: Path, body: dict) -> dict:
    """Write a held-out result without changing the lock that named the winner."""
    original = lock_path.read_bytes()
    payload = json.loads(original.decode("utf-8"))
    body = dict(body)
    body["participant_id"] = payload["participant_id"]
    body["locked_model"] = payload["locked_model"]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    if lock_path.read_bytes() != original:
        lock_path.write_bytes(original)
        raise TrainingError("Scoring the held-out session changed the lock file.")
    return body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lock a subject-specific model.")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--task", choices=TASKS, default="imagery", help="imagery (fists vs feet), eyes (closed vs open) or hand_arithmetic (right hand vs subtract)")
    parser.add_argument("--use-all-train", action="store_true")
    parser.add_argument("--replace-lock", action="store_true")
    parser.add_argument("--allow-deviation", action="store_true")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Abstain threshold set by hand instead of the coverage-curve choice (0.5-1.0, recorded as manual)",
    )
    parser.add_argument("--as-of", default="")
    parser.add_argument("--sessions-root", default="")
    parser.add_argument("--models-root", default="")
    args = parser.parse_args(argv)
    if args.replace_lock and not args.use_all_train:
        raise SystemExit("--replace-lock is only used together with --use-all-train.")
    payload = train_participant(
        args.participant,
        sessions_root=Path(args.sessions_root) if args.sessions_root else SESSIONS_ROOT,
        models_root=Path(args.models_root) if args.models_root else MODELS_ROOT,
        use_all=args.use_all_train,
        replace_lock=args.replace_lock,
        allow_deviation=args.allow_deviation,
        as_of=args.as_of or None,
        task=args.task,
        threshold=args.threshold,
    )
    print(
        f"Locked {payload['locked_model']} for {payload['participant_id']} "
        f"from {', '.join(payload['train_sessions'])}."
    )
    print("Within-session CV is debug only and is not the headline score.")
    if payload["threshold_source"] == "manual":
        print(
            f"Abstain threshold {payload['threshold']} set by hand "
            f"(the coverage curve chose {payload['threshold_from_curve']})."
        )
    elif payload["threshold_source"] == "default_aggressive":
        print(f"Abstain threshold {payload['threshold']} (no usable coverage curve yet).")
    else:
        print(f"Abstain threshold {payload['threshold']} from the training coverage curve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
