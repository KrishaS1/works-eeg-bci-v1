"""Per-day Euclidean alignment for a lock that asks for it (eyes, hand_arithmetic).

Record a short session first (for example the eyes cue set, Debug preset, role
Pilot). This reads its cue epochs, ignores their labels, and saves R^{-1/2}
beside the lock as realign.json. The demo uses it only on the same calendar day
it was recorded; on any other day it falls back to the training session's
alignment and says so.

    python -m scripts.demo.realign --participant S01 --task eyes --session data/openbci/sessions/S01/<date_time>
    python -m scripts.demo.realign --participant S01 --task hand_arithmetic --session data/openbci/sessions/S01/<date_time>
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.common.config import MODELS_ROOT, TASKS, normalize_participant_id, session_task
from scripts.preprocessing.epoch_trials import annotate_and_epoch
from scripts.preprocessing.euclidean_alignment import reference_matrix
from scripts.training.models import TrainingError
from scripts.training.train_subject_specific import lock_directory

MIN_TRIALS = 10
REALIGN_FILE = "realign.json"


def session_date(session_dir: Path, meta: dict) -> str:
    return str(meta.get("date") or session_dir.name)[:10]


def write_realignment(
    participant_id: str,
    task: str,
    session_dir: Path,
    models_root: Path | None = None,
) -> dict:
    participant_id = normalize_participant_id(participant_id)
    session_dir = Path(session_dir)
    meta = json.loads((session_dir / "session_metadata.json").read_text(encoding="utf-8"))
    if meta.get("participant_id") != participant_id:
        raise TrainingError("That session belongs to a different participant.")
    if session_task(meta) != task:
        raise TrainingError(f"That session is the {session_task(meta)} task, not {task}.")
    if meta.get("synthetic"):
        raise TrainingError("A synthetic session cannot set a real alignment.")
    directory = lock_directory(participant_id, task, models_root)
    lock_path = directory / "lock.json"
    if not lock_path.exists():
        raise TrainingError(f"No {task} lock for {participant_id}. Train first.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if not lock.get("realign_per_session"):
        raise TrainingError("This lock does not use per-session alignment.")
    if session_dir.name in lock.get("train_sessions", []):
        raise TrainingError("That is the training session. Its alignment is already in the lock.")
    epochs = annotate_and_epoch(session_dir, processed_root=None)
    trials = epochs["X_primary"]
    if trials.shape[0] < MIN_TRIALS:
        raise TrainingError(f"Need at least {MIN_TRIALS} cue trials to realign; found {trials.shape[0]}.")
    # Labels are not an input: reference_matrix sees only the epochs.
    matrix = reference_matrix(trials)
    payload = {
        "participant_id": participant_id,
        "task": task,
        "session": session_dir.name,
        "session_date": session_date(session_dir, meta),
        "n_trials": int(trials.shape[0]),
        "created": datetime.now().isoformat(timespec="seconds"),
        "matrix": np.asarray(matrix).tolist(),
    }
    (directory / REALIGN_FILE).write_text(json.dumps(payload), encoding="utf-8")
    return payload


def todays_realignment(directory: Path, today: str | None = None) -> tuple[np.ndarray | None, str]:
    """The saved matrix when it was recorded today, plus a sentence for the screen."""
    path = Path(directory) / REALIGN_FILE
    if not path.exists():
        return None, "No realignment recorded. Using the training day's alignment."
    payload = json.loads(path.read_text(encoding="utf-8"))
    today = today or datetime.now().date().isoformat()
    if payload.get("session_date") != today:
        return None, (
            f"Realignment is from {payload.get('session_date')}, not today. "
            "Using the training day's alignment. Record a short session and realign."
        )
    return np.asarray(payload["matrix"], dtype=np.float64), f"Aligned on today's session {payload['session']}."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Save today's Euclidean alignment for a lock.")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--task", choices=TASKS, default="eyes")
    parser.add_argument("--session", required=True, help="A session folder recorded today, labels unused")
    args = parser.parse_args(argv)
    payload = write_realignment(args.participant, args.task, Path(args.session))
    print(
        f"Saved the {args.task} alignment for {payload['participant_id']} from {payload['session']} "
        f"({payload['n_trials']} trials, labels unused). The demo uses it on {payload['session_date']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
