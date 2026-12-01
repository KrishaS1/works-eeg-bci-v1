"""Which folders may fit a model, and which pair is the headline."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from scripts.common.config import (
    SESSIONS_ROOT,
    acquisition_signature,
    normalize_participant_id,
    session_task,
)
from scripts.training.models import TrainingError


@dataclass
class SessionRecord:
    path: Path
    meta: dict

    @property
    def calendar_date(self) -> str:
        text = str(self.meta.get("date") or self.path.name)
        return text[:10]

    @property
    def sort_key(self) -> tuple:
        return (self.calendar_date, self.path.name)


def load_records(participant_id: str, sessions_root: Path | None = None) -> list[SessionRecord]:
    participant_id = normalize_participant_id(participant_id)
    folder = (sessions_root or SESSIONS_ROOT) / participant_id
    if not folder.exists():
        return []
    records = []
    for path in sorted(item for item in folder.iterdir() if item.is_dir()):
        meta_path = path / "session_metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if str(meta.get("participant_id", participant_id)) != participant_id:
            continue
        records.append(SessionRecord(path, meta))
    return records


def _events(path: Path) -> list[dict]:
    events_path = path / "events.csv"
    if not events_path.exists():
        return []
    with events_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def block_counts_ok(record: SessionRecord) -> bool:
    expected = int(record.meta.get("trials_per_class_per_block", 0))
    n_blocks = int(record.meta.get("n_blocks", 0))
    if expected < 1 or n_blocks < 1:
        return False
    counts: dict[str, dict[str, int]] = {}
    for row in _events(record.path):
        if row.get("condition") not in ("FISTS", "FEET"):
            continue
        bucket = counts.setdefault(str(row.get("block_index")), {"FISTS": 0, "FEET": 0})
        bucket[row["condition"]] += 1
        marker = int(float(row.get("marker_value") or 0))
        if row["condition"] == "FISTS" and marker != 1:
            return False
        if row["condition"] == "FEET" and marker != 2:
            return False
    if len(counts) != n_blocks:
        return False
    return all(bucket["FISTS"] == expected and bucket["FEET"] == expected for bucket in counts.values())


def rejection_reason(record: SessionRecord, *, allow_deviation: bool = False, task: str = "imagery") -> str:
    meta = record.meta
    if meta.get("synthetic"):
        return "synthetic recordings are excluded from scores"
    # Sessions saved before cue sets existed lack these keys and were the imagery task.
    if session_task(meta) != task:
        return f"this is the {session_task(meta)} task, not {task}"
    # Only the eyes task is a real (executed) action. Every imagined task refuses movement.
    if task != "eyes" and meta.get("executed_movement"):
        return f"executed movement is a check, not the {task} task"
    if not meta.get("trainable_task", True):
        return f"cue set {meta.get('cue_set', '?')} is not the training task"
    if meta.get("status") != "complete":
        return "the session is not complete"
    if meta.get("marker_mismatch"):
        return "marker_mismatch is set"
    if not block_counts_ok(record):
        return "a block does not have the planned class counts"
    if meta.get("protocol_deviation") and not allow_deviation:
        return "protocol_deviation is set"
    if meta.get("purpose") != "study" and not (allow_deviation and meta.get("purpose") == "custom"):
        return "purpose is not study"
    return ""


def fit_reason(record: SessionRecord, *, allow_deviation: bool = False, task: str = "imagery") -> str:
    if record.meta.get("session_role") != "train":
        return "only role=train can fit a model"
    return rejection_reason(record, allow_deviation=allow_deviation, task=task)


def heldout_reason(record: SessionRecord, *, allow_deviation: bool = False, task: str = "imagery") -> str:
    if record.meta.get("session_role") != "heldout_test":
        return "only role=heldout_test can be the later-day test"
    return rejection_reason(record, allow_deviation=allow_deviation, task=task)


def eligible_train(records: list[SessionRecord], *, allow_deviation: bool = False, task: str = "imagery") -> list[SessionRecord]:
    chosen = [record for record in records if fit_reason(record, allow_deviation=allow_deviation, task=task) == ""]
    return sorted(chosen, key=lambda record: record.sort_key)


def official_pair(records: list[SessionRecord], *, allow_deviation: bool = False, task: str = "imagery") -> dict:
    """Earliest eligible train, then the earliest later calendar day held-out test.

    A same-day test is reported separately and is not the headline. Acquisition
    numbers that differ produce a warning; the pair is still returned.
    """
    trains = eligible_train(records, allow_deviation=allow_deviation, task=task)
    train = trains[0] if trains else None
    later = []
    same_day = []
    if train is not None:
        for record in records:
            if heldout_reason(record, allow_deviation=allow_deviation, task=task):
                continue
            if record.calendar_date == train.calendar_date:
                same_day.append(record)
            elif record.calendar_date > train.calendar_date:
                later.append(record)
    later.sort(key=lambda record: record.sort_key)
    same_day.sort(key=lambda record: record.sort_key)
    heldout = later[0] if later else None
    warnings = []
    matched = False
    if train is not None and heldout is not None:
        if acquisition_signature(train.meta) != acquisition_signature(heldout.meta):
            warnings.append(
                "Train and held-out acquisition numbers differ. The score is still computed. "
                "Protocols are matched only when this warning is absent."
            )
        else:
            matched = True
    used = {id(train), id(heldout)}
    additional = [record.path.name for record in records if id(record) not in used]
    return {
        "train": train,
        "heldout": heldout,
        "same_day_holdout": same_day[0] if same_day else None,
        # Every later-day held-out session in time order; the first is the official one.
        "later": later,
        "protocols_matched": matched,
        "warnings": warnings,
        "additional": additional,
    }


def headline_sessions(
    records: list[SessionRecord], *, use_all: bool, allow_deviation: bool = False, task: str = "imagery"
) -> list[SessionRecord]:
    """Sessions that may produce the headline lock.

    The default is the earliest train only. A train dated after the official
    held-out test is never included, even with use_all.
    """
    trains = eligible_train(records, allow_deviation=allow_deviation, task=task)
    if not trains:
        return []
    if not use_all:
        return [trains[0]]
    pair = official_pair(records, allow_deviation=allow_deviation, task=task)
    heldout = pair["heldout"]
    if heldout is None:
        return trains
    return [record for record in trains if record.calendar_date <= heldout.calendar_date]


def demo_refit_sessions(
    records: list[SessionRecord],
    as_of: str,
    *,
    allow_deviation: bool = False,
    task: str = "imagery",
) -> list[SessionRecord]:
    """Every eligible train up to the demo day, including days after the held-out test."""
    return [
        record
        for record in eligible_train(records, allow_deviation=allow_deviation, task=task)
        if record.calendar_date <= as_of
    ]


def require_date(text: str) -> str:
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise TrainingError("The demo date must look like YYYY-MM-DD.") from exc
    return text
