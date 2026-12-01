"""Write one session folder. The array saved to disk is not filtered."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.common.config import (
    SESSIONS_ROOT,
    SessionConfig,
    channel_map,
    channel_names,
    load_cue_set,
)
from scripts.common.participants import remember_participant

EEG_COLUMNS = [
    "sample_index",
    "timestamp",
    "C3",
    "Cz",
    "C4",
    "P3",
    "Pz",
    "P4",
    "O1",
    "O2",
    "marker",
]

EVENT_COLUMNS = [
    "block_index",
    "trial_in_block",
    "trial_in_session",
    "condition",
    "marker_value",
    "cue_timestamp",
    "trial_order",
    "movement_flag",
    "extreme_amplitude_flag",
    "artifact_flag",
    "reference_step_flag",
]

# A trial within this many seconds of an all-channel step is flagged. Counted, never dropped.
REFERENCE_STEP_WINDOW_S = 1.0


def find_reference_steps(data, eeg_rows, timestamp_row: int) -> list[dict]:
    """All-channel steps in the saved matrix: elapsed_s from the first sample, timestamp, size_uv."""
    from scripts.acquisition.board_session import detect_common_steps

    array = np.asarray(data, dtype=float)
    if array.ndim != 2 or array.shape[1] == 0:
        return []
    fs = None
    stamps = array[timestamp_row]
    if stamps.size > 1 and stamps[-1] > stamps[0]:
        fs = (stamps.size - 1) / float(stamps[-1] - stamps[0])
    steps = detect_common_steps(array[list(eeg_rows)], fs or 250.0)
    return [
        {
            "elapsed_s": round(float(stamps[s["sample_index"]] - stamps[0]), 2),
            "timestamp": float(stamps[s["sample_index"]]),
            "size_uv": round(s["size_uv"], 0),
        }
        for s in steps
    ]


def flag_reference_steps(events: list[dict], steps: list[dict]) -> int:
    """Set reference_step_flag on cues within REFERENCE_STEP_WINDOW_S of a step. Returns the count."""
    flagged = 0
    for event in events:
        event["reference_step_flag"] = False
        stamp = event.get("cue_timestamp")
        if stamp in ("", None):
            continue
        if any(abs(float(stamp) - step["timestamp"]) <= REFERENCE_STEP_WINDOW_S for step in steps):
            event["reference_step_flag"] = True
            flagged += 1
    return flagged


def build_eeg_table(data, eeg_rows, names, timestamp_row: int, marker_row: int) -> list[list]:
    """One sample per row. Columns follow the project montage, not BrainFlow's names."""
    if tuple(names) != ("C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"):
        raise ValueError("EEG names must be C3, Cz, C4, P3, Pz, P4, O1, O2.")
    if len(eeg_rows) != 8:
        raise ValueError("Eight EEG rows are required.")
    array = np.asarray(data, dtype=float)
    n_samples = array.shape[1]
    timestamp = array[timestamp_row]
    marker = array[marker_row]
    channels = [array[row] for row in eeg_rows]
    table = []
    for index in range(n_samples):
        table.append(
            [
                index,
                float(timestamp[index]),
                *[float(channels[channel][index]) for channel in range(8)],
                float(marker[index]),
            ]
        )
    return table


def write_eeg_csv(path: Path, table: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(EEG_COLUMNS)
        writer.writerows(table)


def save_raw_brainflow(data, path: Path) -> None:
    """BrainFlow orientation: channels are rows. No filter is applied."""
    from brainflow.data_filter import DataFilter

    array = np.ascontiguousarray(data, dtype=np.float64)
    DataFilter.write_file(array, str(path), "w")


def match_markers(marker_values, expected: list[int]) -> list[int | None]:
    """Walk the marker row in time and pair each planned marker with the next hit."""
    found: list[int | None] = []
    cursor = 0
    values = np.asarray(marker_values, dtype=float)
    for code in expected:
        hit = None
        for index in range(cursor, values.shape[0]):
            if abs(float(values[index]) - float(code)) < 0.1:
                hit = index
                break
        found.append(hit)
        if hit is not None:
            cursor = hit + 1
    return found


def _stamp_events(events: list[dict], data, timestamp_row: int, marker_row: int) -> tuple[list[dict], dict]:
    if data is None or np.size(data) == 0:
        return events, {"marker_mismatch": True, "marker_mismatch_detail": "No samples were saved.", "marker_counts": {}}
    marker = np.asarray(data[marker_row], dtype=float)
    timestamp = np.asarray(data[timestamp_row], dtype=float)
    expected = [int(event["marker_value"]) for event in events]
    hits = match_markers(marker, expected)
    mismatch = []
    for event, sample_index in zip(events, hits):
        if sample_index is None:
            mismatch.append(event["marker_value"])
            continue
        event["sample_index"] = int(sample_index)
        event["cue_timestamp"] = float(timestamp[sample_index])
    counts: dict[str, int] = {}
    for value in marker:
        if abs(value) < 0.1:
            continue
        key = str(int(round(value)))
        counts[key] = counts.get(key, 0) + 1
    missing_cues = [
        event for event in events if event["condition"] in ("FISTS", "FEET") and event["cue_timestamp"] == ""
    ]
    count_problem = _class_count_problem(events, marker)
    detail_parts = []
    if missing_cues:
        detail_parts.append(f"{len(missing_cues)} cue markers were not found in the stream.")
    if count_problem:
        detail_parts.append(count_problem)
    if mismatch and not missing_cues:
        detail_parts.append("A baseline, alpha, or end marker was not found. Cue markers were matched.")
    # A missing baseline or end marker does not, by itself, discard the class cues.
    return events, {
        "marker_mismatch": bool(missing_cues or count_problem),
        "marker_mismatch_detail": " ".join(detail_parts),
        "marker_counts": counts,
    }


def _class_count_problem(events: list[dict], marker) -> str:
    """Each block must contain exactly the planned number of FISTS and FEET markers."""
    planned = [event for event in events if event.get("condition") in ("FISTS", "FEET")]
    if not planned:
        return ""
    blocks: dict[str, dict[str, int]] = {}
    for event in planned:
        bucket = blocks.setdefault(
            str(event.get("block_index")),
            {"FISTS": 0, "FEET": 0, "got_FISTS": 0, "got_FEET": 0},
        )
        bucket[event["condition"]] += 1
        if event.get("cue_timestamp") != "":
            bucket["got_" + event["condition"]] += 1
    problems = []
    for block, bucket in blocks.items():
        if bucket["FISTS"] != bucket["FEET"]:
            problems.append(f"block {block} was not planned with equal class counts")
        elif bucket["got_FISTS"] != bucket["FISTS"] or bucket["got_FEET"] != bucket["FEET"]:
            problems.append(f"block {block} does not have the planned class counts")
    stream_fists = int(np.sum(np.abs(np.asarray(marker, dtype=float) - 1.0) < 0.1))
    stream_feet = int(np.sum(np.abs(np.asarray(marker, dtype=float) - 2.0) < 0.1))
    planned_fists = sum(bucket["FISTS"] for bucket in blocks.values())
    planned_feet = sum(bucket["FEET"] for bucket in blocks.values())
    if stream_fists != planned_fists or stream_feet != planned_feet:
        problems.append("the marker row does not contain the planned number of FISTS and FEET markers")
    return "; ".join(problems)


def session_directory(config: SessionConfig, when: datetime | None = None, root: Path | None = None) -> Path:
    moment = when or datetime.now()
    stamp = moment.strftime("%Y-%m-%d_%H-%M-%S")
    base = (root or SESSIONS_ROOT) / config.participant_id / stamp
    path = base
    suffix = 2
    while path.exists():
        path = base.parent / f"{base.name}_{suffix}"
        suffix += 1
    return path


def save_session(
    directory: Path,
    data,
    config: SessionConfig,
    board_info: dict,
    events: list[dict],
    status: str,
    stream_warnings: list[str] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    names = list(channel_names())
    eeg_rows = list(board_info["eeg_rows_used"])
    timestamp_row = int(board_info["timestamp_row"])
    marker_row = int(board_info["marker_row"])
    if data is not None and np.size(data) > 0:
        save_raw_brainflow(data, directory / "raw_brainflow.csv")
        table = build_eeg_table(data, eeg_rows, names, timestamp_row, marker_row)
        write_eeg_csv(directory / "eeg_samples.csv", table)
    else:
        data = np.zeros((int(board_info.get("num_rows", 1)), 0), dtype=np.float64)
        write_eeg_csv(directory / "eeg_samples.csv", [])
    events, marker_report = _stamp_events(events, data, timestamp_row, marker_row)
    reference_steps = find_reference_steps(data, eeg_rows, timestamp_row) if np.size(data) else []
    flagged_trials = flag_reference_steps(events, reference_steps)
    _write_events(directory / "events.csv", events)
    expected_rate = 250
    actual_rate = int(board_info.get("sampling_rate_hz", 0))
    metadata = {
        "participant_id": config.participant_id,
        "date": datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "synthetic": config.synthetic,
        "com_port": board_info.get("com_port", config.com_port),
        "board_id": board_info.get("board_id"),
        "board_name": board_info.get("board_name"),
        "sampling_rate_hz": actual_rate,
        "expected_sampling_rate_hz": expected_rate,
        "sampling_rate_mismatch": actual_rate != expected_rate,
        "channel_map": channel_map(),
        "eeg_rows_used": eeg_rows,
        "eeg_rows_reported": board_info.get("eeg_rows_reported", []),
        "timestamp_row": timestamp_row,
        "marker_row": marker_row,
        "accel_rows": board_info.get("accel_rows", []),
        "num_rows": board_info.get("num_rows"),
        "timing": config.timing.as_dict(),
        "alpha_check": config.alpha_check,
        "reference_note": config.reference_note,
        "cap_refit_note": config.reference_note,
        "master_seed": config.master_seed,
        "run_constraint": config.run_constraint,
        "max_run_observed": config.max_run_observed,
        "block_orders": config.block_orders,
        "stream_warnings": stream_warnings or [],
        "reference_steps": reference_steps,
        "reference_step_trials": flagged_trials,
        **(config.cue_set or load_cue_set()).metadata(),
        **config.size_metadata(),
        **marker_report,
    }
    (directory / "session_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    remember_participant(config.participant_id, config.reference_note)
    return directory


def _write_events(path: Path, events: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for event in events:
            row = dict(event)
            for flag in ("movement_flag", "extreme_amplitude_flag", "artifact_flag", "reference_step_flag"):
                row[flag] = bool(row.get(flag, False))
            writer.writerow(row)
