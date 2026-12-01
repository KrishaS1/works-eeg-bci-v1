"""Build the analysis copy used by training and the live demo.

The copy is microvolts converted to volts, resampled to 128 Hz, then band-passed
at 7–30 Hz with a firwin filter. That order matches notebook 11. Primary epochs
are the MNE window used there: −0.5 s to 4.0 s with both endpoints included
(577 samples), baseline (−0.5, 0) also including the cue sample. The control
epoch is that same baseline-corrected window cropped to 0.5–4.0 s. Muscle ICA
from notebook 11 is not applied: eight channels leave seven components, and the
live demo uses this same epoch function. Nothing here writes the raw files.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from scripts.acquisition.storage import EVENT_COLUMNS
from scripts.common.config import MONTAGE, PROCESSED_ROOT

RESAMPLE_HZ = 128.0
BAND_LOW_HZ = 7.0
BAND_HIGH_HZ = 30.0
PRIMARY_TMIN = -0.5
PRIMARY_TMAX = 4.0
BASELINE = (-0.5, 0.0)
CONTROL_TMIN = 0.5
CONTROL_TMAX = 4.0
AMPLITUDE_UV = 100.0
CLASS_TO_CODE = {"FISTS": 0, "FEET": 1}


class EpochError(RuntimeError):
    """A session cannot be cut into the training window."""


def primary_length() -> int:
    return _span(PRIMARY_TMIN, PRIMARY_TMAX, RESAMPLE_HZ)


def control_length() -> int:
    return _span(CONTROL_TMIN, CONTROL_TMAX, RESAMPLE_HZ)


def _span(tmin: float, tmax: float, sfreq: float) -> int:
    """Sample count for an MNE epoch. The sample at tmax is included."""
    first = int(round(float(tmin) * float(sfreq)))
    last = int(round(float(tmax) * float(sfreq)))
    return last - first + 1


def analysis_copy(continuous_uv: np.ndarray, sfreq: float) -> np.ndarray:
    """Return volts at 128 Hz, band-passed. The input array is not modified."""
    import mne

    uv = np.asarray(continuous_uv, dtype=np.float64)
    if uv.ndim != 2 or uv.shape[0] != len(MONTAGE):
        raise EpochError("EEG must be 8 channels by samples, in the project montage order.")
    if sfreq <= 0:
        raise EpochError("Sampling rate must be positive.")
    volts = uv / 1e6
    info = mne.create_info(list(MONTAGE), float(sfreq), ch_types="eeg")
    raw = mne.io.RawArray(volts.copy(), info, verbose=False)
    raw.resample(RESAMPLE_HZ, verbose=False)
    raw.filter(BAND_LOW_HZ, BAND_HIGH_HZ, fir_design="firwin", verbose=False)
    return np.asarray(raw.get_data(), dtype=np.float64)


def map_index(index: int, n_in: int, n_out: int) -> int:
    """Map a sample index onto the resampled axis, keeping the endpoints."""
    if n_out <= 1 or n_in <= 1:
        return 0
    mapped = int(round(index * (n_out - 1) / (n_in - 1)))
    return min(max(mapped, 0), n_out - 1)


def cut_epoch(
    analysis_volts: np.ndarray,
    cue_index: int,
    tmin: float,
    tmax: float,
    baseline: tuple[float, float] | None,
    sfreq: float = RESAMPLE_HZ,
) -> np.ndarray:
    start = cue_index + int(round(tmin * sfreq))
    stop = cue_index + int(round(tmax * sfreq)) + 1
    if start < 0 or stop > analysis_volts.shape[1]:
        raise EpochError("The epoch window runs off the ends of the recording.")
    segment = np.array(analysis_volts[:, start:stop], dtype=np.float64, copy=True)
    if segment.shape[1] != _span(tmin, tmax, sfreq):
        raise EpochError("The epoch length drifted from the shared window.")
    if baseline is not None:
        b0 = int(round((baseline[0] - tmin) * sfreq))
        b1 = int(round((baseline[1] - tmin) * sfreq)) + 1
        if b1 <= b0 or b1 > segment.shape[1]:
            raise EpochError("The baseline window is empty.")
        segment -= segment[:, b0:b1].mean(axis=1, keepdims=True)
    return segment


def epochs_at_cue(analysis_volts: np.ndarray, cue_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Primary and control epochs from one already-filtered recording."""
    primary = cut_epoch(analysis_volts, cue_index, PRIMARY_TMIN, PRIMARY_TMAX, BASELINE)
    offset = int(round((CONTROL_TMIN - PRIMARY_TMIN) * RESAMPLE_HZ))
    control = primary[:, offset:]
    if control.shape[1] != control_length():
        raise EpochError("The control window length drifted.")
    return primary, control


def load_eeg_columns(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        expected = ["sample_index", "timestamp", *MONTAGE, "marker"]
        if header != expected:
            raise EpochError(f"eeg_samples.csv header is {header}, expected {expected}.")
        rows = [row for row in reader if row]
    if not rows:
        raise EpochError("eeg_samples.csv has no samples.")
    table = np.asarray(rows, dtype=float)
    eeg = table[:, 2:10].T
    timestamps = table[:, 1]
    markers = table[:, 10]
    return eeg, timestamps, markers


def nearest_sample(timestamps: np.ndarray, target: float, sfreq: float) -> int:
    index = int(np.argmin(np.abs(timestamps - float(target))))
    if abs(float(timestamps[index]) - float(target)) > (0.5 / float(sfreq)):
        raise EpochError(f"No sample is near cue timestamp {target}.")
    return index


def extreme_amplitude(filtered_uv: np.ndarray, cue_index: int, imagery_s: float, sfreq: float) -> bool:
    """True when any channel's std in the imagery window exceeds 100 µV."""
    start = cue_index + int(round(0.0 * sfreq))
    stop = cue_index + int(round(float(imagery_s) * sfreq))
    start = max(0, start)
    stop = min(filtered_uv.shape[1], stop)
    if stop - start < 2:
        return False
    spread = filtered_uv[:, start:stop].std(axis=1)
    return bool(np.any(spread > AMPLITUDE_UV))


def movement_against_baseline(accel_baseline: np.ndarray, accel_trial: np.ndarray) -> bool:
    """Head or board motion, not a fist or a foot. Both arrays are (axes, samples)."""
    if accel_baseline.size == 0 or accel_trial.size == 0:
        return False
    base = np.linalg.norm(np.asarray(accel_baseline, dtype=float), axis=0)
    trial = np.linalg.norm(np.asarray(accel_trial, dtype=float), axis=0)
    base_std = float(np.std(base))
    trial_std = float(np.std(trial))
    return trial_std > max(3.0 * base_std, base_std + 1e-3)


def _read_events(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_events(path: Path, events: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for event in events:
            row = dict(event)
            for flag in ("movement_flag", "extreme_amplitude_flag", "artifact_flag"):
                row[flag] = bool(_as_bool(row.get(flag, False)))
            writer.writerow(row)


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _cue_rows(events: list[dict]) -> list[dict]:
    rows = [row for row in events if row.get("condition") in CLASS_TO_CODE]
    return sorted(rows, key=lambda row: int(row["trial_in_session"]))


def annotate_and_epoch(session_dir: Path, processed_root: Path | None = PROCESSED_ROOT) -> dict:
    """Fill artifact flags and return epochs. Cue rows are not deleted."""
    session_dir = Path(session_dir)
    meta = json.loads((session_dir / "session_metadata.json").read_text(encoding="utf-8"))
    events = _read_events(session_dir / "events.csv")
    before = len(events)
    eeg_uv, timestamps, _markers = load_eeg_columns(session_dir / "eeg_samples.csv")
    sfreq = float(meta["sampling_rate_hz"])
    imagery_s = float(meta["timing"]["imagery_s"])
    analysis = analysis_copy(eeg_uv, sfreq)
    filtered_uv = analysis * 1e6
    accel = _accel_rows(session_dir, meta, eeg_uv.shape[1])
    baseline = _baseline_accel(events, timestamps, accel, meta, sfreq)
    cues = _cue_rows(events)
    primary = []
    control = []
    labels = []
    by_trial = {str(row["trial_in_session"]): row for row in cues}
    for row in cues:
        cue_in = nearest_sample(timestamps, float(row["cue_timestamp"]), sfreq)
        cue_out = map_index(cue_in, eeg_uv.shape[1], analysis.shape[1])
        primary_epoch, control_epoch = epochs_at_cue(analysis, cue_out)
        primary.append(primary_epoch)
        control.append(control_epoch)
        labels.append(CLASS_TO_CODE[row["condition"]])
        loud = extreme_amplitude(filtered_uv, cue_out, imagery_s, RESAMPLE_HZ)
        moved = False
        if accel is not None and baseline is not None:
            n_im = int(round(imagery_s * sfreq))
            moved = movement_against_baseline(baseline, accel[:, cue_in : cue_in + n_im])
        row["extreme_amplitude_flag"] = loud
        row["movement_flag"] = moved
        row["artifact_flag"] = bool(loud or moved)
    _write_events(session_dir / "events.csv", events)
    if len(events) != before:
        raise EpochError("The epoch step changed the number of event rows.")
    payload = {
        "X_primary": np.stack(primary) if primary else np.zeros((0, len(MONTAGE), primary_length())),
        "X_control": np.stack(control) if control else np.zeros((0, len(MONTAGE), control_length())),
        "y": np.asarray(labels, dtype=int),
        "trial_ids": [str(row["trial_in_session"]) for row in cues],
        "channel_names": list(MONTAGE),
        "n_events": before,
        "n_cues": len(cues),
    }
    if processed_root is not None and cues:
        _write_processed(session_dir, processed_root, meta, payload)
    payload["events_by_trial"] = by_trial
    return payload


def _accel_rows(session_dir: Path, meta: dict, n_samples: int):
    rows = meta.get("accel_rows") or []
    path = session_dir / "raw_brainflow.csv"
    if not rows or not path.exists():
        return None
    from brainflow.data_filter import DataFilter

    raw = DataFilter.read_file(str(path))
    if raw.ndim != 2 or raw.shape[1] != n_samples:
        return None
    return np.asarray(raw[list(rows)], dtype=float)


def _baseline_accel(events, timestamps, accel, meta, sfreq):
    if accel is None:
        return None
    starts = [row for row in events if row.get("condition") == "baseline_start" and row.get("cue_timestamp")]
    if not starts:
        return None
    start = nearest_sample(timestamps, float(starts[0]["cue_timestamp"]), sfreq)
    n_base = int(round(float(meta["timing"]["baseline_pre_s"]) * sfreq))
    stop = min(accel.shape[1], start + max(n_base, 1))
    if stop - start < 2:
        return None
    return accel[:, start:stop]


def _write_processed(session_dir: Path, processed_root: Path, meta: dict, payload: dict) -> None:
    participant = str(meta["participant_id"])
    destination = Path(processed_root) / participant / session_dir.name
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / "epochs.npz",
        X_primary=payload["X_primary"],
        X_control=payload["X_control"],
        y=payload["y"],
        channel_names=np.asarray(payload["channel_names"]),
    )
    note = {
        "source": str(session_dir),
        "units": "volts",
        "filtered_hz": [BAND_LOW_HZ, BAND_HIGH_HZ],
        "resample_hz": RESAMPLE_HZ,
        "primary_s": [PRIMARY_TMIN, PRIMARY_TMAX],
        "control_s": [CONTROL_TMIN, CONTROL_TMAX],
        "not_the_raw_recording": True,
    }
    (destination / "epochs_meta.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
