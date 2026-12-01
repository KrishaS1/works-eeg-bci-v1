"""PhysioNet EEGBCI epochs cut the way the Cyton pipeline cuts S01 trials.

Volts, resampled to 128 Hz, band-passed 7-30 Hz (firwin), epoch -0.5 to 4.0 s
(577 samples) with baseline (-0.5, 0). Muscle ICA from notebook 11 is not
applied, the same as the OpenBCI apps. Files are read from disk only; nothing
is downloaded here.

Runs 6, 10, 14: imagined both fists (T1) vs both feet (T2).
Runs 4, 8, 12:  imagined left fist (T1) vs right fist (T2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.preprocessing.epoch_trials import (
    BAND_HIGH_HZ,
    BAND_LOW_HZ,
    BASELINE,
    PRIMARY_TMAX,
    PRIMARY_TMIN,
    RESAMPLE_HZ,
    primary_length,
)

CYTON_EIGHT = ("C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2")
MOTOR_EIGHT = ("C3", "Cz", "C4", "FC1", "FC2", "CP1", "CP2", "Pz")
ALL_CHANNELS = tuple(dict.fromkeys(CYTON_EIGHT + MOTOR_EIGHT))
PAIRS = {
    # code 0 / code 1. The S01 slot order is followed where S01 has the pair:
    # fists/feet as FISTS=0, FEET=1; left/right as RIGHT=0 (FISTS slot), LEFT=1.
    "fists_feet": {"runs": (6, 10, 14), "codes": {"T1": 0, "T2": 1}, "names": ("FISTS", "FEET")},
    "left_right": {"runs": (4, 8, 12), "codes": {"T2": 0, "T1": 1}, "names": ("RIGHT", "LEFT")},
}


def edf_path(root: Path, subject: int, run: int) -> Path:
    name = f"S{subject:03d}"
    direct = Path(root) / name / f"{name}R{run:02d}.edf"
    if direct.exists():
        return direct
    nested = Path(root) / "files" / "eegmmidb" / "1.0.0" / name / f"{name}R{run:02d}.edf"
    return nested


def load_subject(root: Path, subject: int, pair: str, channels=ALL_CHANNELS) -> dict:
    """Epochs for one subject and pair: X (n, channels, 577) in volts, y, run per trial."""
    import mne
    from mne.datasets import eegbci

    spec = PAIRS[pair]
    xs, ys, runs = [], [], []
    for run in spec["runs"]:
        path = edf_path(root, subject, run)
        if not path.exists():
            raise FileNotFoundError(str(path))
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        eegbci.standardize(raw)
        raw.pick(list(channels))
        raw.resample(RESAMPLE_HZ, verbose=False)
        raw.filter(BAND_LOW_HZ, BAND_HIGH_HZ, fir_design="firwin", verbose=False)
        events, event_id = mne.events_from_annotations(raw, verbose=False)
        wanted = {key: event_id[key] for key in spec["codes"] if key in event_id}
        if len(wanted) != 2:
            raise KeyError(f"S{subject:03d} run {run} lacks T1/T2.")
        epochs = mne.Epochs(
            raw, events, event_id=wanted, tmin=PRIMARY_TMIN, tmax=PRIMARY_TMAX,
            baseline=BASELINE, preload=True, verbose=False,
        )
        data = epochs.get_data(copy=True)
        if data.shape[-1] != primary_length():
            raise ValueError(f"S{subject:03d} run {run}: epoch length {data.shape[-1]}")
        inverse = {value: spec["codes"][key] for key, value in wanted.items()}
        xs.append(data)
        ys.append(np.array([inverse[code] for code in epochs.events[:, -1]], dtype=int))
        runs.append(np.full(len(data), run, dtype=int))
    return {"X": np.concatenate(xs), "y": np.concatenate(ys), "run": np.concatenate(runs)}


def load_pair(root: Path, pair: str, subjects=range(1, 110), cache: Path | None = None) -> dict:
    """All subjects that load, stacked. Cached as .npz when ``cache`` is given."""
    if cache is not None:
        cache = Path(cache)
        target = cache / f"physionet_{pair}.npz"
        if target.exists():
            stored = np.load(target, allow_pickle=False)
            return {key: stored[key] for key in stored.files} | {"channels": tuple(stored["channels"].tolist())}
    xs, ys, runs, groups, skipped = [], [], [], [], []
    for subject in subjects:
        try:
            part = load_subject(root, subject, pair)
        except Exception as exc:  # noqa: BLE001 - a broken subject is skipped and named
            skipped.append(f"S{subject:03d}: {type(exc).__name__}")
            continue
        xs.append(part["X"].astype(np.float32))
        ys.append(part["y"])
        runs.append(part["run"])
        groups.append(np.full(len(part["y"]), subject, dtype=int))
    out = {
        "X": np.concatenate(xs),
        "y": np.concatenate(ys),
        "run": np.concatenate(runs),
        "group": np.concatenate(groups),
        "skipped": np.asarray(skipped, dtype=str),
        "channels": ALL_CHANNELS,
    }
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(target, **{k: v for k, v in out.items() if k != "channels"}, channels=np.asarray(ALL_CHANNELS))
    return out


def pick(data: dict, channels) -> np.ndarray:
    index = [list(data["channels"]).index(name) for name in channels]
    return np.asarray(data["X"][:, index, :], dtype=np.float64)
