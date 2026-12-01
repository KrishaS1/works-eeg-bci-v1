"""Compare raw Cyton recordings from the OpenBCI GUI and this app with one pipeline.

Both programs save the same BrainFlow matrix in microvolts: column 0 is the
Cyton sample counter (0-255), columns 1-8 are the EEG pins, column 22 is the
timestamp. Every number below is computed from that raw matrix here, so a
difference between files is a difference in the recording, not in display
filters.

Usage, from the repo root:
    python -m scripts.acquisition.quality_report <path> [<path> ...] [--out DIR]

A path may be an app session folder (reads raw_brainflow.csv), an OpenBCI GUI
session folder (reads each OpenBCI-RAW-*.txt segment), or a single file.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from scripts.acquisition.board_session import CYTON_RAIL_UV, OFFSET_UV, RAIL_NEAR_UV

FS = 250.0
EEG_ROWS = list(range(1, 9))
COUNTER_ROW = 0
TIME_ROW = 22
MARKER_ROW = 23
NAMES = ["C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
# Skip the start of each segment so filter edges and the connect transient do not count.
TRIM_S = 2.0
MIN_SEGMENT_S = 20.0
STREAM_SETTLE = int(5 * FS)


def _load_gui_txt(path: Path) -> np.ndarray:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("%") or line.startswith("Sample Index"):
                continue
            parts = line.split(",")
            if len(parts) < 24:
                continue
            rows.append([float(p) for p in parts[:24]])
    return np.asarray(rows).T


def _load_brainflow_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter="\t", ndmin=2).T


def load_segments(path: Path) -> list[tuple[str, np.ndarray]]:
    if path.is_dir():
        raw = path / "raw_brainflow.csv"
        if raw.exists():
            return [(path.name, _load_brainflow_csv(raw))]
        txts = sorted(path.glob("OpenBCI-RAW-*.txt"))
        if txts:
            return [(f"{path.name}/{t.stem}", _load_gui_txt(t)) for t in txts]
        raise FileNotFoundError(f"No raw_brainflow.csv or OpenBCI-RAW-*.txt in {path}")
    if path.suffix == ".txt":
        return [(path.stem, _load_gui_txt(path))]
    return [(path.stem, _load_brainflow_csv(path))]


def continuity(data: np.ndarray) -> dict:
    counter = data[COUNTER_ROW].astype(int)
    step = np.diff(counter) % 256
    # A step above 128 is the counter going backwards (an out-of-order packet), not a
    # 250-sample loss. Unwrap to a signed step, then count missing counter values as the
    # span of the unwrapped counter minus the distinct values actually seen.
    signed = np.where(step > 128, step - 256, step)
    unwrapped = np.concatenate([[0], np.cumsum(signed)])
    span = int(unwrapped.max() - unwrapped.min() + 1) if unwrapped.size else 0
    missing = max(0, span - int(np.unique(unwrapped).size))
    # The GUI writes a row of zeros when a stream restarts; count it separately.
    zero_rows = int(np.sum(np.all(data[EEG_ROWS] == 0.0, axis=0)))
    stamps = data[TIME_ROW]
    duration = float(stamps[-1] - stamps[0]) if stamps.size > 1 else 0.0
    return {
        "samples": int(counter.size),
        "duration_s": round(duration, 2),
        "rate_from_timestamps_hz": round((counter.size - 1) / duration, 2) if duration > 0 else None,
        "counter_gaps": int(np.sum(signed > 1)),
        "out_of_order_steps": int(np.sum(signed < 0)),
        "samples_missing_est": missing,
        # Same loss judged from the host clock at the nominal rate; the two agree within a few
        # dozen samples, and the clock one drifts a little.
        "samples_missing_vs_clock": max(0, int(round(duration * FS + 1 - counter.size))) if duration > 0 else None,
        "zero_rows": zero_rows,
    }


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    mask = (freqs >= low) & (freqs <= high)
    return float(np.trapezoid(psd[mask], freqs[mask]))


@lru_cache(maxsize=None)
def _sos(kind: str, edges, fs: float):
    return butter(4, list(edges) if len(edges) > 1 else edges[0], kind, fs=fs, output="sos")


def signal_metrics(signal: np.ndarray, fs: float = FS) -> dict:
    """Spectral and RMS numbers for one channel window. Shared by the report and the live line."""
    signal = np.asarray(signal, dtype=float)
    centred = signal - np.median(signal)
    hp = sosfiltfilt(_sos("highpass", (1.0,), fs), centred)
    bp = sosfiltfilt(_sos("bandpass", (1.0, 40.0), fs), centred)
    notch = sosfiltfilt(_sos("bandstop", (55.0, 65.0), fs), bp)
    freqs, psd = welch(hp, fs=fs, nperseg=min(int(4 * fs), signal.size))
    line = band_power(freqs, psd, 59.0, 61.0)
    eeg = band_power(freqs, psd, 8.0, 30.0)
    return {
        "rms_hp1_uv": float(np.sqrt(np.mean(hp**2))),
        "rms_1_40_uv": float(np.sqrt(np.mean(bp**2))),
        "rms_1_40_notched_uv": float(np.sqrt(np.mean(notch**2))),
        "line_60hz_uv2": line,
        # Amplitude (RMS) of the 59-61 Hz band, in µV.
        "line_60hz_uv": float(np.sqrt(line)),
        "band_8_30_uv2": eeg,
        "line_to_eeg_ratio": line / eeg if eeg > 0 else None,
        "_psd": (freqs, psd),
    }


def channel_metrics(signal: np.ndarray) -> dict:
    n = signal.size
    ten = int(10 * FS)
    return {
        "median_offset_uv": float(np.median(signal)),
        "offset_drift_uv": float(np.median(signal[-ten:]) - np.median(signal[:ten])) if n > 2 * ten else None,
        "rail_fraction": float(np.mean(np.abs(signal) >= RAIL_NEAR_UV)),
        "offset_over_rule": bool(abs(np.median(signal)) >= OFFSET_UV),
        **signal_metrics(signal),
    }


def trial_window_rms(data: np.ndarray, events_path: Path | None, meta: dict | None) -> dict | None:
    """1-40 Hz RMS per channel over the cue windows only (the imagery period of each class trial).

    Break-time steps and baselines are left out. The whole recording is filtered once,
    so edge effects of the filter do not land inside a trial.
    """
    if events_path is None or not events_path.exists() or not meta:
        return None
    imagery_s = float(((meta.get("timing") or {}).get("imagery_s")) or 4.0)
    stamps = data[TIME_ROW]
    cues = []
    with events_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("condition") in ("FISTS", "FEET") and row.get("cue_timestamp") not in (None, ""):
                cues.append(float(row["cue_timestamp"]))
    if not cues:
        return None
    sos = butter(4, [1.0, 40.0], "bandpass", fs=FS, output="sos")
    n_window = int(round(imagery_s * FS))
    mask = np.zeros(data.shape[1], dtype=bool)
    for stamp in cues:
        start = int(np.searchsorted(stamps, stamp))
        mask[start : start + n_window] = True
    result = {}
    for name, row in zip(NAMES, EEG_ROWS):
        signal = data[row]
        filtered = sosfiltfilt(sos, signal - np.median(signal[mask]))
        result[name] = float(np.sqrt(np.mean(filtered[mask] ** 2)))
    return {"n_trials": len(cues), "rms_1_40_uv": result}


def common_steps(data: np.ndarray) -> list[dict]:
    """All-channel steps (reference or bias moved), with elapsed seconds from the first sample."""
    from scripts.acquisition.board_session import detect_common_steps

    stamps = data[TIME_ROW]
    steps = detect_common_steps(data[EEG_ROWS], FS)
    for step in steps:
        index = step["sample_index"]
        step["elapsed_s"] = round(float(stamps[index] - stamps[0]), 2)
        step["timestamp"] = float(stamps[index])
    return steps


def alpha_check(data: np.ndarray) -> dict | None:
    """Eyes open / closed / open power at O1 and O2 from markers 31, 32, 33."""
    markers = data[MARKER_ROW]
    starts = {}
    for code in (31, 32, 33):
        hits = np.flatnonzero(np.round(markers) == code)
        if hits.size:
            starts[code] = int(hits[0])
    if len(starts) < 3:
        return None
    period = int(20 * FS)
    skip = int(TRIM_S * FS)
    result = {}
    for name, row in (("O1", 7), ("O2", 8), ("C3", 1), ("C4", 3)):
        sig = data[row] - np.median(data[row])
        sig = sosfiltfilt(butter(4, 1.0, "highpass", fs=FS, output="sos"), sig)
        powers = {}
        for code, label in ((31, "open1"), (32, "closed"), (33, "open2")):
            # The alpha check starts on the first sample, where the stream opens with a step.
            seg = sig[max(starts[code] + skip, STREAM_SETTLE) : starts[code] + period]
            freqs, psd = welch(seg, fs=FS, nperseg=int(2 * FS), average="median")
            powers[label] = round(band_power(freqs, psd, 8.0, 13.0), 2)
            if label == "closed":
                band = (freqs >= 7) & (freqs <= 14)
                powers["closed_peak_hz"] = float(freqs[band][np.argmax(psd[band])])
        open_mean = (powers["open1"] + powers["open2"]) / 2
        powers["closed_over_open"] = round(powers["closed"] / open_mean, 2) if open_mean > 0 else None
        result[name] = powers
    return result


def analyse(label: str, data: np.ndarray, session_dir: Path | None = None) -> dict:
    cont = continuity(data)
    keep = ~np.all(data[EEG_ROWS] == 0.0, axis=0)
    trimmed = data[:, keep][:, int(TRIM_S * FS) :]
    report = {"label": label, "continuity": cont, "channels": {}}
    if trimmed.shape[1] < MIN_SEGMENT_S * FS:
        report["skipped"] = f"shorter than {MIN_SEGMENT_S:.0f} s after trim"
        return report
    for name, row in zip(NAMES, EEG_ROWS):
        report["channels"][name] = channel_metrics(trimmed[row])
    report["alpha"] = alpha_check(data)
    report["common_steps"] = common_steps(data[:, keep])
    if session_dir is not None:
        meta_path = session_dir / "session_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        report["trial_windows"] = trial_window_rms(data, session_dir / "events.csv", meta)
    return report


def print_report(report: dict) -> None:
    cont = report["continuity"]
    print(f"\n=== {report['label']}")
    print(
        f"  {cont['duration_s']} s, {cont['samples']} samples, "
        f"{cont['rate_from_timestamps_hz']} Hz by timestamp, counter gaps {cont['counter_gaps']} "
        f"(~{cont['samples_missing_est']} samples missing by counter, "
        f"~{cont['samples_missing_vs_clock']} by clock), out-of-order steps {cont['out_of_order_steps']}, "
        f"zero rows {cont['zero_rows']}"
    )
    if "skipped" in report:
        print(f"  skipped: {report['skipped']}")
        return
    print(f"  {'ch':4}{'offset':>9}{'drift':>8}{'rail%':>7}{'rms>1Hz':>9}{'rms1-40':>9}{'notched':>9}{'60Hz/8-30':>11}")
    for name, m in report["channels"].items():
        drift = f"{m['offset_drift_uv']:.0f}" if m["offset_drift_uv"] is not None else "-"
        ratio = f"{m['line_to_eeg_ratio']:.2f}" if m["line_to_eeg_ratio"] is not None else "-"
        print(
            f"  {name:4}{m['median_offset_uv']:9.0f}{drift:>8}{100 * m['rail_fraction']:7.2f}"
            f"{m['rms_hp1_uv']:9.1f}{m['rms_1_40_uv']:9.1f}{m['rms_1_40_notched_uv']:9.1f}{ratio:>11}"
        )
    trial = report.get("trial_windows")
    if trial:
        values = "  ".join(f"{name} {value:.1f}" for name, value in trial["rms_1_40_uv"].items())
        print(f"  1-40 Hz RMS over {trial['n_trials']} trial windows only (µV): {values}")
    steps = report.get("common_steps") or []
    if steps:
        print(f"  all-channel steps ({len(steps)}), elapsed s from first sample: size µV")
        for step in steps:
            print(f"    {step['elapsed_s']:8.1f} s  {step['size_uv']:+9.0f} µV")
    else:
        print("  all-channel steps: none")
    if report.get("alpha"):
        print("  alpha 8-13 Hz (µV²): open / closed / open, closed÷open, peak")
        for name, p in report["alpha"].items():
            print(
                f"    {name}: {p['open1']} / {p['closed']} / {p['open2']}, "
                f"x{p['closed_over_open']}, {p['closed_peak_hz']:.2f} Hz"
            )


def save(reports: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "channel_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        first = next(iter(reports[0]["channels"].values()))
        fields = [k for k in first if not k.startswith("_")]
        writer.writerow(["recording", "channel", *fields])
        for r in reports:
            for name, m in r["channels"].items():
                writer.writerow([r["label"], name, *[m[k] for k in fields]])
    clean = [
        {**{k: v for k, v in r.items() if k != "channels"},
         "channels": {n: {k: v for k, v in m.items() if not k.startswith("_")} for n, m in r["channels"].items()}}
        for r in reports
    ]
    (out / "summary.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True)
    for r in reports:
        for ax, (name, m) in zip(axes.flat, r["channels"].items()):
            freqs, psd = m["_psd"]
            ax.semilogy(freqs, psd, lw=0.8, label=r["label"])
            ax.set_title(name)
    for ax in axes.flat:
        ax.set_xlim(0, 80)
        ax.axvline(60, color="grey", lw=0.5, ls=":")
    for ax in axes[1]:
        ax.set_xlabel("Hz")
    axes[0][0].set_ylabel("µV²/Hz")
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "psd_by_channel.png", dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="Write CSV, JSON and a PSD plot here.")
    args = parser.parse_args(argv)
    reports = []
    for path in args.paths:
        session_dir = path if path.is_dir() and (path / "raw_brainflow.csv").exists() else None
        for label, data in load_segments(path):
            report = analyse(label, data, session_dir)
            print_report(report)
            reports.append(report)
    if args.out is not None:
        save([r for r in reports if r["channels"]], args.out)
        print(f"\nWrote {args.out}")
    print(f"\nRail is ±{CYTON_RAIL_UV:.0f} µV; offset rule is {OFFSET_UV:.0f} µV.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
