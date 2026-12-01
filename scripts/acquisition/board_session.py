"""BrainFlow session for a Cyton, or the synthetic board for tests.

EEG names come from configs/channels.yaml. BrainFlow's built-in Cyton names
are the Ultracortex defaults and are not used.
"""

from __future__ import annotations

import re
import time

import numpy as np

from scripts.common.config import channel_names


class BoardError(RuntimeError):
    """The dongle could not be opened or the stream stopped."""


# ADS1299 at gain 24 reaches about ±187.5 mV. The old 400 mV cutoff never
# fired on a Cyton, including a pin held at this rail.
CYTON_RAIL_UV = 187_500.0
RAIL_NEAR_UV = 0.95 * CYTON_RAIL_UV
RAIL_FRACTION_MIN = 0.01
STUCK_FRACTION_MIN = 0.95
FLAT_STD_UV = 1e-3
# Raw Cyton samples still contain the electrode offset. Tens of millivolts
# means that pin is not sitting in a usable EEG range.
OFFSET_UV = 20_000.0


def normalize_com_port(port: str) -> str:
    text = (port or "").strip()
    prefixed = re.fullmatch(r"\\\\\.\\(COM\d+)", text, flags=re.IGNORECASE)
    if prefixed:
        text = prefixed.group(1)
    match = re.fullmatch(r"COM(\d+)", text, flags=re.IGNORECASE)
    if not match:
        return text
    number = int(match.group(1))
    name = f"COM{number}"
    # Windows requires the \\.\ prefix for COM10 and above.
    if number >= 10:
        return r"\\.\\" + name
    return name


# Reference/bias clip moved: every channel shifts together.
STEP_UV = 2_000.0
STEP_BLOCK_S = 0.25
STEP_SIDE_BLOCKS = 2  # 0.5 s before against 0.5 s after: the shift happens within 1 s.
STEP_MERGE_S = 1.5
# Go/no-go numbers from the improvement plan.
HUM_WARN_UV = 10.0
RMS_LOW_UV = 5.0
RMS_HIGH_UV = 20.0


def detect_common_steps(eeg_uv, fs: float, threshold_uv: float = STEP_UV) -> list[dict]:
    """All-channel steps in a (channels, samples) block of microvolts.

    The signal is cut into 0.25 s blocks, each reduced to its median. At every block edge the
    mean of the next two block medians is compared with the mean of the previous two. A step
    is a edge where every channel moves by more than threshold_uv in the same direction.
    Neighbouring hits within 1.5 s are one step, placed at the largest. Returns dicts with
    sample_index (into the given block), time_s from its first sample, and size_uv (the
    median channel shift). This reads data only; it never changes it.
    """
    matrix = np.asarray(eeg_uv, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        return []
    block = max(1, int(round(STEP_BLOCK_S * fs)))
    n_blocks = matrix.shape[1] // block
    side = STEP_SIDE_BLOCKS
    if n_blocks < 2 * side:
        return []
    medians = np.median(matrix[:, : n_blocks * block].reshape(matrix.shape[0], n_blocks, block), axis=2)
    edges = np.arange(side, n_blocks - side + 1)
    after = np.stack([medians[:, e : e + side].mean(axis=1) for e in edges], axis=1)
    before = np.stack([medians[:, e - side : e].mean(axis=1) for e in edges], axis=1)
    shift = after - before
    finite = np.all(np.isfinite(shift), axis=0)
    hit = finite & np.all(shift > threshold_uv, axis=0) | finite & np.all(shift < -threshold_uv, axis=0)
    steps: list[dict] = []
    merge = int(round(STEP_MERGE_S / STEP_BLOCK_S))
    group: list[int] = []
    for position in list(np.flatnonzero(hit)) + [None]:
        if group and (position is None or position - group[-1] > merge):
            best = max(group, key=lambda p: float(np.min(np.abs(shift[:, p]))))
            edge = int(edges[best]) * block
            steps.append(
                {
                    "sample_index": edge,
                    "time_s": round(edge / fs, 2),
                    "size_uv": float(np.median(shift[:, best])),
                }
            )
            group = []
        if position is not None:
            group.append(int(position))
    return steps


def live_metrics(column, fs: float) -> dict:
    """60 Hz amplitude and 1-40 Hz RMS for one channel window, from the same code as the report."""
    from scripts.acquisition.quality_report import signal_metrics

    values = np.asarray(column, dtype=float).reshape(-1)
    if values.size < int(2 * fs) or not np.all(np.isfinite(values)):
        return {}
    result = signal_metrics(values, fs)
    return {"line_60hz_uv": result["line_60hz_uv"], "rms_1_40_uv": result["rms_1_40_uv"]}


def assess_channel(name: str, column) -> dict:
    """Status of one EEG channel. Samples are microvolts."""
    values = np.asarray(column, dtype=float).reshape(-1)
    empty = {
        "name": name,
        "status": "no_samples",
        "n": 0,
        "median_uv": None,
        "std_uv": None,
        "peak_uv": None,
        "rail_fraction": None,
        "stuck_fraction": None,
    }
    if values.size == 0 or not np.any(np.isfinite(values)):
        return empty
    finite = values[np.isfinite(values)]
    magnitude = np.abs(finite)
    stuck = 0.0
    if finite.size >= 2:
        stuck = float(np.mean(np.abs(np.diff(finite)) < 1e-6))
    report = {
        "name": name,
        "status": "ok",
        "n": int(finite.size),
        "median_uv": float(np.median(finite)),
        "std_uv": float(np.std(finite)),
        "peak_uv": float(np.max(magnitude)),
        "rail_fraction": float(np.mean(magnitude >= RAIL_NEAR_UV)),
        "stuck_fraction": stuck,
    }
    if report["rail_fraction"] >= RAIL_FRACTION_MIN:
        report["status"] = "saturated"
    elif report["std_uv"] < FLAT_STD_UV or report["stuck_fraction"] >= STUCK_FRACTION_MIN:
        report["status"] = "flat"
    elif abs(report["median_uv"]) >= OFFSET_UV:
        report["status"] = "offset"
    return report


def assess_channels(columns, names: list[str], fs: float | None = None) -> list[dict]:
    """columns is channels by samples, in the same order as names.

    With fs, each report also carries line_60hz_uv and rms_1_40_uv when the window is at
    least 2 s long.
    """
    matrix = np.asarray(columns, dtype=float)
    if matrix.ndim != 2:
        matrix = np.zeros((0, 0))
    reports = []
    for index, name in enumerate(names):
        if index >= matrix.shape[0]:
            reports.append(assess_channel(name, []))
        else:
            report = assess_channel(name, matrix[index])
            if fs and report["status"] != "no_samples":
                report.update(live_metrics(matrix[index], fs))
            reports.append(report)
    return reports


def channel_warning(report: dict) -> str | None:
    """One sentence for a channel that is not in range. None when it is ok."""
    name = str(report.get("name") or "channel")
    status = report.get("status")
    if status == "saturated":
        percent = 100.0 * float(report.get("rail_fraction") or 0.0)
        return (
            f"{name} is on the Cyton rail ({percent:.0f}% of samples near ±{CYTON_RAIL_UV:.0f} µV). "
            "That channel is not passing a usable signal."
        )
    if status == "flat":
        return f"{name} looks flat (not connected or not streaming)."
    if status == "offset":
        median = float(report.get("median_uv") or 0.0)
        return (
            f"{name} offset is {median:.0f} µV, past the {OFFSET_UV:.0f} µV rule. "
            "If several channels show it, suspect the shared reference (SRB2) or bias; "
            "if only this one, reseat it."
        )
    if status == "no_samples":
        return f"{name} has no samples."
    return None


def metrics_text(report: dict) -> str:
    """' · hum 4 µV · rms 12 µV' for a report that has them. A ! marks a go/no-go miss."""
    hum = report.get("line_60hz_uv")
    rms = report.get("rms_1_40_uv")
    text = ""
    if hum is not None:
        text += f" 60Hz {float(hum):.0f}{'!' if float(hum) > HUM_WARN_UV else ''}"
    if rms is not None:
        out = not RMS_LOW_UV <= float(rms) <= RMS_HIGH_UV
        text += f" rms {float(rms):.0f}{'!' if out else ''}"
    return text


def metrics_out_of_range(report: dict) -> bool:
    hum = report.get("line_60hz_uv")
    rms = report.get("rms_1_40_uv")
    if hum is not None and float(hum) > HUM_WARN_UV:
        return True
    return rms is not None and not RMS_LOW_UV <= float(rms) <= RMS_HIGH_UV


def format_channel_summary(reports: list[dict]) -> str:
    """One line that names every channel, including the ones that look fine.

    When the window was long enough, each channel also shows its 60 Hz amplitude and 1-40 Hz
    RMS in µV (hum under about 10 and RMS 5-20 are the go/no-go numbers).
    """
    parts = []
    has_metrics = False
    for report in reports:
        name = str(report.get("name") or "?")
        status = report.get("status")
        median = report.get("median_uv")
        median_text = "" if median is None else f" {float(median):.0f} µV"
        extra = metrics_text(report)
        has_metrics = has_metrics or bool(extra)
        if status == "saturated":
            parts.append(f"{name} SATURATED")
        elif status == "flat":
            parts.append(f"{name} FLAT")
        elif status == "offset":
            parts.append(f"{name} OFFSET{median_text}{extra}")
        elif status == "no_samples":
            parts.append(f"{name} NO SAMPLES")
        else:
            parts.append(f"{name}{median_text}{extra}")
    head = "Channels (median, 60 Hz hum, 1-40 Hz rms, µV): " if has_metrics else "Channels: "
    return head + " · ".join(parts)


def channel_status_text(reports: list[dict]) -> tuple[str, bool]:
    """Summary line, and whether any channel needs a look."""
    if not reports:
        return "Channels: waiting for samples.", False
    bad = any(report.get("status") not in (None, "ok") or metrics_out_of_range(report) for report in reports)
    return format_channel_summary(reports), bad


def public_channel_report(reports: list[dict]) -> list[dict]:
    """JSON-ready channel status. Fractions stay precise. Voltages are whole µV."""
    cleaned = []
    for report in reports:
        item = {"name": report.get("name"), "status": report.get("status")}
        for key in ("median_uv", "std_uv", "peak_uv", "line_60hz_uv", "rms_1_40_uv"):
            value = report.get(key)
            if value is None and key in ("line_60hz_uv", "rms_1_40_uv"):
                continue
            item[key] = None if value is None else round(float(value), 1)
        for key in ("rail_fraction", "stuck_fraction"):
            value = report.get(key)
            item[key] = None if value is None else round(float(value), 4)
        cleaned.append(item)
    return cleaned


def list_com_ports() -> list[str]:
    from serial.tools import list_ports

    return [port.device for port in list_ports.comports()]


class BoardSession:
    def __init__(self, com_port: str = "", synthetic: bool = False):
        self.com_port = com_port
        self.synthetic = synthetic
        self.board = None
        self.board_id = None
        self.streaming = False
        self.info: dict = {}

    def connect(self) -> dict:
        from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams

        BoardShim.disable_board_logger()
        params = BrainFlowInputParams()
        if self.synthetic:
            self.board_id = BoardIds.SYNTHETIC_BOARD.value
        else:
            if not self.com_port.strip():
                raise BoardError("Choose the Cyton COM port.")
            self.board_id = BoardIds.CYTON_BOARD.value
            params.serial_port = normalize_com_port(self.com_port)
        board = BoardShim(self.board_id, params)
        try:
            board.prepare_session()
        except Exception as exc:
            try:
                if board.is_prepared():
                    board.release_session()
            except Exception:
                pass
            raise BoardError(
                "Could not open the board. Close the OpenBCI GUI, check the COM port, "
                f"and reconnect the dongle. ({exc})"
            ) from exc
        self.board = board
        eeg_rows = [int(row) for row in BoardShim.get_eeg_channels(self.board_id)]
        # Synthetic reports 16 EEG rows. Tests use the first 8 and say so.
        used = eeg_rows[:8] if self.synthetic else eeg_rows
        description = BoardShim.get_board_descr(self.board_id)
        self.info = {
            "board_id": int(self.board_id),
            "board_name": "Synthetic" if self.synthetic else "Cyton",
            "synthetic": self.synthetic,
            "sampling_rate_hz": int(BoardShim.get_sampling_rate(self.board_id)),
            "eeg_rows_reported": eeg_rows,
            "eeg_rows_used": used,
            "n_eeg_reported": len(eeg_rows),
            "timestamp_row": int(BoardShim.get_timestamp_channel(self.board_id)),
            "marker_row": int(BoardShim.get_marker_channel(self.board_id)),
            "accel_rows": [int(row) for row in BoardShim.get_accel_channels(self.board_id)],
            "num_rows": int(description["num_rows"]),
            "com_port": "" if self.synthetic else normalize_com_port(self.com_port),
            "channel_names": channel_names(),
        }
        return self.info

    def ready_message(self) -> tuple[bool, str]:
        if not self.info:
            return False, "Not connected."
        reported = self.info["n_eeg_reported"]
        if self.synthetic:
            if len(self.info["eeg_rows_used"]) != 8:
                return False, "Synthetic board did not expose 8 EEG rows."
            return True, (
                "Synthetic board. The first 8 EEG rows are labeled with the project map. "
                "This recording is excluded from scores."
            )
        if reported != 8:
            return False, f"BrainFlow reported {reported} EEG channels. Start stays off until it reports 8."
        return True, "Cyton connected. BrainFlow reports 8 EEG channels."

    def start_stream(self, buffer_size: int = 450000) -> None:
        if self.board is None:
            raise BoardError("Connect the board before streaming.")
        self.board.start_stream(buffer_size)
        self.streaming = True

    def insert_marker(self, value: float) -> None:
        if self.board is None or not self.streaming:
            raise BoardError("The stream is not running, so the marker was not inserted.")
        self.board.insert_marker(float(value))

    def pull(self):
        if self.board is None or not self.streaming:
            return None
        data = self.board.get_board_data()
        if data is None or data.size == 0:
            return None
        return data

    def check_stream(self, seconds: float = 3.0) -> list[str]:
        """Start, wait, pull, stop. The session stays prepared."""
        self.start_stream()
        try:
            time.sleep(seconds)
            data = self.pull()
        finally:
            self.stop_stream_only()
        return self._signal_warnings(data)

    def _signal_warnings(self, data) -> list[str]:
        names = list(self.info.get("channel_names") or [])
        if data is None:
            self.info["channel_report"] = []
            self.info["all_flat"] = False
            return ["No samples arrived during the signal check."]
        rows = [int(row) for row in self.info.get("eeg_rows_used") or []]
        columns = [np.asarray(data[row], dtype=float) for row in rows if int(row) < len(data)]
        matrix = np.vstack(columns) if columns else np.zeros((0, 0))
        reports = assess_channels(matrix, names, float(self.info.get("sampling_rate_hz") or 0) or None)
        self.info["channel_report"] = reports
        flat = sum(1 for report in reports if report["status"] == "flat")
        self.info["all_flat"] = bool(names) and flat == len(names)
        return [text for report in reports if (text := channel_warning(report))]

    def stop_stream_only(self) -> None:
        if self.board is not None and self.streaming:
            try:
                self.board.stop_stream()
            except Exception:
                pass
        self.streaming = False

    def stop_and_release(self) -> None:
        board = self.board
        self.board = None
        self.streaming = False
        if board is None:
            return
        try:
            if board.is_prepared():
                try:
                    board.stop_stream()
                except Exception:
                    pass
                board.release_session()
        except Exception:
            pass
