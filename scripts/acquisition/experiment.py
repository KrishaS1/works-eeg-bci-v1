"""Trial order and the non-blocking cue clock.

Cue text and insert_marker run in the same callback. The callback updates the
window, flushes idle drawing, then inserts one marker. It does not sleep.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.acquisition.board_session import assess_channels, detect_common_steps
from scripts.acquisition.sound import TonePlayer
from scripts.common.config import SessionConfig, load_cue_set, marker_codes


# Seconds of EEG kept for the live channel line and the reference-step watch.
TAIL_S = 4.0
METRICS_EVERY = 4


@dataclass
class Phase:
    kind: str
    duration_s: float | None
    display: str
    instruction: str
    marker: int | None
    progress: str
    block_index: int | None = None
    trial_in_block: int | None = None
    trial_in_session: int | None = None
    condition: str | None = None
    wait_for_key: bool = False
    sound: str | None = None


def build_phases(
    config: SessionConfig,
    codes: dict[str, int] | None = None,
    instructions: dict[str, str] | None = None,
    alpha_seconds: float = 20.0,
) -> list[Phase]:
    codes = codes or marker_codes()
    cues = config.cue_set or load_cue_set()
    instructions = instructions or cues.instruction
    timing = config.timing
    phases: list[Phase] = []
    if config.alpha_check:
        phases.extend(
            [
                Phase("alpha", alpha_seconds, "EYES OPEN", "Keep your eyes open. Do not move.", codes["eyes_open_1"], ""),
                Phase(
                    "alpha",
                    alpha_seconds,
                    "EYES CLOSED",
                    "Close your eyes at the low tone. Open them at the two high tones.",
                    codes["eyes_closed"],
                    "",
                    sound="close",
                ),
                Phase("alpha", alpha_seconds, "EYES OPEN", "Keep your eyes open. Do not move.", codes["eyes_open_2"], "", sound="open"),
            ]
        )
    phases.append(
        Phase(
            "baseline",
            timing.baseline_pre_s,
            "+",
            "Rest. Keep your eyes open and do not move.",
            codes["baseline_start"],
            "",
            condition="baseline_start",
        )
    )
    session_trial = 0
    for block_number, order in enumerate(config.block_orders, start=1):
        n_in_block = len(order)
        for trial_in_block, condition in enumerate(order, start=1):
            session_trial += 1
            progress = f"Block {block_number} of {config.n_blocks} · Trial {trial_in_block} of {n_in_block}"
            phases.append(
                Phase(
                    "fixation",
                    timing.fixation_s,
                    "+",
                    "",
                    None,
                    progress,
                    block_number,
                    trial_in_block,
                    session_trial,
                    condition,
                )
            )
            marker = codes["fists"] if condition == "FISTS" else codes["feet"]
            phases.append(
                Phase(
                    "cue",
                    timing.imagery_s,
                    cues.display[condition],
                    instructions[condition],
                    marker,
                    progress,
                    block_number,
                    trial_in_block,
                    session_trial,
                    condition,
                    sound=(cues.sound or {}).get(condition),
                )
            )
            phases.append(
                Phase(
                    "rest",
                    timing.rest_s,
                    "+",
                    "",
                    None,
                    progress,
                    block_number,
                    trial_in_block,
                    session_trial,
                    condition,
                    sound=(cues.end_sound or {}).get(condition),
                )
            )
        if block_number != config.n_blocks:
            phases.append(
                Phase(
                    "break",
                    None,
                    "Rest",
                    "Press Space when you are ready to continue.",
                    None,
                    f"Block {block_number} of {config.n_blocks} finished",
                    wait_for_key=True,
                )
            )
    phases.append(
        Phase(
            "baseline",
            timing.baseline_post_s,
            "+",
            "Rest. Keep still.",
            None,
            "",
            condition="baseline_end",
        )
    )
    phases.append(
        Phase(
            "end",
            0.5,
            "Done",
            "Recording finished.",
            codes["experiment_end"],
            "",
            condition="experiment_end",
            sound="end",
        )
    )
    return phases


def concat_chunks(chunks: list, num_rows: int) -> np.ndarray:
    if not chunks:
        return np.zeros((num_rows, 0), dtype=np.float64)
    return np.concatenate([np.asarray(chunk) for chunk in chunks], axis=1)


class ExperimentController:
    """Walks a phase list with Tk after(). One token cancels every pending callback."""

    def __init__(self, root, board, config: SessionConfig, view, phases: list[Phase], on_finished, play=None):
        self.root = root
        self.board = board
        self.config = config
        self.view = view
        self.phases = phases
        self.on_finished = on_finished
        self.play = play if play is not None else TonePlayer()
        self.chunks: list = []
        self.events: list[dict] = []
        self.index = 0
        self.token = 0
        self.pulling = False
        self.finished = False
        self._tail_eeg = None
        self._tail_stamps = None
        self._pulls = 0
        self._last_metrics: dict = {}
        self.live_step_times: list[float] = []
        self.pending_steps: list[tuple[float, float]] = []

    def start(self) -> None:
        self.token += 1
        token = self.token
        self.board.start_stream()
        self.pulling = True
        self._pull(token)
        self._enter(token)

    def abort(self) -> None:
        self._finish("aborted")

    def _pull(self, token: int) -> None:
        if token != self.token or not self.pulling:
            return
        try:
            chunk = self.board.pull()
        except Exception:
            chunk = None
        if chunk is not None:
            self.chunks.append(chunk)
            try:
                self._report_channels(chunk)
                self._watch_reference(chunk)
            except Exception:
                # Display-only checks must never stop the recording.
                pass
        self.root.after(500, lambda: self._pull(token))

    def _tail_add(self, chunk) -> bool:
        """Keep the last TAIL_S seconds of EEG (µV) and timestamps for the display checks."""
        info = self.board.info or {}
        rows = [int(row) for row in info.get("eeg_rows_used") or []]
        matrix = np.asarray(chunk)
        stamp_row = info.get("timestamp_row")
        if matrix.ndim != 2 or not rows or max(rows) >= matrix.shape[0] or stamp_row is None:
            return False
        fs = float(info.get("sampling_rate_hz") or 250)
        keep = int(TAIL_S * fs)
        eeg = matrix[rows]
        stamps = matrix[int(stamp_row)]
        if self._tail_eeg is None:
            self._tail_eeg, self._tail_stamps = eeg, stamps
        else:
            self._tail_eeg = np.concatenate([self._tail_eeg, eeg], axis=1)[:, -keep:]
            self._tail_stamps = np.concatenate([self._tail_stamps, stamps])[-keep:]
        return True

    def _report_channels(self, chunk) -> None:
        show = getattr(self.view, "show_channels", None)
        if show is None or self.board is None:
            return
        if not self._tail_add(chunk):
            return
        info = self.board.info or {}
        names = list(info.get("channel_names") or [])
        fs = float(info.get("sampling_rate_hz") or 250)
        # Hum and RMS need a 4 s window and about 17 ms of filtering, so they are refreshed
        # every METRICS_EVERY pulls (2 s) and the last values are shown in between.
        self._pulls += 1
        if self._pulls % METRICS_EVERY == 1 or not self._last_metrics:
            reports = assess_channels(self._tail_eeg, names, fs)
            self._last_metrics = {
                r["name"]: {k: r[k] for k in ("line_60hz_uv", "rms_1_40_uv") if k in r} for r in reports
            }
        else:
            reports = assess_channels(self._tail_eeg, names)
            for report in reports:
                report.update(self._last_metrics.get(report["name"], {}))
        show(reports)

    def _watch_reference(self, chunk) -> None:
        """Note all-channel steps for the next block break. Runs in the pull callback, not the cue one."""
        if self._tail_eeg is None or self._tail_stamps is None:
            return
        fs = float((self.board.info or {}).get("sampling_rate_hz") or 250)
        for step in detect_common_steps(self._tail_eeg, fs):
            stamp = float(self._tail_stamps[min(step["sample_index"], self._tail_stamps.size - 1)])
            if any(abs(stamp - known) < 1.5 for known in self.live_step_times):
                continue
            self.live_step_times.append(stamp)
            self.pending_steps.append((stamp, step["size_uv"]))

    def _instruction_for(self, phase: Phase) -> str:
        """At a block break, add the reference-step warning (display only; Space still continues)."""
        if phase.kind != "break" or not self.pending_steps:
            return phase.instruction
        count = len(self.pending_steps)
        sizes = ", ".join(f"{size:+.0f} µV" for _stamp, size in self.pending_steps[:3])
        note = (
            f"Reference moved {count}x this block ({sizes}). Check the ear clips before the next block."
        )
        self.pending_steps = []
        return phase.instruction + "\n" + note

    def _enter(self, token: int) -> None:
        if token != self.token or self.finished:
            return
        if self.index >= len(self.phases):
            self._finish("complete")
            return
        phase = self.phases[self.index]
        # Same callback as the marker: draw, flush, then insert once.
        self.view.show_cue(phase.display, self._instruction_for(phase), phase.progress)
        if phase.marker is not None:
            self.board.insert_marker(phase.marker)
            self.events.append(_event_from_phase(phase))
        # The tone starts on its own thread after the marker, so it cannot delay it.
        self.play(phase.sound)
        if phase.wait_for_key:
            self.view.wait_for_space(lambda: self._advance(token))
            return
        delay_ms = int(round(float(phase.duration_s or 0.0) * 1000))
        self.root.after(delay_ms, lambda: self._advance(token))

    def _advance(self, token: int) -> None:
        if token != self.token or self.finished:
            return
        self.index += 1
        self._enter(token)

    def _finish(self, status: str) -> None:
        if self.finished:
            return
        self.finished = True
        self.pulling = False
        self.token += 1
        close = getattr(self.play, "close", None)
        if close is not None:
            close()
        try:
            chunk = self.board.pull()
            if chunk is not None:
                self.chunks.append(chunk)
        except Exception:
            pass
        num_rows = int(self.board.info.get("num_rows", 0))
        data = concat_chunks(self.chunks, num_rows)
        self.on_finished(status, data, self.events, self.phases)


def _event_from_phase(phase: Phase) -> dict:
    return {
        "block_index": "" if phase.block_index is None else phase.block_index,
        "trial_in_block": "" if phase.trial_in_block is None else phase.trial_in_block,
        "trial_in_session": "" if phase.trial_in_session is None else phase.trial_in_session,
        "condition": phase.condition or "",
        "marker_value": phase.marker,
        "cue_timestamp": "",
        "trial_order": "" if phase.trial_in_block is None else phase.trial_in_block,
        "movement_flag": False,
        "extreme_amplitude_flag": False,
        "artifact_flag": False,
        "reference_step_flag": False,
        "sample_index": "",
    }
