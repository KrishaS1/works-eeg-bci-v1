"""Program C. A four-item menu driven by one imagery window at a time.

FEET moves to the next item. FISTS selects it. Below the locked threshold the
menu says it is not sure and does not move. Unsure is not a class.

The eyes task is the fail-safe: eyes open (FEET slot) moves the highlight and
eyes closed (FISTS slot) selects it, from that person's separate eyes lock.

The hand_arithmetic task (WP4) reads SUBTRACT (FEET slot) as move and RIGHT HAND
(FISTS slot) as select, from its own lock in models/subject_specific/<ID>/hand_arithmetic/.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import joblib
import numpy as np

from scripts.acquisition.board_session import (
    BoardError,
    BoardSession,
    assess_channels,
    channel_status_text,
    list_com_ports,
    public_channel_report,
)
from scripts.acquisition.sound import TonePlayer
from scripts.common.config import DEMO_LOG_ROOT, MODELS_ROOT, RESULTS_ROOT, TASKS, load_demo, normalize_participant_id
from scripts.common.participants import list_participant_ids
from scripts.demo.decisions import DecisionError, MenuSession

ACTION_GUIDE = "FEET moves the highlight. FISTS selects the highlighted item."
# What each task says and plays. names maps the model slot to the words shown.
TASK_TEXT = {
    "imagery": {
        "title": "Imagery: FEET moves, FISTS selects",
        "guide": ACTION_GUIDE,
        "prompt": "Imagine now. FEET moves the highlight. FISTS selects the highlighted item. Do not move.",
        "names": {"FISTS": "FISTS", "FEET": "FEET"},
        "start_tone": "cue",
        "end_tone": "stop",
    },
    "eyes": {
        "title": "Eyes (fail-safe): the highlight moves on by itself, eyes closed selects",
        "guide": "The highlight moves on after every window. Close your eyes after the tone to select it.",
        "prompt": (
            "Now. Close your eyes to select the highlighted item, or keep looking to let it move on. "
            "Open them at the two high tones."
        ),
        "names": {"FISTS": "EYES CLOSED", "FEET": "EYES OPEN"},
        "start_tone": "cue",
        "end_tone": "open",
        # Live eyes-open windows are less certain than eyes-closed ones, so only a select needs the threshold.
        "scan": True,
    },
    "hand_arithmetic": {
        "title": "Hand / subtract: SUBTRACT moves, RIGHT HAND selects",
        "guide": "Silent subtraction moves the highlight. Imagining the RIGHT HAND selects the highlighted item.",
        "prompt": (
            "Now. Count down by 7s silently to move the highlight, or imagine squeezing your RIGHT HAND "
            "to select it. Do not move."
        ),
        "names": {"FISTS": "RIGHT HAND", "FEET": "SUBTRACT"},
        # The collector plays cue at onset and stop as rest starts; the live epoch hears the same.
        "start_tone": "cue",
        "end_tone": "stop",
    },
}
FILTER_PAD_S = 1.0
# The epoch includes the sample at 4.0 s, as MNE does in notebook 11. This tail
# is not imagery. It keeps that sample, and a little filter context, in the buffer.
EPOCH_TAIL_S = 0.25
MODEL_NAMES = ("csp_lda", "tangent_svm", "mdm", "eyes_alpha")


def _with_probabilities(instruction: str, result: dict, names: dict[str, str]) -> str:
    probabilities = result.get("probabilities") or {}
    fists = probabilities.get("FISTS")
    feet = probabilities.get("FEET")
    if fists is None or feet is None:
        return instruction
    return f"{instruction} {names['FISTS']} {float(fists):.2f}, {names['FEET']} {float(feet):.2f}."


def feedback_text(result: dict, task: str = "imagery") -> tuple[str, str]:
    """Instruction line and progress line after one decision."""
    names = TASK_TEXT[task]["names"]
    guide = TASK_TEXT[task]["guide"]
    read_as = str(result.get("read_as") or "")
    item = str(result.get("item") or "")
    if result.get("reason") == "scoring_error":
        detail = str(result.get("scoring_error") or "scoring failed")
        return f"This window could not be scored. The menu did not move. {detail}", guide
    if result.get("action") == "select":
        instruction = f"Read as {names['FISTS']}. Selected {item}."
        spoken = str(result.get("spoken") or "")
        if spoken:
            instruction = f"{instruction} {spoken}"
        return _with_probabilities(instruction, result, names), "The list stayed on this screen."
    if result.get("action") == "next" and result.get("reason") == "scan_advance":
        heard = names.get(read_as, read_as) if read_as else "unclear"
        instruction = f"Read as {heard}, not a confident {names['FISTS']}. Highlight moved on to {item}."
        return _with_probabilities(instruction, result, names), "The list stayed on this screen."
    if result.get("action") == "next":
        instruction = f"Read as {names['FEET']}. Highlight moved to {item}."
        return _with_probabilities(instruction, result, names), "The list stayed on this screen."
    if read_as in ("FISTS", "FEET"):
        instruction = f"Read as {names[read_as]}. Not sure, so the menu did not move."
        return _with_probabilities(instruction, result, names), guide
    return "Not sure. The menu did not move.", guide


def score_window(decoder, buffer, sfreq: float, cue_index: int, menu: MenuSession, now: float) -> dict:
    """Score one open window. A scoring failure abstains and names the error."""
    try:
        label, confidence, probabilities = decoder.predict_microvolts(buffer, sfreq, cue_index)
    except Exception as exc:
        item = menu.current
        if menu.phase == "open":
            menu.phase = "idle"
        return {
            "action": "not_sure",
            "reason": "scoring_error",
            "item": item.get("label", ""),
            "spoken": "",
            "moved": False,
            "read_as": "",
            "confidence": None,
            "probabilities": {"FISTS": None, "FEET": None},
            "scoring_error": f"{type(exc).__name__}: {exc}",
        }
    result = menu.close_window(label, confidence, now)
    result["confidence"] = round(float(confidence), 4)
    result["probabilities"] = {name: round(float(value), 4) for name, value in probabilities.items()}
    result["scoring_error"] = ""
    return result


def official_score_text(participant_id: str, results_root: Path | None = None, task: str = "imagery") -> str:
    from scripts.evaluation.evaluate_model import results_filename

    path = (results_root or RESULTS_ROOT) / participant_id / results_filename(task)
    if not path.exists():
        return "No later-day score yet. No personal accuracy is claimed."
    payload = json.loads(path.read_text(encoding="utf-8"))
    score = payload.get("headline_balanced_accuracy")
    if score is None:
        return "No later-day score yet. No personal accuracy is claimed."
    text = f"Official pair balanced accuracy, calibration alignment: {float(score):.2f}."
    aligned = payload.get("headline_balanced_accuracy_ea")
    if aligned is not None:
        text += f" Test session realigned on its own trials: {float(aligned):.2f}."
    if task == "eyes":
        text += f" The menu uses the eyes closed/open lock ({payload.get('locked_model')})."
    else:
        text += " The menu uses the tuned tangent-space SVM after Euclidean alignment."
    if not payload.get("protocols_matched"):
        text += " Train and test protocols differed."
    return text


def load_locked_decoder(participant_id: str, models_root: Path | None = None, task: str = "imagery"):
    """Load this person's headline lock for one task. Another person's folder is not opened."""
    participant_id = normalize_participant_id(participant_id)
    if task not in TASKS:
        raise DecisionError(f"Unknown task {task}.")
    root = (models_root or MODELS_ROOT).resolve()
    person = (root / participant_id).resolve()
    if person.parent != root:
        raise DecisionError("Participant ID cannot point outside the model folder.")
    directory = person if task == "imagery" else (person / task).resolve()
    lock_path = directory / "lock.json"
    if not lock_path.exists():
        raise DecisionError(f"No locked {task} model for {participant_id}. The demo will not start.")
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    if payload.get("participant_id") != participant_id:
        raise DecisionError("This lock file belongs to a different participant.")
    if payload.get("task", "imagery") != task:
        raise DecisionError(f"This lock is for the {payload.get('task')} task, not {task}.")
    name = str(payload.get("locked_model", ""))
    if name not in MODEL_NAMES:
        raise DecisionError("The lock names a model this demo does not run.")
    model_path = (directory / f"{name}.joblib").resolve()
    if model_path.parent != directory or not model_path.exists():
        raise DecisionError(f"The locked {name} file is not in {participant_id}'s folder.")
    decoder = joblib.load(model_path)
    if getattr(decoder, "participant_id", "") != participant_id:
        raise DecisionError("The saved decoder belongs to a different participant.")
    payload["alignment_in_use"] = "training session"
    if payload.get("realign_per_session"):
        from scripts.demo.realign import todays_realignment

        matrix, sentence = todays_realignment(directory)
        if matrix is not None:
            decoder.alignment = matrix
        payload["alignment_in_use"] = sentence
    return decoder, payload


def speak(text: str) -> None:
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception:
        return


class DemoApp:
    def __init__(self):
        self.demo_cfg = load_demo()
        # Same cue and stop tones as the collector, so the epoch matches training.
        self.play = TonePlayer()
        self.root = tk.Tk()
        self.root.title("OpenBCI assistive menu")
        self.root.geometry("900x720")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.queue = queue.Queue()
        self.board = None
        self.decoder = None
        self.lock = None
        self.menu = None
        self.buffer = np.zeros((8, 0))
        self.cue_index = None
        self.token = 0
        self.sfreq = 250.0
        self.eeg_rows: list[int] = []
        self.stream_warnings: list[str] = []
        self._closing = False
        self.participant = tk.StringVar()
        self.task = tk.StringVar(value="imagery")
        self.com_port = tk.StringVar()
        self.synthetic = tk.BooleanVar(value=False)
        self._build()
        self._refresh_participants()
        self._refresh_ports()
        self.root.after(100, self._poll_queue)

    def run(self) -> None:
        self.root.mainloop()

    def _build(self) -> None:
        self.setup = tk.Frame(self.root, padx=16, pady=12)
        self.setup.pack(fill="both", expand=True)
        tk.Label(self.setup, text="Participant").pack(anchor="w")
        self.participant_combo = ttk.Combobox(self.setup, textvariable=self.participant, state="readonly", width=12)
        self.participant_combo.pack(anchor="w", pady=4)
        self.participant_combo.bind("<<ComboboxSelected>>", lambda _event: self._load_person())
        task_row = tk.Frame(self.setup)
        task_row.pack(anchor="w", pady=4)
        tk.Label(task_row, text="Task").pack(anchor="w")
        for name in TASKS:
            tk.Radiobutton(
                task_row, text=TASK_TEXT[name]["title"], variable=self.task, value=name, command=self._load_person
            ).pack(anchor="w")
        self.person_status = tk.Label(self.setup, text="Choose a participant.", justify="left", wraplength=760)
        self.person_status.pack(anchor="w", pady=6)
        row = tk.Frame(self.setup)
        row.pack(anchor="w", pady=4)
        tk.Label(row, text="COM port").pack(side="left")
        self.port_combo = ttk.Combobox(row, textvariable=self.com_port, width=12)
        self.port_combo.pack(side="left", padx=6)
        tk.Button(row, text="Refresh", command=self._refresh_ports).pack(side="left")
        tk.Checkbutton(self.setup, text="Synthetic board (practice only, not a scored session)", variable=self.synthetic).pack(anchor="w")
        buttons = tk.Frame(self.setup)
        buttons.pack(anchor="w", pady=8)
        tk.Button(buttons, text="Connect", command=self._connect).pack(side="left")
        self.begin_button = tk.Button(buttons, text="Begin demo", command=self._begin, state="disabled")
        self.begin_button.pack(side="left", padx=8)
        tk.Button(buttons, text="Exit", command=self._on_close).pack(side="left")
        self.board_status = tk.Label(self.setup, text="Not connected.", justify="left", wraplength=760)
        self.board_status.pack(anchor="w", pady=8)

        self.run_frame = tk.Frame(self.root, bg="black")
        self.feedback_label = tk.Label(
            self.run_frame, text="", fg="white", bg="black", font=("Arial", 28, "bold"), wraplength=1100
        )
        self.feedback_label.pack(pady=(28, 12))
        self.items_frame = tk.Frame(self.run_frame, bg="black")
        self.items_frame.pack(expand=True)
        self.item_labels = []
        for item in self.demo_cfg["items"]:
            label = tk.Label(
                self.items_frame,
                text=item["label"],
                fg="white",
                bg="black",
                font=("Arial", 32, "bold"),
                width=18,
                pady=4,
            )
            label.pack(pady=3)
            self.item_labels.append(label)
        self.phase_label = tk.Label(
            self.run_frame, text="", fg="gray80", bg="black", font=("Arial", 20), wraplength=1100
        )
        self.phase_label.pack(pady=12)
        self.channel_label = tk.Label(
            self.run_frame,
            text="Channels: waiting for samples.",
            fg="gray70",
            bg="black",
            font=("Arial", 14),
            wraplength=1100,
            justify="center",
        )
        controls = tk.Frame(self.run_frame, bg="black")
        controls.pack(side="bottom", pady=16)
        tk.Button(controls, text="Abort", font=("Arial", 16), command=self._abort).pack(side="left", padx=8)
        self.channel_label.pack(side="bottom", pady=(0, 4))

    def _refresh_participants(self) -> None:
        ids = list_participant_ids()
        self.participant_combo["values"] = ids

    def _refresh_ports(self) -> None:
        ports = list_com_ports()
        self.port_combo["values"] = ports
        if ports and not self.com_port.get():
            self.com_port.set(ports[0])

    def _load_person(self) -> None:
        participant_id = self.participant.get().strip()
        self.decoder = None
        self.lock = None
        self.menu = None
        if not participant_id:
            self.person_status.config(text="Choose a participant.")
            self._update_begin()
            return
        try:
            self.decoder, self.lock = load_locked_decoder(participant_id, task=self.task.get())
        except (DecisionError, OSError, ValueError) as exc:
            self.person_status.config(text=str(exc))
            self._update_begin()
            return
        self.menu = MenuSession(
            self.demo_cfg["items"],
            float(self.lock["threshold"]),
            float(self.demo_cfg["cooldown_s"]),
            scan=bool(TASK_TEXT[self.task.get()].get("scan", False)),
        )
        source = self.lock.get("threshold_source", "")
        threshold_note = f"Abstain below {float(self.lock['threshold']):.2f}."
        if source == "default_aggressive":
            threshold_note += " No coverage curve yet, so the demo abstains aggressively."
        self.person_status.config(
            text=(
                f"{participant_id}\n{official_score_text(participant_id, task=self.task.get())}\n"
                f"{threshold_note}\nLocked model: {self.lock['locked_model']}. "
                f"Alignment: {self.lock.get('alignment_in_use', 'training session')}"
            )
        )
        self._update_begin()

    def _update_begin(self) -> None:
        ready = self.decoder is not None and self.board is not None
        self.begin_button.config(state="normal" if ready else "disabled")

    def _connect(self) -> None:
        if self.board is not None:
            self.board.stop_and_release()
            self.board = None
        self.board_status.config(text="Connecting...")
        self.begin_button.config(state="disabled")
        synthetic = bool(self.synthetic.get())
        port = self.com_port.get()

        def worker():
            session = BoardSession(port, synthetic=synthetic)
            try:
                session.connect()
                warnings = session.check_stream(3.0)
                self.queue.put(("connected", session, warnings))
            except Exception as exc:
                session.stop_and_release()
                self.queue.put(("connect_error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        try:
            message = self.queue.get_nowait()
        except queue.Empty:
            message = None
        if message is not None:
            kind = message[0]
            if kind == "connected":
                self.board = message[1]
                self.stream_warnings = message[2]
                self._show_board()
            elif kind == "connect_error":
                self.board = None
                self.board_status.config(text=message[1])
        self._update_begin()
        self.root.after(100, self._poll_queue)

    def _show_board(self) -> None:
        info = self.board.info
        ok, ready = self.board.ready_message()
        text = ready
        summary, _bad = channel_status_text(list(info.get("channel_report") or []))
        if info.get("channel_report"):
            text += "\n" + summary
        if self.stream_warnings:
            text += "\n" + "\n".join(self.stream_warnings)
        self.board_status.config(text=text)
        if not ok or (info.get("all_flat") and not self.board.synthetic):
            self.board.stop_and_release()
            self.board = None

    def _begin(self) -> None:
        if self.board is None or self.decoder is None or self.menu is None:
            return
        self.sfreq = float(self.board.info["sampling_rate_hz"])
        self.eeg_rows = [int(row) for row in self.board.info["eeg_rows_used"]]
        try:
            self.board.start_stream()
        except BoardError as exc:
            messagebox.showerror("Demo", str(exc))
            return
        self.setup.pack_forget()
        self.run_frame.pack(fill="both", expand=True)
        self.root.attributes("-fullscreen", True)
        self._set_feedback(
            TASK_TEXT[self.task.get()]["guide"],
            "All choices stay on this screen. The first decision starts on its own. Do not move.",
        )
        self.root.after(1500, lambda: self._show_idle(self.token))

    def _paint_items(self) -> None:
        if self.menu is None:
            return
        for index, label in enumerate(self.item_labels):
            name = self.menu.items[index]["label"]
            chosen = index == self.menu.index
            label.config(
                text=f"▶  {name}" if chosen else f"    {name}",
                fg="black" if chosen else "white",
                bg="#f4d35e" if chosen else "black",
            )

    def _set_phase(self, phase: str) -> None:
        self.phase_label.config(text=phase)
        self._paint_items()
        self.root.update_idletasks()

    def _set_feedback(self, feedback: str, phase: str) -> None:
        self.feedback_label.config(text=feedback)
        self._set_phase(phase)

    def _show_idle(self, token: int | None = None) -> None:
        if token is not None and token != self.token:
            return
        if self.menu is None or not self.run_frame.winfo_ismapped():
            return
        self._paint_items()
        self._start_decision()

    def _start_decision(self, token: int | None = None) -> None:
        if token is not None and token != self.token:
            return
        if self.menu is None or self.board is None or not self.run_frame.winfo_ismapped():
            return
        try:
            opened = self.menu.open_window(time.monotonic())
        except DecisionError as exc:
            self.phase_label.config(text=str(exc))
            return
        if not opened:
            retry = self.token
            self.root.after(200, lambda: self._start_decision(retry))
            return
        self.buffer = np.zeros((8, 0))
        self.cue_index = None
        self.token += 1
        token = self.token
        self._pull(token)
        self._set_phase("Get ready. Keep still. The decision has not started.")
        self.root.after(int(FILTER_PAD_S * 1000), lambda: self._ready(token))

    def _ready(self, token: int) -> None:
        if token != self.token:
            return
        self._set_phase("Rest. Do not move.")
        delay = int(round(float(self.demo_cfg["ready_s"]) * 1000))
        self.root.after(delay, lambda: self._imagery(token))

    def _imagery(self, token: int) -> None:
        if token != self.token:
            return
        if not self._pull_into_buffer():
            return
        # Drain first, then show. Samples still on the board are the post-cue epoch.
        text = TASK_TEXT[self.task.get()]
        self._set_phase(text["prompt"])
        self.cue_index = int(self.buffer.shape[1])
        self.play(text["start_tone"])
        delay = int(round((float(self.demo_cfg["imagery_s"]) + EPOCH_TAIL_S) * 1000))
        self.root.after(delay, lambda: self._decide(token))

    def _decide(self, token: int) -> None:
        if token != self.token or self.cue_index is None:
            return
        self.play(TASK_TEXT[self.task.get()]["end_tone"])
        if not self._pull_into_buffer():
            return
        self.token += 1
        reports = self._recent_channel_reports()
        self._show_channels(reports)
        result = score_window(
            self.decoder, self.buffer, self.sfreq, self.cue_index, self.menu, time.monotonic()
        )
        result["channels"] = public_channel_report(reports)
        self._apply(result)

    def _apply(self, result: dict) -> None:
        if result["reason"] == "no_open_window":
            return
        self._log(result)
        instruction, progress = feedback_text(result, self.task.get())
        self._set_feedback(instruction, progress)
        if result["action"] == "select" and result["spoken"]:
            threading.Thread(target=speak, args=(result["spoken"],), daemon=True).start()
        shown = self.token
        pause = int(float(self.demo_cfg["cooldown_s"]) * 1000) + 100
        self.root.after(pause, lambda: self._show_idle(shown))

    def _pull(self, token: int) -> None:
        if token != self.token or self.board is None:
            return
        if not self._pull_into_buffer():
            return
        self.root.after(200, lambda: self._pull(token))

    def _pull_into_buffer(self) -> bool:
        if self.board is None:
            return False
        try:
            chunk = self.board.pull()
        except Exception:
            self._lost_board("The Cyton stream stopped. No further action will be sent.")
            return False
        if chunk is None:
            return True
        rows = np.asarray(chunk[self.eeg_rows], dtype=np.float64)
        self.buffer = rows if self.buffer.size == 0 else np.concatenate([self.buffer, rows], axis=1)
        self._show_channels(self._recent_channel_reports())
        keep = int(round(30 * self.sfreq))
        if self.buffer.shape[1] > keep:
            extra = self.buffer.shape[1] - keep
            self.buffer = self.buffer[:, extra:]
            if self.cue_index is not None:
                self.cue_index -= extra
        return True

    def _recent_channel_reports(self) -> list[dict]:
        if self.buffer.size == 0 or self.buffer.shape[1] == 0:
            return []
        names = []
        if self.board is not None:
            names = list(self.board.info.get("channel_names") or [])
        if not names:
            names = [f"CH{index}" for index in range(1, self.buffer.shape[0] + 1)]
        n = max(1, int(round(2 * self.sfreq)))
        return assess_channels(self.buffer[:, -n:], names)

    def _show_channels(self, reports: list[dict]) -> None:
        if not hasattr(self, "channel_label"):
            return
        text, bad = channel_status_text(reports)
        self.channel_label.config(text=text, fg="#ffb703" if bad else "gray70")

    def _log(self, result: dict) -> None:
        if not self.participant.get():
            return
        folder = DEMO_LOG_ROOT / self.participant.get()
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        payload = {"time": datetime.now().isoformat(timespec="seconds"), "task": self.task.get(), **result}
        (folder / f"{stamp}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _abort(self) -> None:
        self.token += 1
        if self.menu is not None and self.menu.phase == "open":
            self.menu.phase = "idle"
        self._release()
        self._return_to_setup("Demo stopped. The board was released.")

    def _lost_board(self, text: str) -> None:
        self.token += 1
        if self.menu is not None and self.menu.phase == "open":
            self.menu.phase = "idle"
        self._release()
        self._return_to_setup(text)

    def _release(self) -> None:
        if self.board is not None:
            self.board.stop_and_release()
            self.board = None

    def _return_to_setup(self, text: str) -> None:
        if self._closing:
            self.root.destroy()
            return
        self.root.attributes("-fullscreen", False)
        self.run_frame.pack_forget()
        self.setup.pack(fill="both", expand=True)
        self.board_status.config(text=text)
        self._update_begin()

    def _on_close(self) -> None:
        if self.menu is not None and self.menu.phase == "open":
            if not messagebox.askyesno("Exit", "A decision window is open. Stop without sending an action?"):
                return
        self._closing = True
        self.token += 1
        if self.menu is not None:
            self.menu.phase = "idle"
        self._release()
        self.root.destroy()


def main() -> None:
    DemoApp().run()


if __name__ == "__main__":
    main()
