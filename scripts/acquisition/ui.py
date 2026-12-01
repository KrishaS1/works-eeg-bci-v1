"""Setup screen and fullscreen cues. Widgets are read once, when Start is pressed."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from scripts.acquisition.board_session import (
    BoardError,
    BoardSession,
    channel_status_text,
    list_com_ports,
)
from scripts.acquisition.experiment import ExperimentController, build_phases
from scripts.acquisition.storage import save_session
from scripts.common.config import (
    ConfigError,
    Timing,
    build_session_config,
    channel_names,
    cue_sets,
    default_cue_set_name,
    default_timing,
    estimate_duration_s,
    format_duration,
    load_experiment,
    validate_counts,
)
from scripts.common.participants import list_participant_ids, list_session_summaries, suggest_next_id

DEVIATION_NOTE = (
    "Timing differs from the default. This run will be marked protocol_deviation "
    "and kept out of the headline score."
)


def preview_state(blockers: list[str], timing_differs: bool) -> tuple[list[str], bool]:
    """A timing warning is shown and does not disable Start."""
    lines = list(blockers)
    if timing_differs:
        lines.append(DEVIATION_NOTE)
    return lines, not blockers


class App:
    def __init__(self):
        self.experiment_cfg = load_experiment()
        self.defaults = default_timing(self.experiment_cfg)
        self.root = tk.Tk()
        self.root.title("OpenBCI motor imagery")
        self.root.geometry("980x820")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.queue: queue.Queue = queue.Queue()
        self.board: BoardSession | None = None
        self.controller: ExperimentController | None = None
        self.stream_warnings: list[str] = []
        self._closing = False
        self._applying_preset = False
        self._space_callback = None
        self._build_setup()
        self._build_run()
        self.run_frame.pack_forget()
        self._refresh_participants()
        self._apply_preset()
        self._refresh_ports()
        self._update_preview()
        self.root.after(100, self._poll_queue)

    def run(self) -> None:
        self.root.mainloop()

    def _build_setup(self) -> None:
        self.setup = tk.Frame(self.root, padx=16, pady=12)
        self.setup.pack(fill="both", expand=True)
        header = tk.Label(
            self.setup,
            text="Imagine the movement. Do not physically move.",
            font=("Arial", 16, "bold"),
        )
        header.pack(anchor="w")

        people = tk.LabelFrame(self.setup, text="Participant", padx=8, pady=8)
        people.pack(fill="x", pady=6)
        self.participant_mode = tk.StringVar(value="existing")
        tk.Radiobutton(people, text="Existing", variable=self.participant_mode, value="existing", command=self._on_participant_mode).grid(row=0, column=0, sticky="w")
        tk.Radiobutton(people, text="Add new", variable=self.participant_mode, value="new", command=self._on_participant_mode).grid(row=0, column=1, sticky="w")
        self.participant_combo = ttk.Combobox(people, state="readonly", width=12)
        self.participant_combo.grid(row=0, column=2, padx=8)
        self.participant_combo.bind("<<ComboboxSelected>>", lambda _event: self._show_history())
        self.new_id = tk.StringVar()
        self.new_id_entry = tk.Entry(people, textvariable=self.new_id, width=12)
        self.new_id_entry.grid(row=0, column=3)
        tk.Button(people, text="Refresh", command=self._refresh_participants).grid(row=0, column=4, padx=8)
        self.history = tk.Listbox(people, height=4)
        self.history.grid(row=1, column=0, columnspan=5, sticky="we", pady=6)

        role_box = tk.LabelFrame(self.setup, text="Session role (required)", padx=8, pady=8)
        role_box.pack(fill="x", pady=6)
        self.role = tk.StringVar(value="")
        for value, label in (
            ("pilot", "Pilot"),
            ("train", "Training / calibration"),
            ("heldout_test", "Held-out test"),
            ("demo", "Demo recording"),
        ):
            tk.Radiobutton(role_box, text=label, variable=self.role, value=value, command=self._update_preview).pack(side="left", padx=6)

        size = tk.LabelFrame(self.setup, text="Session size", padx=8, pady=8)
        size.pack(fill="x", pady=6)
        self.session_type = tk.StringVar(value=self.experiment_cfg["ui_defaults"]["session_type"])
        for value, label in (("debug", "Debug"), ("study", "Study"), ("extended", "Extended"), ("custom", "Custom")):
            tk.Radiobutton(size, text=label, variable=self.session_type, value=value, command=self._apply_preset).pack(side="left", padx=6)
        spins = tk.Frame(size)
        spins.pack(fill="x", pady=6)
        tk.Label(spins, text="Trials per class per block").grid(row=0, column=0, sticky="w")
        tk.Label(spins, text="Blocks").grid(row=1, column=0, sticky="w")
        self.trials_per_class = tk.StringVar()
        self.n_blocks = tk.StringVar()
        self.trials_spin = tk.Spinbox(spins, from_=1, to=20, textvariable=self.trials_per_class, width=8, command=self._on_spin)
        self.blocks_spin = tk.Spinbox(spins, from_=1, to=8, textvariable=self.n_blocks, width=8, command=self._on_spin)
        self.trials_spin.grid(row=0, column=1, sticky="w")
        self.blocks_spin.grid(row=1, column=1, sticky="w")
        self.trials_per_class.trace_add("write", lambda *_: self._on_spin())
        self.n_blocks.trace_add("write", lambda *_: self._on_spin())
        self.totals = tk.Label(size, text="", justify="left", font=("Arial", 12))
        self.totals.pack(anchor="w")

        task = tk.LabelFrame(self.setup, text="Cue set (words on the cue screen)", padx=8, pady=8)
        task.pack(fill="x", pady=6)
        self.cue_sets = cue_sets()
        self.cue_label_to_name = {cues.label: name for name, cues in self.cue_sets.items()}
        self.cue_set_label = tk.StringVar(value=self.cue_sets[default_cue_set_name()].label)
        cue_combo = ttk.Combobox(
            task, textvariable=self.cue_set_label, values=list(self.cue_label_to_name), state="readonly", width=60
        )
        cue_combo.pack(side="left")
        cue_combo.bind("<<ComboboxSelected>>", lambda _event: self._update_preview())

        self.alpha = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self.setup,
            text="Alpha check first (20 s eyes open, 20 s closed, 20 s open). Not used for classification.",
            variable=self.alpha,
            command=self._update_preview,
        ).pack(anchor="w")
        ref = tk.Frame(self.setup)
        ref.pack(fill="x", pady=4)
        tk.Label(ref, text="Cap / reference note").pack(side="left")
        self.reference = tk.StringVar()
        tk.Entry(ref, textvariable=self.reference, width=60).pack(side="left", padx=8)

        board = tk.LabelFrame(self.setup, text="Cyton", padx=8, pady=8)
        board.pack(fill="x", pady=6)
        self.com_port = tk.StringVar()
        self.port_combo = ttk.Combobox(board, textvariable=self.com_port, width=18)
        self.port_combo.grid(row=0, column=0, sticky="w")
        tk.Button(board, text="Refresh ports", command=self._refresh_ports).grid(row=0, column=1, padx=6)
        self.synthetic = tk.BooleanVar(value=False)
        tk.Checkbutton(board, text="Synthetic board (no headset, excluded from scores)", variable=self.synthetic).grid(row=0, column=2, sticky="w")
        tk.Button(board, text="Connect", command=self._connect).grid(row=1, column=0, sticky="w", pady=6)
        self.board_status = tk.Label(board, text="Not connected.", justify="left", wraplength=900)
        self.board_status.grid(row=2, column=0, columnspan=3, sticky="w")

        self.advanced_open = False
        tk.Button(self.setup, text="Advanced timing", command=self._toggle_advanced).pack(anchor="w", pady=4)
        self.advanced = tk.LabelFrame(self.setup, text="Advanced timing (seconds)", padx=8, pady=8)
        self.timing_vars = {
            "fixation_s": tk.StringVar(value=str(self.defaults.fixation_s)),
            "imagery_s": tk.StringVar(value=str(self.defaults.imagery_s)),
            "rest_s": tk.StringVar(value=str(self.defaults.rest_s)),
            "baseline_pre_s": tk.StringVar(value=str(self.defaults.baseline_pre_s)),
            "baseline_post_s": tk.StringVar(value=str(self.defaults.baseline_post_s)),
        }
        for row, (key, label) in enumerate(
            (
                ("fixation_s", "Fixation"),
                ("imagery_s", "Imagery"),
                ("rest_s", "Rest"),
                ("baseline_pre_s", "Baseline before"),
                ("baseline_post_s", "Baseline after"),
            )
        ):
            tk.Label(self.advanced, text=label).grid(row=row, column=0, sticky="w")
            entry = tk.Entry(self.advanced, textvariable=self.timing_vars[key], width=8)
            entry.grid(row=row, column=1, sticky="w")
            self.timing_vars[key].trace_add("write", lambda *_: self._update_preview())
        tk.Button(self.advanced, text="Save as default", command=self._save_default).grid(row=0, column=2, padx=12)

        buttons = tk.Frame(self.setup)
        buttons.pack(fill="x", pady=8)
        self.start_button = tk.Button(buttons, text="Start Experiment", command=self._start, state="disabled")
        self.start_button.pack(side="left")
        tk.Button(buttons, text="Exit", command=self._on_close).pack(side="left", padx=8)
        self.preview = tk.Label(self.setup, text="", justify="left", wraplength=920)
        self.preview.pack(anchor="w")

    def _build_run(self) -> None:
        self.run_frame = tk.Frame(self.root, bg="black")
        self.cue_label = tk.Label(self.run_frame, text="+", fg="white", bg="black", font=("Arial", 92, "bold"))
        self.cue_label.pack(expand=True)
        self.instruction_label = tk.Label(
            self.run_frame, text="", fg="white", bg="black", font=("Arial", 22), wraplength=1100
        )
        self.instruction_label.pack(pady=12)
        self.progress_label = tk.Label(self.run_frame, text="", fg="gray80", bg="black", font=("Arial", 16))
        self.progress_label.pack(pady=8)
        self.channel_label = tk.Label(
            self.run_frame,
            text="Channels: waiting for samples.",
            fg="gray70",
            bg="black",
            font=("Arial", 14),
            wraplength=1100,
            justify="center",
        )
        self.continue_button = tk.Button(self.run_frame, text="Continue", font=("Arial", 18), command=self._continue_break)
        self.abort_button = tk.Button(self.run_frame, text="Abort", command=self._abort)
        self.abort_button.pack(side="bottom", pady=16)
        self.channel_label.pack(side="bottom", pady=(0, 4))

    def show_cue(self, display: str, instruction: str, progress: str) -> None:
        self._space_callback = None
        self.root.unbind("<space>")
        self.continue_button.pack_forget()
        self.cue_label.config(text=display)
        self.instruction_label.config(text=instruction)
        self.progress_label.config(text=progress)
        self.root.update_idletasks()

    def show_channels(self, reports: list[dict]) -> None:
        text, bad = channel_status_text(reports)
        self.channel_label.config(text=text, fg="#ffb703" if bad else "gray70")

    def wait_for_space(self, callback) -> None:
        self._space_callback = callback
        self.continue_button.pack(pady=8)
        self.root.bind("<space>", lambda _event: self._continue_break())

    def _continue_break(self) -> None:
        callback = self._space_callback
        self._space_callback = None
        self.root.unbind("<space>")
        self.continue_button.pack_forget()
        if callback is not None:
            callback()

    def _refresh_participants(self) -> None:
        ids = list_participant_ids()
        self.participant_combo["values"] = ids
        if ids and not self.participant_combo.get():
            self.participant_combo.set(ids[0])
        self.new_id.set(suggest_next_id(ids))
        if not ids:
            self.participant_mode.set("new")
        self._on_participant_mode()
        self._show_history()

    def _on_participant_mode(self) -> None:
        new = self.participant_mode.get() == "new"
        self.new_id_entry.config(state="normal" if new else "disabled")
        self.participant_combo.config(state="disabled" if new else "readonly")
        self._show_history()
        self._update_preview()

    def _show_history(self) -> None:
        self.history.delete(0, "end")
        if self.participant_mode.get() != "existing":
            return
        participant_id = self.participant_combo.get().strip()
        if not participant_id:
            return
        try:
            rows = list_session_summaries(participant_id)
        except Exception:
            return
        if not rows:
            self.history.insert("end", "No sessions yet.")
            return
        for row in rows:
            self.history.insert(
                "end",
                f"{row['folder']}   {row['session_role'] or '-'}   {row['session_type'] or '-'}   {row['status'] or '-'}",
            )

    def _apply_preset(self) -> None:
        self._applying_preset = True
        try:
            kind = self.session_type.get()
            preset = self.experiment_cfg["presets"].get(kind)
            if preset:
                self.n_blocks.set(str(preset["n_blocks"]))
                self.trials_per_class.set(str(preset["trials_per_class_per_block"]))
                self.trials_spin.config(state="disabled")
                self.blocks_spin.config(state="disabled")
            else:
                self.trials_spin.config(state="normal")
                self.blocks_spin.config(state="normal")
        finally:
            self._applying_preset = False
        self._update_preview()

    def _on_spin(self) -> None:
        if self._applying_preset:
            return
        if self.session_type.get() != "custom":
            preset = self.experiment_cfg["presets"].get(self.session_type.get(), {})
            differs = str(preset.get("n_blocks")) != self.n_blocks.get() or str(
                preset.get("trials_per_class_per_block")
            ) != self.trials_per_class.get()
            if differs and self.trials_spin.cget("state") == "normal":
                self.session_type.set("custom")
        self._update_preview()

    def _read_timing(self) -> Timing:
        values = {}
        for key, var in self.timing_vars.items():
            text = var.get().strip()
            values[key] = float(text)
        return Timing(**values)

    def _selected_participant(self) -> str:
        if self.participant_mode.get() == "new":
            return self.new_id.get()
        return self.participant_combo.get()

    def _update_preview(self) -> None:
        lines = []
        try:
            per_class = int(self.trials_per_class.get())
            blocks = int(self.n_blocks.get())
            timing = self._read_timing()
        except ValueError:
            self.totals.config(text="Enter whole numbers.")
            self.start_button.config(state="disabled")
            return
        errors = validate_counts(per_class, blocks, self.experiment_cfg["bounds"])
        fists = per_class * blocks
        total = fists * 2
        seconds = estimate_duration_s(blocks, per_class, timing, self.alpha.get())
        cues = self._selected_cue_set()
        self.totals.config(
            text=(
                f"{cues.display['FISTS']} {fists}    {cues.display['FEET']} {fists}    TOTAL {total}\n"
                f"Estimated time: {format_duration(seconds)}"
            )
        )
        if errors:
            lines.extend(errors)
        if not self.role.get():
            lines.append("Choose a session role.")
        elif self.role.get() in ("train", "heldout_test") and not cues.trainable:
            lines.append(f"'{cues.label}' is a check, not the training task. Choose Pilot.")
        if self.board is None:
            lines.append("Connect the Cyton before Start.")
        elif self.board.info.get("all_flat") and not self.board.synthetic:
            lines.append("Every EEG channel looks flat.")
        else:
            ok, message = self.board.ready_message()
            if not ok:
                lines.append(message)
        shown, allowed = preview_state(lines, not timing.matches(self.defaults))
        report = []
        if self.board is not None:
            report = list(self.board.info.get("channel_report") or [])
        bad = [f"{item['name']} {item['status']}" for item in report if item.get("status") not in (None, "ok")]
        if bad:
            shown.append("Signal check: " + ", ".join(bad) + ".")
        self.preview.config(text="\n".join(shown))
        self.start_button.config(state="normal" if allowed else "disabled")

    def _selected_cue_set(self):
        return self.cue_sets[self.cue_label_to_name[self.cue_set_label.get()]]

    def _refresh_ports(self) -> None:
        ports = list_com_ports()
        self.port_combo["values"] = ports
        if ports and not self.com_port.get():
            self.com_port.set(ports[0])

    def _toggle_advanced(self) -> None:
        self.advanced_open = not self.advanced_open
        if self.advanced_open:
            self.advanced.pack(fill="x", pady=4)
        else:
            self.advanced.pack_forget()

    def _save_default(self) -> None:
        if not messagebox.askyesno(
            "Save as default",
            "This changes what the form opens on next time. It does not change the Debug, Study, or Extended definitions.",
        ):
            return
        try:
            from scripts.common.config import save_ui_defaults

            save_ui_defaults(self.session_type.get(), int(self.n_blocks.get()), int(self.trials_per_class.get()))
            self.experiment_cfg = load_experiment()
        except (ConfigError, ValueError) as exc:
            messagebox.showerror("Save as default", str(exc))

    def _connect(self) -> None:
        if self.board is not None:
            self.board.stop_and_release()
            self.board = None
        synthetic = bool(self.synthetic.get())
        port = self.com_port.get()
        self.board_status.config(text="Connecting...")
        self.start_button.config(state="disabled")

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
        if self._closing:
            return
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
        self._update_preview()
        self.root.after(100, self._poll_queue)

    def _show_board(self) -> None:
        info = self.board.info
        names = channel_names()
        mapping = "   ".join(f"CH{index}={name}" for index, name in enumerate(names, start=1))
        rate = info["sampling_rate_hz"]
        rate_note = "" if rate == 250 or info["synthetic"] else " Expected 250 Hz."
        warnings = "\n".join(self.stream_warnings)
        ok, ready = self.board.ready_message()
        text = (
            f"{ready}\n"
            f"Sampling rate: {rate} Hz.{rate_note} EEG rows reported: {info['n_eeg_reported']}.\n"
            f"{mapping}"
        )
        summary, _bad = channel_status_text(list(info.get("channel_report") or []))
        if info.get("channel_report"):
            text += "\n" + summary
        if warnings:
            text += "\n" + warnings
        self.board_status.config(text=text)
        if not ok:
            self.board.stop_and_release()
            self.board = None

    def _start(self) -> None:
        if self.board is None or self.controller is not None:
            return
        try:
            config = build_session_config(
                participant_id=self._selected_participant(),
                session_type=self.session_type.get(),
                session_role=self.role.get(),
                trials_per_class_per_block=self.trials_per_class.get(),
                n_blocks=self.n_blocks.get(),
                timing=self._read_timing(),
                alpha_check=self.alpha.get(),
                reference_note=self.reference.get(),
                synthetic=self.board.synthetic,
                com_port=self.board.info.get("com_port", ""),
                cue_set=self._selected_cue_set().name,
            )
        except (ConfigError, ValueError) as exc:
            messagebox.showerror("Start", str(exc))
            return
        phases = build_phases(config)
        self.setup.pack_forget()
        self.run_frame.pack(fill="both", expand=True)
        self.root.attributes("-fullscreen", True)
        self.controller = ExperimentController(
            self.root, self.board, config, self, phases, self._on_finished
        )
        try:
            self.controller.start()
        except BoardError as exc:
            self.controller = None
            self._show_setup()
            messagebox.showerror("Start", str(exc))

    def _abort(self) -> None:
        if self.controller is None:
            return
        if not messagebox.askyesno("Abort", "Stop this recording and save what has been captured?"):
            return
        self.controller.abort()

    def _on_finished(self, status: str, data, events, phases) -> None:
        config = self.controller.config if self.controller else None
        self.controller = None
        folder = None
        error = ""
        try:
            has_samples = data is not None and getattr(data, "size", 0) > 0
            if config is not None and (has_samples or status == "complete"):
                folder = save_session(
                    _folder_for(config),
                    data,
                    config,
                    self.board.info if self.board else {},
                    events,
                    status,
                    self.stream_warnings,
                )
            elif status == "aborted":
                error = "Aborted before any samples arrived. Nothing was saved."
        except Exception as exc:
            error = f"The recording could not be saved. {exc}"
        finally:
            if self.board is not None:
                self.board.stop_and_release()
                self.board = None
        if self._closing:
            if self.board is not None:
                self.board.stop_and_release()
            self.root.destroy()
            return
        self._show_setup()
        self._refresh_participants()
        if error:
            messagebox.showerror("Recording", error)
        elif folder is not None:
            messagebox.showinfo("Recording", f"Saved {folder} ({status}).")

    def _show_setup(self) -> None:
        self.root.attributes("-fullscreen", False)
        self.run_frame.pack_forget()
        self.setup.pack(fill="both", expand=True)
        self.board_status.config(text="Not connected.")

    def _on_close(self) -> None:
        if self.controller is not None:
            if not messagebox.askyesno("Exit", "A recording is running. Stop and save it?"):
                return
            self._closing = True
            self.controller.abort()
            return
        self._closing = True
        if self.board is not None:
            self.board.stop_and_release()
        self.root.destroy()


def _folder_for(config):
    from scripts.acquisition.storage import session_directory

    return session_directory(config)


def main() -> None:
    App().run()
