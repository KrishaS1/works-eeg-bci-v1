"""Short synthetic-board run. Confirms cue markers land in the saved file."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.acquisition.board_session import BoardSession
from scripts.acquisition.experiment import ExperimentController, build_phases
from scripts.acquisition.storage import save_session
from scripts.acquisition.verify_recording import nonzero_markers
from scripts.common.config import Timing, build_session_config


class _View:
    def __init__(self, root):
        self.root = root

    def show_cue(self, display, instruction, progress):
        self.root.update_idletasks()

    def wait_for_space(self, callback):
        self.root.after(1, callback)


class SyntheticMarkerTests(unittest.TestCase):
    def test_markers_match_the_short_protocol(self):
        import tkinter as tk

        config = build_session_config(
            participant_id="S01",
            session_type="custom",
            session_role="pilot",
            trials_per_class_per_block=2,
            n_blocks=1,
            timing=Timing(fixation_s=0.2, imagery_s=0.25, rest_s=0.2, baseline_pre_s=0.45, baseline_post_s=0.45),
            alpha_check=False,
            synthetic=True,
            master_seed=11,
        )
        phases = build_phases(config)
        expected = [phase.marker for phase in phases if phase.marker is not None]
        board = BoardSession(synthetic=True)
        board.connect()
        root = tk.Tk()
        root.withdraw()
        saved = {}

        def on_finished(status, data, events, _phases):
            self.assertEqual(status, "complete")
            with tempfile.TemporaryDirectory() as tmp:
                folder = save_session(Path(tmp) / "run", data, config, board.info, events, status)
                hits = nonzero_markers(folder)
                saved["rounded"] = [int(round(value)) for _index, value in hits]
                from brainflow.data_filter import DataFilter

                restored = DataFilter.read_file(str(folder / "raw_brainflow.csv"))
                original = np.ascontiguousarray(data, dtype=np.float64)
                saved["shape"] = (restored.shape, original.shape)
                saved["max_abs"] = float(np.max(np.abs(restored - original))) if restored.shape == original.shape else None
            root.quit()

        import scripts.common.participants as participants

        original = participants.PARTICIPANTS_PATH
        participants.PARTICIPANTS_PATH = Path(tempfile.gettempdir()) / "openbci-test-participants.json"
        controller = ExperimentController(root, board, config, _View(root), phases, on_finished, play=lambda _name: None)
        try:
            controller.start()
            root.mainloop()
        finally:
            participants.PARTICIPANTS_PATH = original
            board.stop_and_release()
            root.destroy()
        self.assertEqual(saved["rounded"], expected)
        self.assertEqual(saved["shape"][0], saved["shape"][1])
        # BrainFlow's text file rounds slightly. It does not filter.
        self.assertLess(saved["max_abs"], 1e-4)


if __name__ == "__main__":
    unittest.main()
