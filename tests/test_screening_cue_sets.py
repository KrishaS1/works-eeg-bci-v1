"""WP3 screening cue sets: words change, markers and tones do not.

hand_arithmetic was chosen at Gate 2 and became its own trainable task in WP4
(tests/test_hand_arithmetic_task.py). The other two stay pilot only."""

from __future__ import annotations

import unittest
from pathlib import Path

from scripts.acquisition.experiment import build_phases
from scripts.common.config import ConfigError, build_session_config, cue_sets
from scripts.training.selection import SessionRecord, fit_reason

SCREENING = {
    "right_hand_feet_imagery": ("RIGHT HAND", "FEET"),
    "left_right_hand_imagery": ("RIGHT HAND", "LEFT HAND"),
}
# Every Day 1 set, for the words/markers/tones check.
ALL_DAY1 = {**SCREENING, "hand_arithmetic": ("RIGHT HAND", "SUBTRACT")}


def _config(cue_set: str, role: str = "pilot"):
    return build_session_config(
        participant_id="S01",
        session_type="debug",
        session_role=role,
        trials_per_class_per_block=10,
        n_blocks=2,
        master_seed=5,
        cue_set=cue_set,
    )


class ScreeningCueSetTests(unittest.TestCase):
    def test_sets_exist_as_imagined_pilot_only_imagery(self):
        sets = cue_sets()
        for name, words in SCREENING.items():
            cues = sets[name]
            self.assertEqual((cues.display["FISTS"], cues.display["FEET"]), words)
            self.assertFalse(cues.trainable)
            self.assertFalse(cues.executed_movement)
            self.assertEqual(cues.task, "imagery")

    def test_words_change_but_markers_and_tones_do_not(self):
        for name, (first, second) in ALL_DAY1.items():
            phases = build_phases(_config(name))
            cue_phases = [(i, p) for i, p in enumerate(phases) if p.kind == "cue"]
            self.assertEqual(len(cue_phases), 40)
            for index, phase in cue_phases:
                expected = (first, 1) if phase.condition == "FISTS" else (second, 2)
                self.assertEqual((phase.display, phase.marker), expected, name)
                self.assertEqual(phase.sound, "cue", name)
                self.assertEqual(phases[index + 1].kind, "rest")
                self.assertEqual(phases[index + 1].sound, "stop", name)

    def test_refused_as_train_or_heldout(self):
        for name in SCREENING:
            for role in ("train", "heldout_test"):
                with self.assertRaises(ConfigError, msg=f"{name} as {role}"):
                    _config(name, role=role)
            _config(name, role="pilot")

    def test_metadata_keeps_them_out_of_training(self):
        for name in SCREENING:
            meta = _config(name).cue_set.metadata()
            self.assertFalse(meta["trainable_task"])
            self.assertFalse(meta["executed_movement"])
            record = SessionRecord(
                Path("x"), {"session_role": "train", "purpose": "study", "status": "complete", **meta}
            )
            self.assertIn("not the training task", fit_reason(record))


if __name__ == "__main__":
    unittest.main()
