"""Protocol rules that do not need a headset."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.acquisition.experiment import ExperimentController, build_phases
from scripts.acquisition.storage import EEG_COLUMNS, build_eeg_table, match_markers
from scripts.common.config import (
    CONFIG_DIR,
    MONTAGE,
    ConfigError,
    Timing,
    build_session_config,
    channel_names,
    default_timing,
    cue_sets,
    load_cue_set,
    load_experiment,
    load_sounds,
    max_run_length,
    normalize_participant_id,
    save_ui_defaults,
    shuffle_block,
)
from scripts.common.participants import list_participant_ids, suggest_next_id
from scripts.training.selection import SessionRecord, fit_reason


class CueSetTests(unittest.TestCase):
    def _config(self, cue_set, role="pilot"):
        return build_session_config(
            participant_id="S01",
            session_type="debug",
            session_role=role,
            trials_per_class_per_block=10,
            n_blocks=1,
            master_seed=3,
            cue_set=cue_set,
        )

    def test_default_set_is_the_trainable_imagery_task(self):
        cues = load_cue_set()
        self.assertEqual(cues.name, "fists_feet_imagery")
        self.assertTrue(cues.trainable)
        self.assertFalse(cues.executed_movement)
        self.assertEqual(cues.display, {"FISTS": "FISTS", "FEET": "FEET"})

    def test_left_right_changes_words_not_markers(self):
        config = self._config("left_right_hand_movement")
        cues = [phase for phase in build_phases(config) if phase.kind == "cue"]
        for phase in cues:
            if phase.condition == "FISTS":
                self.assertEqual((phase.display, phase.marker), ("RIGHT HAND", 1))
            else:
                self.assertEqual((phase.display, phase.marker), ("LEFT HAND", 2))
        self.assertIn("RIGHT", next(p for p in cues if p.condition == "FISTS").instruction)
        meta = config.cue_set.metadata()
        self.assertEqual(meta["cue_labels"], {"FISTS": "RIGHT HAND", "FEET": "LEFT HAND"})
        self.assertTrue(meta["executed_movement"])
        self.assertFalse(meta["trainable_task"])

    def test_a_check_set_cannot_be_train_or_heldout(self):
        for role in ("train", "heldout_test"):
            with self.assertRaises(ConfigError):
                self._config("left_right_hand_movement", role=role)
        self._config("fists_feet_imagery", role="train")

    def test_unknown_set_is_refused(self):
        with self.assertRaises(ConfigError):
            self._config("no_such_set")

    def test_each_task_trains_only_on_its_own_sessions(self):
        base = {"session_role": "train", "purpose": "study", "status": "complete"}
        eyes = SessionRecord(Path("x"), {**base, "cue_set": "eyes_closed_open", "task": "eyes", "executed_movement": True})
        old = SessionRecord(Path("y"), dict(base))
        self.assertIn("eyes task, not imagery", fit_reason(eyes))
        self.assertNotIn("task", fit_reason(eyes, task="eyes"))
        self.assertIn("imagery task, not eyes", fit_reason(old, task="eyes"))
        self._config("eyes_closed_open", role="train")

    def test_training_skips_movement_and_check_sessions(self):
        base = {"session_role": "train", "purpose": "study", "status": "complete"}
        moved = SessionRecord(Path("x"), {**base, "executed_movement": True})
        check = SessionRecord(Path("y"), {**base, "cue_set": "other", "trainable_task": False})
        self.assertIn("executed movement", fit_reason(moved))
        self.assertIn("not the training task", fit_reason(check))


    def test_eyes_set_plays_tones_on_cue_and_at_the_end(self):
        config = self._config("eyes_closed_open")
        phases = build_phases(config)
        for index, phase in enumerate(phases):
            if phase.kind != "cue":
                continue
            rest = phases[index + 1]
            self.assertEqual(rest.kind, "rest")
            self.assertEqual(rest.sound, "open")
            if phase.condition == "FISTS":
                self.assertEqual((phase.display, phase.marker, phase.sound), ("EYES CLOSED", 1, "close"))
            else:
                self.assertEqual((phase.display, phase.marker, phase.sound), ("EYES OPEN", 2, "look"))
        self.assertTrue(config.cue_set.trainable)
        self.assertEqual(config.cue_set.metadata()["task"], "eyes")

    def test_other_sets_use_one_tone_for_both_classes(self):
        for name, cues in cue_sets().items():
            if name == "eyes_closed_open":
                continue
            self.assertEqual(cues.sound, {"FISTS": "cue", "FEET": "cue"}, name)
            self.assertEqual(cues.end_sound, {"FISTS": "stop", "FEET": "stop"}, name)

    def test_every_named_tone_exists(self):
        _enabled, tones = load_sounds()
        for cues in cue_sets().values():
            for name in [*cues.sound.values(), *cues.end_sound.values()]:
                if name is not None:
                    self.assertIn(name, tones)
        config = build_session_config(
            participant_id="S01",
            session_type="debug",
            session_role="pilot",
            trials_per_class_per_block=10,
            n_blocks=1,
            master_seed=3,
            alpha_check=True,
        )
        for phase in build_phases(config):
            if phase.sound is not None:
                self.assertIn(phase.sound, tones)

    def test_rendered_tones_have_the_configured_length(self):
        from scripts.acquisition.sound import GAP_S, RATE, TonePlayer, render

        samples = render([(1000, 120), (1000, 120)])
        self.assertEqual(samples.shape[0], 2 * int(RATE * 0.12) + int(GAP_S * RATE))
        self.assertLessEqual(float(abs(samples).max()), 0.3 + 1e-6)
        player = TonePlayer({"sounds": {"enabled": False, "tones": {"cue": [[1000, 120]]}}})
        self.assertEqual(player.backend, "off")
        self.assertIsNone(player.stream)

    def test_tone_starts_after_the_marker(self):
        log = []

        class Root:
            def after(self, _ms, _callback):
                pass

        class Board:
            def insert_marker(self, value):
                log.append(("marker", value))

        class View:
            def show_cue(self, display, _instruction, _progress):
                log.append(("draw", display))

        config = self._config("eyes_closed_open")
        phases = build_phases(config)
        controller = ExperimentController(Root(), Board(), config, View(), phases, None, play=lambda name: log.append(("sound", name)))
        controller.index = next(i for i, phase in enumerate(phases) if phase.condition == "FISTS" and phase.kind == "cue")
        controller._enter(controller.token)
        self.assertEqual(log, [("draw", "EYES CLOSED"), ("marker", 1), ("sound", "close")])


class TrialOrderTests(unittest.TestCase):
    def test_many_seeds_are_balanced_and_limited(self):
        for seed in range(50):
            rng = random.Random(seed)
            order = shuffle_block(10, rng, max_run=3)
            self.assertEqual(order.count("FISTS"), 10)
            self.assertEqual(order.count("FEET"), 10)
            self.assertLessEqual(max_run_length(order), 3)
            self.assertEqual(set(order), {"FISTS", "FEET"})

    def test_study_phases_have_40_of_each_cue(self):
        config = build_session_config(
            participant_id="S01",
            session_type="study",
            session_role="train",
            trials_per_class_per_block=10,
            n_blocks=4,
            master_seed=7,
        )
        phases = build_phases(config)
        cues = [phase for phase in phases if phase.kind == "cue"]
        self.assertEqual(len(cues), 80)
        self.assertEqual(sum(phase.display == "FISTS" for phase in cues), 40)
        self.assertEqual(sum(phase.marker == 1 for phase in cues), 40)
        self.assertEqual(sum(phase.marker == 2 for phase in cues), 40)
        self.assertEqual(sum(phase.marker == 10 for phase in phases), 1)
        self.assertEqual(sum(phase.marker == 20 for phase in phases), 1)
        for order in config.block_orders:
            self.assertLessEqual(max_run_length(order), 3)
        self.assertFalse(config.protocol_deviation)
        self.assertEqual(config.purpose, "study")

    def test_same_seed_repeats_the_order(self):
        kwargs = dict(
            participant_id="S01",
            session_type="debug",
            session_role="pilot",
            trials_per_class_per_block=10,
            n_blocks=1,
            master_seed=99,
        )
        first = build_session_config(**kwargs)
        second = build_session_config(**kwargs)
        self.assertEqual(first.block_orders, second.block_orders)

    def test_changed_timing_sets_protocol_deviation(self):
        defaults = default_timing()
        unchanged = build_session_config(
            participant_id="S02",
            session_type="study",
            session_role="train",
            trials_per_class_per_block=10,
            n_blocks=4,
            timing=defaults,
            master_seed=1,
        )
        changed = build_session_config(
            participant_id="S02",
            session_type="study",
            session_role="train",
            trials_per_class_per_block=10,
            n_blocks=4,
            timing=Timing(
                fixation_s=defaults.fixation_s + 1,
                imagery_s=defaults.imagery_s,
                rest_s=defaults.rest_s,
                baseline_pre_s=defaults.baseline_pre_s,
                baseline_post_s=defaults.baseline_post_s,
            ),
            master_seed=1,
        )
        self.assertFalse(unchanged.protocol_deviation)
        self.assertTrue(changed.protocol_deviation)
        self.assertEqual(changed.purpose, "custom")

    def test_debug_is_never_a_headline_purpose(self):
        config = build_session_config(
            participant_id="S01",
            session_type="debug",
            session_role="train",
            trials_per_class_per_block=10,
            n_blocks=1,
            master_seed=3,
        )
        self.assertEqual(config.purpose, "debug")

    def test_rejects_zero_and_bad_ids(self):
        with self.assertRaises(Exception):
            build_session_config(
                participant_id="S01",
                session_type="custom",
                session_role="pilot",
                trials_per_class_per_block=0,
                n_blocks=1,
                master_seed=1,
            )
        with self.assertRaises(Exception):
            normalize_participant_id("S01/../S02")
        with self.assertRaises(Exception):
            normalize_participant_id("not-an-id")
        self.assertEqual(normalize_participant_id("s03"), "S03")


class MappingTests(unittest.TestCase):
    def test_csv_columns_follow_the_yaml_montage(self):
        self.assertEqual(tuple(channel_names()), MONTAGE)
        data = np.zeros((24, 4), dtype=float)
        for row in range(24):
            data[row, :] = (row + 1) * 100 + np.arange(4)
        table = build_eeg_table(data, [1, 2, 3, 4, 5, 6, 7, 8], list(MONTAGE), 22, 23)
        self.assertEqual(EEG_COLUMNS, ["sample_index", "timestamp", *MONTAGE, "marker"])
        self.assertEqual(table[2][0], 2)
        self.assertEqual(table[2][1], data[22, 2])
        for column, row in enumerate(range(1, 9), start=2):
            self.assertEqual(table[2][column], data[row, 2])
        self.assertEqual(table[2][-1], data[23, 2])

    def test_markers_match_in_order(self):
        stream = np.zeros(20)
        stream[2] = 10
        stream[5] = 1
        stream[6] = 1
        stream[9] = 2
        stream[14] = 20
        hits = match_markers(stream, [10, 1, 2, 20])
        self.assertEqual(hits, [2, 5, 9, 14])

    def test_acquisition_package_does_not_filter(self):
        root = Path(__file__).resolve().parents[1] / "scripts" / "acquisition"
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        for banned in ("perform_bandpass", "perform_lowpass", "perform_highpass", "perform_rolling_filter"):
            self.assertNotIn(banned, text)


class ParticipantTests(unittest.TestCase):
    def test_ids_come_from_folders_and_stay_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "S01").mkdir()
            (root / "S02").mkdir()
            (root / "notes").mkdir()
            self.assertEqual(list_participant_ids(root), ["S01", "S02"])
            self.assertEqual(suggest_next_id(["S01", "S02"]), "S03")


class DefaultsFileTests(unittest.TestCase):
    def test_save_as_default_does_not_change_presets(self):
        path = CONFIG_DIR / "experiment.yaml"
        original = path.read_text(encoding="utf-8")
        before = load_experiment()["presets"]
        try:
            save_ui_defaults("custom", 2, 8)
            after = load_experiment()
            self.assertEqual(after["presets"], before)
            self.assertEqual(after["ui_defaults"]["session_type"], "custom")
            self.assertEqual(after["ui_defaults"]["n_blocks"], 2)
            self.assertEqual(after["presets"]["study"]["n_blocks"], 4)
        finally:
            path.write_text(original, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
