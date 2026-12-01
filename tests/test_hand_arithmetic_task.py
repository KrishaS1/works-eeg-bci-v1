"""WP4: hand_arithmetic (RIGHT HAND / SUBTRACT) is its own task with its own lock.

The fists/feet lock and ledger stay untouched, a session of one task never fits
another, and the demo never falls through to another task's lock.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

from scripts.common.config import (
    REALIGN_TASKS,
    TASKS,
    ConfigError,
    build_session_config,
    cue_sets,
    session_task,
    task_cue_labels,
)
from scripts.demo.assistive_ui import TASK_TEXT, feedback_text, load_locked_decoder
from scripts.demo.decisions import DecisionError
from scripts.demo.realign import write_realignment
from scripts.evaluation.evaluate_model import days_filename, results_filename
from scripts.preprocessing.epoch_trials import control_length, primary_length
from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix
from scripts.training.models import PIPELINE_NAMES, align_train_days, fit_models
from scripts.training.selection import SessionRecord, fit_reason, heldout_reason
from scripts.training.train_subject_specific import TrainingError, lock_directory, train_participant
from tests.test_openbci_pipeline import _write_session

TASK = "hand_arithmetic"


def _config(role: str):
    return build_session_config(
        participant_id="S01",
        session_type="study",
        session_role=role,
        trials_per_class_per_block=10,
        n_blocks=4,
        master_seed=7,
        cue_set=TASK,
    )


def _epochs(n_per_class=20, seed=0, gain=1.0):
    """Separable synthetic epochs: code 0 has extra power on C3, code 1 on Pz."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_class
    X = rng.normal(0, 5e-6, (n, 8, primary_length()))
    y = np.array([0, 1] * n_per_class)
    X[y == 0, 0] *= 3.0
    X[y == 1, 4] *= 3.0
    return X * gain, y


class HandArithmeticTaskTests(unittest.TestCase):
    def test_cue_set_is_its_own_trainable_task(self):
        self.assertIn(TASK, TASKS)
        self.assertIn(TASK, REALIGN_TASKS)
        cues = cue_sets()[TASK]
        self.assertEqual(cues.task, TASK)
        self.assertTrue(cues.trainable)
        self.assertFalse(cues.executed_movement)
        self.assertEqual(task_cue_labels(TASK), {"FISTS": "RIGHT HAND", "FEET": "SUBTRACT"})
        # The fists/feet imagery task keeps its own words.
        self.assertEqual(task_cue_labels("imagery"), {"FISTS": "FISTS", "FEET": "FEET"})
        for role in ("train", "heldout_test"):
            meta = _config(role).cue_set.metadata()
            self.assertEqual(meta["task"], TASK)
            self.assertTrue(meta["trainable_task"])
        # The other two screening sets are still refused as train.
        for name in ("right_hand_feet_imagery", "left_right_hand_imagery"):
            with self.assertRaises(ConfigError):
                build_session_config(
                    participant_id="S01", session_type="study", session_role="train",
                    trials_per_class_per_block=10, n_blocks=4, cue_set=name,
                )

    def test_sessions_fit_only_their_own_task(self):
        base = {"session_role": "train", "purpose": "study", "status": "complete"}
        meta = _config("train").cue_set.metadata()
        arithmetic = SessionRecord(Path("a"), {**base, **meta})
        fists_feet = SessionRecord(Path("b"), {**base, "cue_set": "fists_feet_imagery", "task": "imagery"})
        legacy = SessionRecord(Path("c"), dict(base))
        # The Day 1 screening session was saved as an imagery pilot that cannot train.
        screening = SessionRecord(
            Path("d"), {**base, "cue_set": TASK, "task": "imagery", "trainable_task": False}
        )
        moved = SessionRecord(Path("e"), {**base, **meta, "executed_movement": True})
        self.assertEqual(session_task(arithmetic.meta), TASK)
        self.assertIn(f"imagery task, not {TASK}", fit_reason(fists_feet, task=TASK))
        self.assertIn(f"imagery task, not {TASK}", fit_reason(legacy, task=TASK))
        self.assertIn(f"{TASK} task, not imagery", fit_reason(arithmetic))
        self.assertIn(f"{TASK} task, not eyes", fit_reason(arithmetic, task="eyes"))
        self.assertIn(f"imagery task, not {TASK}", fit_reason(screening, task=TASK))
        self.assertIn("not the training task", fit_reason(screening))
        self.assertIn("executed movement", fit_reason(moved, task=TASK))
        heldout = SessionRecord(Path("f"), {**arithmetic.meta, "session_role": "heldout_test"})
        self.assertIn("only role=heldout_test", heldout_reason(arithmetic, task=TASK))
        self.assertIn("a block does not have", heldout_reason(heldout, task=TASK))

    def test_lock_and_result_files_are_separate(self):
        root = Path("models")
        self.assertEqual(lock_directory("S01", TASK, root), root / "S01" / TASK)
        self.assertEqual(lock_directory("S01", "imagery", root), root / "S01")
        self.assertEqual(results_filename(TASK), f"{TASK}_official_pair.json")
        self.assertEqual(days_filename(TASK), f"{TASK}_heldout_days.json")
        self.assertEqual(results_filename(), "official_pair.json")
        self.assertEqual(days_filename(), "heldout_days.json")

    def test_epoch_lengths_are_unchanged(self):
        self.assertEqual(primary_length(), 577)
        self.assertEqual(control_length(), 449)

    def test_each_train_day_is_aligned_on_its_own_reference(self):
        X1, _ = _epochs(seed=1)
        X2, _ = _epochs(seed=2, gain=4.0)
        X = np.concatenate([X1, X2])
        groups = np.array([0] * len(X1) + [1] * len(X2))
        aligned, matrix = align_train_days(X, groups)
        np.testing.assert_allclose(aligned[: len(X1)], apply_alignment(X1, reference_matrix(X1)))
        np.testing.assert_allclose(aligned[len(X1):], apply_alignment(X2, reference_matrix(X2)))
        # The saved fallback is the latest train day.
        np.testing.assert_allclose(matrix, reference_matrix(X2))
        # One session, no groups: unchanged from before WP4.
        single, single_matrix = align_train_days(X1)
        np.testing.assert_allclose(single_matrix, reference_matrix(X1))
        np.testing.assert_allclose(single, apply_alignment(X1, reference_matrix(X1)))

    def test_trainer_writes_the_c1_lock_in_its_own_folder(self):
        X1, y1 = _epochs(seed=1)
        X2, y2 = _epochs(seed=2, gain=4.0)
        by_session = {"2026-11-15_09-00-00": (X1, y1), "2026-11-16_09-00-00": (X2, y2)}

        def fake_epochs(path, processed_root=None):
            X, y = by_session[Path(path).name]
            return {"X_primary": X, "y": y, "n_cues": len(y)}

        meta = _config("train").cue_set.metadata()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sessions = root / "sessions"
            models = root / "models"
            for name in by_session:
                _write_session(sessions, "S01", name, date=name[:10] + "T09:00:00", **meta)
            # A fists/feet train session exists too and must not be read.
            _write_session(sessions, "S01", "2026-11-07_09-50-41", date="2026-11-07T09:50:41")
            imagery_lock = models / "S01" / "lock.json"
            imagery_lock.parent.mkdir(parents=True)
            imagery_lock.write_text('{"participant_id": "S01", "task": "imagery"}', encoding="utf-8")
            before = imagery_lock.read_bytes()
            with patch("scripts.training.train_subject_specific.annotate_and_epoch", side_effect=fake_epochs):
                single = train_participant("S01", sessions_root=sessions, models_root=models, task=TASK)
                self.assertEqual(single["train_sessions"], ["2026-11-15_09-00-00"])
                self.assertEqual(single["alignment"], "euclidean")
                both = train_participant(
                    "S01", sessions_root=sessions, models_root=models, task=TASK,
                    use_all=True, replace_lock=True,
                )
            self.assertEqual(imagery_lock.read_bytes(), before)
            folder = models / "S01" / TASK
            lock = json.loads((folder / "lock.json").read_text(encoding="utf-8"))
            self.assertEqual(lock, both)
            self.assertEqual(lock["task"], TASK)
            self.assertEqual(lock["locked_model"], "tangent_svm")
            self.assertEqual(lock["pipeline_name"], PIPELINE_NAMES[TASK])
            self.assertTrue(lock["realign_per_session"])
            self.assertEqual(lock["alignment"], "euclidean_per_train_day")
            self.assertEqual(lock["train_sessions"], list(by_session))
            self.assertEqual(lock["fallback_alignment_session"], "2026-11-16_09-00-00")
            self.assertEqual(lock["cue_labels"], {"FISTS": "RIGHT HAND", "FEET": "SUBTRACT"})
            decoder = joblib.load(folder / "tangent_svm.joblib")
            np.testing.assert_allclose(decoder.alignment, reference_matrix(X2))

    def test_imagery_multi_day_fit_is_still_one_pooled_reference(self):
        X, y = _epochs()
        fitted = fit_models(X, y, "S01", 3)
        self.assertEqual(fitted["alignment"], "euclidean")
        self.assertEqual(fitted["pipeline_name"], "writeup_v1_tuned_tangent_svm")
        self.assertEqual(fitted["winner"], "tangent_svm")

    def test_demo_never_falls_through_to_another_tasks_lock(self):
        X, y = _epochs()
        fitted = fit_models(X, y, "S01", 3, groups=None, pipeline_name=PIPELINE_NAMES[TASK])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            person = root / "S01"
            (person / "eyes").mkdir(parents=True)
            for folder, task in ((person, "imagery"), (person / "eyes", "eyes")):
                joblib.dump(fitted["decoders"]["tangent_svm"], folder / "tangent_svm.joblib")
                lock = {"participant_id": "S01", "task": task, "locked_model": "tangent_svm", "threshold": 0.8}
                (folder / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
            with self.assertRaises(DecisionError):
                load_locked_decoder("S01", root, task=TASK)
            folder = person / TASK
            folder.mkdir()
            joblib.dump(fitted["decoders"]["tangent_svm"], folder / "tangent_svm.joblib")
            lock = {"participant_id": "S01", "task": "imagery", "locked_model": "tangent_svm", "threshold": 0.8}
            (folder / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
            with self.assertRaises(DecisionError):
                load_locked_decoder("S01", root, task=TASK)
            lock["task"] = TASK
            lock["realign_per_session"] = True
            (folder / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
            _decoder, payload = load_locked_decoder("S01", root, task=TASK)
            self.assertEqual(payload["task"], TASK)
            self.assertIn("training day", payload["alignment_in_use"])

    def test_realign_refuses_a_session_of_another_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = _write_session(root / "sessions", "S01", "2026-11-15_09-00-00", task="imagery")
            with self.assertRaises(TrainingError):
                write_realignment("S01", TASK, session, models_root=root / "models")

    def test_demo_words_come_from_the_cue_set(self):
        text = TASK_TEXT[TASK]
        self.assertEqual(text["names"], task_cue_labels(TASK))
        self.assertFalse(text.get("scan", False))
        self.assertEqual((text["start_tone"], text["end_tone"]), ("cue", "stop"))
        result = {"action": "select", "item": "WATER", "read_as": "FISTS", "spoken": "",
                  "probabilities": {"FISTS": 0.9, "FEET": 0.1}}
        self.assertIn("Read as RIGHT HAND. Selected WATER.", feedback_text(result, TASK)[0])
        moved = {**result, "action": "next", "read_as": "FEET"}
        self.assertIn("Read as SUBTRACT.", feedback_text(moved, TASK)[0])


if __name__ == "__main__":
    unittest.main()
