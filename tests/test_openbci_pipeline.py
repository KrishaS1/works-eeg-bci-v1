"""Scientific checks for epoching, the lock, and the demo menu."""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.acquisition.experiment import ExperimentController
from scripts.acquisition.storage import _stamp_events
from scripts.acquisition.ui import preview_state
from scripts.common.config import MONTAGE, ConfigError, Timing, build_session_config, load_demo
from scripts.acquisition.board_session import (
    BoardSession,
    assess_channel,
    channel_warning,
    format_channel_summary,
)
from scripts.demo.assistive_ui import (
    EPOCH_TAIL_S,
    FILTER_PAD_S,
    feedback_text,
    load_locked_decoder,
    official_score_text,
    score_window,
)
from scripts.demo.decisions import DecisionError, MenuSession
from scripts.evaluation.calibration_curve import score_curve
from scripts.evaluation.evaluate_model import evaluate_participant, fit_ea_scores
from scripts.evaluation.foundation.adapter import FoundationError, adapter_status, assert_compatible
from scripts.preprocessing.epoch_trials import (
    analysis_copy,
    annotate_and_epoch,
    control_length,
    epochs_at_cue,
    map_index,
    movement_against_baseline,
    primary_length,
)
from scripts.preprocessing.euclidean_alignment import control_window, euclidean_align
from scripts.training.models import choose_threshold, choose_winner, first_n_per_class, fit_models
from scripts.training.selection import (
    demo_refit_sessions,
    headline_sessions,
    load_records,
    official_pair,
)
from scripts.training.train_subject_specific import TrainingError, publish_heldout_result, train_participant


def _write_session(root: Path, participant: str, folder: str, **overrides) -> Path:
    path = root / participant / folder
    path.mkdir(parents=True)
    per_class = int(overrides.get("trials_per_class_per_block", 10))
    n_blocks = int(overrides.get("n_blocks", 4))
    meta = {
        "participant_id": participant,
        "date": "2026-10-01T09:00:00",
        "status": "complete",
        "synthetic": False,
        "session_role": "train",
        "session_type": "study",
        "purpose": "study",
        "protocol_deviation": False,
        "marker_mismatch": False,
        "trials_per_class_per_block": per_class,
        "n_blocks": n_blocks,
        "timing": {
            "fixation_s": 2.0,
            "imagery_s": 4.0,
            "rest_s": 2.0,
            "baseline_pre_s": 30.0,
            "baseline_post_s": 15.0,
        },
        "channel_map": {f"CH{index}": name for index, name in enumerate(MONTAGE, start=1)},
        "sampling_rate_hz": 250,
    }
    meta.update(overrides)
    (path / "session_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with (path / "events.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "block_index",
            "trial_in_block",
            "trial_in_session",
            "condition",
            "marker_value",
            "cue_timestamp",
            "trial_order",
            "movement_flag",
            "extreme_amplitude_flag",
            "artifact_flag",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        trial = 0
        for block in range(1, int(meta["n_blocks"]) + 1):
            sequence = ["FISTS"] * int(meta["trials_per_class_per_block"]) + ["FEET"] * int(meta["trials_per_class_per_block"])
            for index, condition in enumerate(sequence, start=1):
                trial += 1
                writer.writerow(
                    {
                        "block_index": block,
                        "trial_in_block": index,
                        "trial_in_session": trial,
                        "condition": condition,
                        "marker_value": 1 if condition == "FISTS" else 2,
                        "cue_timestamp": trial,
                        "trial_order": index,
                        "movement_flag": False,
                        "extreme_amplitude_flag": False,
                        "artifact_flag": False,
                    }
                )
    return path


class ScientificGuardTests(unittest.TestCase):
    def test_cue_and_marker_share_one_callback(self):
        source = inspect.getsource(ExperimentController._enter)
        self.assertLess(source.index("show_cue"), source.index("insert_marker"))
        self.assertLess(source.index("insert_marker"), source.index("root.after"))
        self.assertEqual(source.count("insert_marker"), 1)

    def test_saved_columns_and_filters_stay_out_of_the_raw_path(self):
        root = Path(__file__).resolve().parents[1]
        epoch_source = (root / "scripts" / "preprocessing" / "epoch_trials.py").read_text(encoding="utf-8")
        acquisition = "".join(path.read_text(encoding="utf-8") for path in (root / "scripts" / "acquisition").glob("*.py"))
        self.assertNotIn("write_file", epoch_source)
        self.assertNotIn("write_eeg_csv", epoch_source)
        self.assertNotIn("get_eeg_names", acquisition)
        self.assertNotIn("perform_bandpass", acquisition)
        self.assertNotIn("time.sleep", (root / "scripts" / "acquisition" / "ui.py").read_text(encoding="utf-8"))
        self.assertNotIn("time.sleep", (root / "scripts" / "demo" / "assistive_ui.py").read_text(encoding="utf-8"))
        self.assertNotIn("EuclideanAlignment", (root / "scripts" / "training" / "models.py").read_text(encoding="utf-8"))

    def test_a_timing_warning_does_not_block_start(self):
        lines, allowed = preview_state([], timing_differs=True)
        self.assertTrue(allowed)
        self.assertIn("protocol_deviation", lines[0])
        _lines, blocked = preview_state(["Choose a session role."], timing_differs=False)
        self.assertFalse(blocked)

    def test_missing_end_marker_does_not_discard_class_cues(self):
        events = [
            {"condition": "FISTS", "marker_value": 1, "cue_timestamp": "", "block_index": 1},
            {"condition": "FEET", "marker_value": 2, "cue_timestamp": "", "block_index": 1},
            {"condition": "experiment_end", "marker_value": 20, "cue_timestamp": "", "block_index": ""},
        ]
        data = np.zeros((2, 4))
        data[0] = [10, 11, 12, 13]
        data[1] = [1, 0, 2, 0]
        _events, report = _stamp_events(events, data, 0, 1)
        self.assertFalse(report["marker_mismatch"])
        self.assertIn("end marker", report["marker_mismatch_detail"])

    def test_extra_class_marker_sets_mismatch(self):
        events = [
            {"condition": "FISTS", "marker_value": 1, "cue_timestamp": "", "block_index": 1},
            {"condition": "FEET", "marker_value": 2, "cue_timestamp": "", "block_index": 1},
        ]
        data = np.zeros((2, 5))
        data[0] = np.arange(5)
        data[1] = [1, 1, 2, 0, 0]
        _events, report = _stamp_events(events, data, 0, 1)
        self.assertTrue(report["marker_mismatch"])


class EpochTests(unittest.TestCase):
    def test_shared_window_length_is_stable(self):
        rng = np.random.default_rng(0)
        uv = rng.normal(scale=10.0, size=(8, 2500))
        analysis = analysis_copy(uv, 250.0)
        primary, control = epochs_at_cue(analysis, map_index(1000, 2500, analysis.shape[1]))
        self.assertEqual(primary.shape, (8, primary_length()))
        self.assertEqual(primary.shape[1], 577)
        self.assertEqual(control.shape[1], 449)
        self.assertLess(float(np.max(np.abs(primary))), 1.0)

    def test_epoch_matches_notebook_11_mne_window(self):
        import mne

        sfreq = 250.0
        n_samples = 3000
        rng = np.random.default_rng(0)
        uv = rng.normal(scale=20.0, size=(8, n_samples))
        analysis = analysis_copy(uv, sfreq)
        info = mne.create_info(list(MONTAGE), sfreq, ch_types="eeg")
        raw = mne.io.RawArray(uv / 1e6, info, verbose=False)
        raw.resample(128.0, verbose=False)
        raw.filter(7.0, 30.0, fir_design="firwin", verbose=False)
        np.testing.assert_array_equal(analysis, raw.get_data())
        cue_out = map_index(1200, n_samples, analysis.shape[1])
        events = np.array([[cue_out, 0, 1]])
        epochs = mne.Epochs(
            raw,
            events,
            event_id={"T1": 1},
            tmin=-0.5,
            tmax=4.0,
            baseline=(-0.5, 0),
            preload=True,
            verbose=False,
        )
        primary, control = epochs_at_cue(analysis, cue_out)
        np.testing.assert_array_equal(primary, epochs.get_data()[0])
        self.assertEqual(len(epochs.times), 577)
        self.assertEqual(float(epochs.times[0]), -0.5)
        self.assertEqual(float(epochs.times[-1]), 4.0)
        self.assertEqual(control.shape[1], 449)
        self.assertTrue(np.array_equal(control, primary[:, 128:]))

    def test_artifact_flags_do_not_drop_trials_or_change_raw(self):
        import scripts.common.participants as participants
        from scripts.acquisition.storage import save_session

        config = build_session_config(
            participant_id="S01",
            session_type="custom",
            session_role="pilot",
            trials_per_class_per_block=1,
            n_blocks=1,
            timing=Timing(fixation_s=2, imagery_s=4, rest_s=2, baseline_pre_s=1, baseline_post_s=1),
            master_seed=3,
        )
        n_samples = 3500
        data = np.zeros((24, n_samples), dtype=np.float64)
        data[22] = 1000.0 + np.arange(n_samples) / 250.0
        rng = np.random.default_rng(4)
        data[1:9] = rng.normal(scale=2.0, size=(8, n_samples))
        data[9:12] = rng.normal(scale=0.01, size=(3, n_samples))
        data[23, 20] = 10
        data[23, 400] = 1
        data[23, 1800] = 2
        data[23, 3400] = 20
        feet = 1800
        times = np.arange(1000) / 250.0
        data[1, feet : feet + 1000] += 800.0 * np.sin(2 * np.pi * 15 * times)
        data[9, feet : feet + 1000] += 8.0 * np.sin(2 * np.pi * 2 * times)
        events = [
            {
                "block_index": "",
                "trial_in_block": "",
                "trial_in_session": "",
                "condition": "baseline_start",
                "marker_value": 10,
                "cue_timestamp": "",
                "trial_order": "",
                "movement_flag": False,
                "extreme_amplitude_flag": False,
                "artifact_flag": False,
            }
        ]
        for trial, condition in enumerate(("FISTS", "FEET"), start=1):
            events.append(
                {
                    "block_index": 1,
                    "trial_in_block": trial,
                    "trial_in_session": trial,
                    "condition": condition,
                    "marker_value": 1 if condition == "FISTS" else 2,
                    "cue_timestamp": "",
                    "trial_order": trial,
                    "movement_flag": False,
                    "extreme_amplitude_flag": False,
                    "artifact_flag": False,
                }
            )
        events.append(
            {
                "block_index": "",
                "trial_in_block": "",
                "trial_in_session": "",
                "condition": "experiment_end",
                "marker_value": 20,
                "cue_timestamp": "",
                "trial_order": "",
                "movement_flag": False,
                "extreme_amplitude_flag": False,
                "artifact_flag": False,
            }
        )
        board_info = {
            "eeg_rows_used": [1, 2, 3, 4, 5, 6, 7, 8],
            "eeg_rows_reported": [1, 2, 3, 4, 5, 6, 7, 8],
            "timestamp_row": 22,
            "marker_row": 23,
            "accel_rows": [9, 10, 11],
            "sampling_rate_hz": 250,
            "num_rows": 24,
            "board_id": 0,
            "board_name": "CYTON",
            "com_port": "COM3",
        }
        original_people = participants.PARTICIPANTS_PATH
        with tempfile.TemporaryDirectory() as tmp:
            participants.PARTICIPANTS_PATH = Path(tmp) / "participants.json"
            try:
                folder = save_session(Path(tmp) / "S01" / "run", data, config, board_info, events, "complete")
                with (folder / "events.csv").open(encoding="utf-8") as handle:
                    before_rows = list(csv.DictReader(handle))
                self.assertTrue(all(row["artifact_flag"] == "False" for row in before_rows))
                raw_hash = hashlib.sha256((folder / "raw_brainflow.csv").read_bytes()).hexdigest()
                eeg_hash = hashlib.sha256((folder / "eeg_samples.csv").read_bytes()).hexdigest()
                epochs = annotate_and_epoch(folder, processed_root=Path(tmp) / "processed")
                with (folder / "events.csv").open(encoding="utf-8") as handle:
                    after_rows = list(csv.DictReader(handle))
                self.assertEqual(len(after_rows), len(before_rows))
                self.assertEqual(epochs["n_cues"], 2)
                self.assertEqual(len(epochs["y"]), 2)
                by_condition = {row["condition"]: row for row in after_rows if row["condition"] in {"FISTS", "FEET"}}
                self.assertEqual(by_condition["FISTS"]["extreme_amplitude_flag"], "False")
                self.assertEqual(by_condition["FEET"]["extreme_amplitude_flag"], "True")
                self.assertEqual(by_condition["FEET"]["movement_flag"], "True")
                self.assertEqual(by_condition["FISTS"]["movement_flag"], "False")
                self.assertEqual(by_condition["FEET"]["artifact_flag"], "True")
                self.assertEqual(hashlib.sha256((folder / "raw_brainflow.csv").read_bytes()).hexdigest(), raw_hash)
                self.assertEqual(hashlib.sha256((folder / "eeg_samples.csv").read_bytes()).hexdigest(), eeg_hash)
            finally:
                participants.PARTICIPANTS_PATH = original_people
        shaking = np.zeros((3, 50))
        shaking[0] = np.linspace(-5, 5, 50)
        self.assertTrue(movement_against_baseline(np.zeros((3, 50)), shaking))
        self.assertFalse(movement_against_baseline(np.ones((3, 50)), np.ones((3, 50))))

    def test_head_motion_is_not_called_a_limb_movement(self):
        quiet = np.zeros((3, 40))
        self.assertFalse(movement_against_baseline(quiet, quiet + 0.0001))


class LockTests(unittest.TestCase):
    def test_tie_locks_csp_and_session_two_does_not_rename_it(self):
        self.assertEqual(choose_winner({"csp_lda": 0.70, "tangent_svm": 0.70, "mdm": 0.99}, set()), "csp_lda")
        self.assertEqual(choose_winner({"csp_lda": 0.62, "tangent_svm": 0.80, "mdm": 0.99}, set()), "tangent_svm")
        self.assertEqual(
            choose_winner({"csp_lda": None, "tangent_svm": None, "mdm": 0.55}, {"csp_lda", "tangent_svm"}),
            "mdm",
        )
        self.assertNotIn("heldout", inspect.signature(fit_models).parameters)
        curve = [
            {"threshold": 0.5, "coverage": 1.0, "n_accepted": 20, "balanced_accuracy": 0.6},
            {"threshold": 0.8, "coverage": 0.5, "n_accepted": 10, "balanced_accuracy": 0.9},
            {"threshold": 0.95, "coverage": 0.1, "n_accepted": 2, "balanced_accuracy": 1.0},
        ]
        self.assertEqual(choose_threshold(curve)["threshold"], 0.8)
        self.assertEqual(choose_threshold(curve)["threshold_source"], "train_oof_coverage")
        thin = [{"threshold": 0.5, "coverage": 1.0, "n_accepted": 4, "balanced_accuracy": 1.0}]
        self.assertEqual(choose_threshold(thin)["threshold_source"], "default_aggressive")
        y = np.array([0, 0, 1, 1, 0, 1])
        self.assertEqual(first_n_per_class(y, 1).tolist(), [0, 2])
        self.assertIsNone(first_n_per_class(y, 4))

        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.json"
            lock.write_text(
                json.dumps({"participant_id": "S01", "locked_model": "tangent_svm"}),
                encoding="utf-8",
            )
            original = lock.read_bytes()
            result = publish_heldout_result(
                lock,
                Path(tmp) / "official_pair.json",
                {"models": {"csp_lda": {"primary": 0.99}, "tangent_svm": {"primary": 0.51}}},
            )
            self.assertEqual(lock.read_bytes(), original)
            self.assertEqual(result["locked_model"], "tangent_svm")

    def test_pipelines_fit_a_separable_set(self):
        rng = np.random.default_rng(1)
        x_data = rng.normal(scale=0.2, size=(20, 8, 48))
        y = np.array([0] * 10 + [1] * 10)
        wave = np.sin(np.linspace(0, 12, 48))
        x_data[:10, 0, :] += wave
        x_data[10:, 2, :] += wave
        fitted = fit_models(x_data, y, "S01", seed=1, max_splits=2)
        self.assertIn(fitted["winner"], {"csp_lda", "tangent_svm"})
        self.assertIn("csp_lda", fitted["decoders"])
        label, confidence, probabilities = fitted["decoders"][fitted["winner"]].predict(x_data[0])
        self.assertIn(label, {"FISTS", "FEET"})
        self.assertGreater(confidence, 0.5)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=5)

    def test_heldout_and_other_people_are_invisible_to_the_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_session(root, "S01", "2026-10-01_09-00-00", date="2026-10-01T09:00:00")
            _write_session(
                root,
                "S01",
                "2026-10-01_15-00-00",
                date="2026-10-01T15:00:00",
                session_role="heldout_test",
            )
            _write_session(
                root,
                "S01",
                "2026-10-03_09-00-00",
                date="2026-10-03T09:00:00",
                session_role="heldout_test",
                n_blocks=6,
                session_type="extended",
            )
            _write_session(root, "S01", "2026-10-08_09-00-00", date="2026-10-08T09:00:00")
            _write_session(root, "S02", "2026-10-02_09-00-00", date="2026-10-02T09:00:00")
            records = load_records("S01", root)
            self.assertTrue(all(record.path.parent.name == "S01" for record in records))
            pair = official_pair(records)
            self.assertEqual(pair["train"].path.name, "2026-10-01_09-00-00")
            self.assertEqual(pair["heldout"].path.name, "2026-10-03_09-00-00")
            self.assertEqual(pair["same_day_holdout"].path.name, "2026-10-01_15-00-00")
            self.assertFalse(pair["protocols_matched"])
            self.assertTrue(pair["warnings"])
            self.assertEqual(
                [record.path.name for record in headline_sessions(records, use_all=False)],
                ["2026-10-01_09-00-00"],
            )
            self.assertEqual(
                [record.path.name for record in headline_sessions(records, use_all=True)],
                ["2026-10-01_09-00-00"],
            )
            self.assertEqual(
                [record.path.name for record in demo_refit_sessions(records, "2026-10-08")],
                ["2026-10-01_09-00-00", "2026-10-08_09-00-00"],
            )
            with self.assertRaises(TrainingError):
                train_participant("S01", sessions_root=root / "missing-child", models_root=root / "models")
            heldout_only = root / "heldout-person"
            _write_session(
                heldout_only,
                "S03",
                "2026-10-04_09-00-00",
                date="2026-10-04T09:00:00",
                session_role="heldout_test",
            )
            with self.assertRaises(TrainingError):
                train_participant("S03", sessions_root=heldout_only, models_root=root / "models")
            self.assertFalse((root / "models" / "S03" / "lock.json").exists())
            with self.assertRaises(ConfigError):
                load_records("S01/../S02", root)

    def test_demo_abstains_and_cannot_fire_twice(self):
        menu = MenuSession(
            [
                {"id": "water", "label": "WATER", "spoken": "I would like water."},
                {"id": "bathroom", "label": "BATHROOM", "spoken": "I need the bathroom."},
            ],
            threshold=0.8,
            cooldown_s=1.5,
        )
        self.assertTrue(menu.open_window(0.0))
        abstained = menu.close_window("FISTS", 0.4, 1.0)
        self.assertEqual(abstained["action"], "not_sure")
        self.assertEqual(abstained["read_as"], "FISTS")
        self.assertEqual(abstained["spoken"], "")
        self.assertIn("Read as FISTS", feedback_text(abstained)[0])
        self.assertEqual(menu.index, 0)
        second = menu.close_window("FISTS", 0.99, 1.1)
        self.assertEqual(second["reason"], "no_open_window")
        self.assertEqual(second["spoken"], "")
        self.assertTrue(menu.open_window(2.0))
        selected = menu.close_window("FISTS", 0.95, 2.0)
        self.assertEqual(selected["action"], "select")
        self.assertEqual(selected["item"], "WATER")
        self.assertEqual(selected["spoken"], "I would like water.")
        self.assertEqual(selected["read_as"], "FISTS")
        self.assertIn("Read as FISTS. Selected WATER.", feedback_text(selected)[0])
        self.assertEqual(menu.close_window("FISTS", 0.99, 2.1)["reason"], "no_open_window")
        self.assertFalse(menu.open_window(2.2))
        self.assertTrue(menu.open_window(4.0))
        moved = menu.close_window("FEET", 0.91, 4.0)
        self.assertEqual(moved["action"], "next")
        self.assertEqual(moved["read_as"], "FEET")
        self.assertEqual(feedback_text(moved)[0], "Read as FEET. Highlight moved to BATHROOM.")
        self.assertEqual(menu.current["label"], "BATHROOM")

    def test_cyton_rail_and_both_class_probabilities_are_visible(self):
        n = 500
        rail = np.full(n, -187_500.0)
        rail[:5] = 0.0
        cz = assess_channel("Cz", rail)
        self.assertEqual(cz["status"], "saturated")
        self.assertIn("not passing a usable signal", channel_warning(cz))
        offset = np.full(n, 82_000.0) + np.linspace(-50, 50, n)
        c3 = assess_channel("C3", offset)
        self.assertEqual(c3["status"], "offset")
        self.assertIn("C3 OFFSET 82000", format_channel_summary([c3]))
        self.assertIn("82000", channel_warning(c3))
        stuck = np.full(n, 1_200.0)
        stuck[0] = 8_000.0
        stuck[250] = 8_000.0
        self.assertEqual(assess_channel("P3", stuck)["status"], "flat")
        rng = np.random.default_rng(0)
        healthy = rng.normal(0.0, 20.0, size=n)
        self.assertEqual(assess_channel("O2", healthy)["status"], "ok")
        self.assertIsNone(channel_warning(assess_channel("O2", healthy)))
        spike = healthy.copy()
        spike[0] = -187_500.0
        self.assertEqual(assess_channel("C4", spike)["status"], "ok")
        summary = format_channel_summary([cz, c3])
        self.assertIn("Cz SATURATED", summary)
        self.assertIn("C3 OFFSET", summary)

        session = BoardSession()
        session.info = {"channel_names": ["C3", "Cz"], "eeg_rows_used": [0, 1]}
        data = np.zeros((2, n))
        data[0] = healthy
        data[1] = rail
        warnings = session._signal_warnings(data)
        self.assertEqual(session.info["channel_report"][0]["status"], "ok")
        self.assertEqual(session.info["channel_report"][1]["status"], "saturated")
        self.assertTrue(any("Cz" in text and "rail" in text for text in warnings))
        self.assertFalse(any(text.startswith("C3 ") for text in warnings))

        class _Feet:
            def predict_microvolts(self, buffer, sfreq, cue_index):
                return "FEET", 0.62, {"FISTS": 0.38, "FEET": 0.62}

        class _Boom:
            def predict_microvolts(self, buffer, sfreq, cue_index):
                raise RuntimeError("epoch window ran off the ends")

        menu = MenuSession(
            [{"id": "water", "label": "WATER", "spoken": "I would like water."}],
            threshold=0.5,
            cooldown_s=1.5,
        )
        self.assertTrue(menu.open_window(0.0))
        scored = score_window(_Feet(), np.zeros((8, 10)), 250.0, 5, menu, 1.0)
        self.assertEqual(scored["read_as"], "FEET")
        self.assertEqual(scored["probabilities"], {"FISTS": 0.38, "FEET": 0.62})
        self.assertEqual(scored["confidence"], 0.62)
        self.assertEqual(scored["scoring_error"], "")
        text = feedback_text(scored)[0]
        self.assertIn("FISTS 0.38", text)
        self.assertIn("FEET 0.62", text)
        self.assertTrue(menu.open_window(10.0))
        failed = score_window(_Boom(), np.zeros((8, 10)), 250.0, 5, menu, 11.0)
        self.assertEqual(failed["reason"], "scoring_error")
        self.assertEqual(failed["read_as"], "")
        self.assertIsNone(failed["probabilities"]["FISTS"])
        self.assertIsNone(failed["probabilities"]["FEET"])
        self.assertIn("could not be scored", feedback_text(failed)[0])
        self.assertEqual(menu.phase, "idle")

    def test_foundation_refuses_a_different_montage(self):
        with self.assertRaises(FoundationError) as caught:
            assert_compatible(list(MONTAGE), ["Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2"])
        self.assertIn("Refusing to rename", str(caught.exception))
        with self.assertRaises(FoundationError):
            assert_compatible(list(MONTAGE), [])
        with self.assertRaises(FoundationError):
            assert_compatible(list(MONTAGE), list(MONTAGE), missing_policy="zero")
        with tempfile.TemporaryDirectory() as tmp:
            status = adapter_status(Path(tmp))
        self.assertFalse(status["available"])
        self.assertFalse(status["in_main_figure"])

    def test_missing_lock_refuses_another_persons_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(DecisionError):
                load_locked_decoder("S01", root)
            folder = root / "S01"
            folder.mkdir()
            (folder / "lock.json").write_text(
                json.dumps({"participant_id": "S01", "locked_model": "csp_lda"}),
                encoding="utf-8",
            )
            with self.assertRaises(DecisionError):
                load_locked_decoder("S01", root)

    def test_demo_buffer_covers_the_notebook_epoch(self):
        demo = load_demo()
        sfreq = 250.0
        pre = int(round((FILTER_PAD_S + float(demo["ready_s"])) * sfreq))
        post = int(round((float(demo["imagery_s"]) + EPOCH_TAIL_S) * sfreq))
        rng = np.random.default_rng(4)
        uv = rng.normal(scale=10.0, size=(8, pre + post))
        analysis = analysis_copy(uv, sfreq)
        cue = map_index(pre, uv.shape[1], analysis.shape[1])
        primary, control = epochs_at_cue(analysis, cue)
        self.assertEqual(primary.shape[1], 577)
        self.assertEqual(control.shape[1], 449)


def _notebook11_d1(trials: np.ndarray, groups: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """Literal copy of notebook 11 section D1, for the alignment comparison."""
    from scipy.linalg import fractional_matrix_power

    data = np.asarray(trials, dtype=np.float64)
    aligned = np.empty_like(data)
    for subject in np.unique(groups):
        index = np.where(groups == subject)[0]
        covariances = np.array([trial @ trial.T / trial.shape[1] for trial in data[index]])
        reference = covariances.mean(axis=0)
        reference = 0.5 * (reference + reference.T)
        reference = reference + reg * (np.trace(reference) / reference.shape[0]) * np.eye(reference.shape[0])
        inverse_sqrt = np.real(fractional_matrix_power(reference, -0.5))
        for trial_index in index:
            aligned[trial_index] = inverse_sqrt @ data[trial_index]
    return aligned


class AlignmentTests(unittest.TestCase):
    def test_alignment_is_unsupervised_and_leaves_the_lock_alone(self):
        parameters = inspect.signature(euclidean_align).parameters
        self.assertNotIn("labels", parameters)
        self.assertNotIn("y", parameters)
        self.assertEqual(primary_length(), 577)
        self.assertEqual(control_length(), 449)
        rng = np.random.default_rng(2)
        trials = rng.normal(size=(10, 8, 64))
        groups = np.array([1] * 4 + [2] * 6)
        snapshot = trials.copy()
        aligned = euclidean_align(trials, groups)
        np.testing.assert_array_equal(trials, snapshot)
        np.testing.assert_allclose(aligned, _notebook11_d1(trials, groups), atol=1e-8)
        np.testing.assert_allclose(euclidean_align(trials), _notebook11_d1(trials, np.zeros(len(trials))), atol=1e-8)
        np.testing.assert_allclose(euclidean_align(trials[::-1]), euclidean_align(trials)[::-1], atol=1e-8)
        for subject in (1, 2):
            chosen = aligned[groups == subject]
            covariances = np.array([trial @ trial.T / trial.shape[1] for trial in chosen])
            reference = covariances.mean(axis=0)
            diagonal = float(np.diag(reference).mean())
            off_diagonal = float(np.abs(reference[~np.eye(reference.shape[0], dtype=bool)]).mean())
            self.assertLess(abs(diagonal - 1.0), 0.05)
            self.assertLess(off_diagonal, 0.1)

        primary = rng.normal(size=(3, 8, primary_length()))
        cropped = control_window(primary)
        self.assertEqual(cropped.shape, (3, 8, control_length()))
        self.assertTrue(np.array_equal(cropped, primary[:, :, 128:]))
        with self.assertRaises(ValueError):
            control_window(np.zeros((2, 8, 100)))

        n_times = primary_length()
        x_train = rng.normal(scale=0.2, size=(12, 8, n_times))
        y_train = np.array([0] * 6 + [1] * 6)
        x_test = rng.normal(scale=0.2, size=(8, 8, n_times))
        y_test = np.array([0] * 4 + [1] * 4)
        wave = np.sin(np.linspace(0, 12, n_times))
        x_train[:6, 0, :] += wave
        x_train[6:, 2, :] += 1.4 * wave
        x_test[:4, 0, :] += wave
        x_test[4:, 2, :] += 1.4 * wave
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.json"
            lock.write_text(
                json.dumps({"participant_id": "S01", "locked_model": "csp_lda"}),
                encoding="utf-8",
            )
            original = lock.read_bytes()
            scores = fit_ea_scores(x_train, y_train, x_test, y_test)
            self.assertEqual(lock.read_bytes(), original)
        for name in ("csp_lda", "tangent_svm", "mdm"):
            self.assertIn("primary_ea", scores[name])
            self.assertIn("control_ea", scores[name])
            self.assertGreaterEqual(scores[name]["primary_ea"], 0.0)
            self.assertLessEqual(scores[name]["primary_ea"], 1.0)

        calls = []
        real_align = euclidean_align

        def spy(data):
            calls.append(int(np.asarray(data).shape[0]))
            return real_align(data)

        with patch("scripts.evaluation.calibration_curve.euclidean_align", spy):
            rows = score_curve(x_train, y_train, x_test, y_test, counts=(4,), models=("csp_lda",))
        self.assertEqual(calls, [len(y_test), 8])
        self.assertEqual({row["alignment"] for row in rows}, {"none", "euclidean"})
        self.assertTrue(all(row["window"] == "primary" for row in rows))
        source = inspect.getsource(evaluate_participant)
        self.assertIn('locked.get("primary")', source)
        self.assertIn('locked.get("primary_ea")', source)
        self.assertLess(source.index('["headline_balanced_accuracy"]'), source.index('["headline_balanced_accuracy_ea"]'))

    def test_menu_text_names_both_scores_and_keeps_the_unaligned_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIn("No personal accuracy is claimed.", official_score_text("S01", root))
            folder = root / "S01"
            folder.mkdir()
            (folder / "official_pair.json").write_text(
                json.dumps({"headline_balanced_accuracy": 0.61, "protocols_matched": True}),
                encoding="utf-8",
            )
            plain = official_score_text("S01", root)
            self.assertIn("0.61", plain)
            self.assertNotIn("With Euclidean alignment", plain)
            (folder / "official_pair.json").write_text(
                json.dumps(
                    {
                        "headline_balanced_accuracy": 0.61,
                        "headline_balanced_accuracy_ea": 0.72,
                        "protocols_matched": True,
                    }
                ),
                encoding="utf-8",
            )
            both = official_score_text("S01", root)
            self.assertIn("calibration alignment: 0.61", both)
            self.assertIn("realigned on its own trials: 0.72", both)
            self.assertIn("tuned tangent-space SVM after Euclidean alignment", both)


class EyesTaskTests(unittest.TestCase):
    def _epochs(self, n_per_class=20, seed=0):
        from scripts.common.config import MONTAGE
        from scripts.preprocessing.epoch_trials import RESAMPLE_HZ, primary_length

        rng = np.random.default_rng(seed)
        times = np.arange(primary_length()) / RESAMPLE_HZ - 0.5
        X = rng.normal(0, 5e-6, (2 * n_per_class, 8, primary_length()))
        y = np.array([0] * n_per_class + [1] * n_per_class)
        for index in range(n_per_class):
            for name in ("O1", "O2"):
                X[index, MONTAGE.index(name)] += 20e-6 * np.sin(2 * np.pi * 10 * times + rng.uniform(0, 6))
        return X, y

    def test_alpha_model_separates_closed_from_open(self):
        from scripts.training.eyes_model import alpha_features, fit_eyes_model

        X, y = self._epochs()
        self.assertEqual(alpha_features(X).shape, (40, 2))
        fitted = fit_eyes_model(X, y, "S01", 3)
        self.assertGreaterEqual(fitted["scores"]["eyes_alpha"], 0.9)
        label, confidence, probabilities = fitted["decoders"]["eyes_alpha"].predict(X[0])
        self.assertEqual(label, "FISTS")
        self.assertEqual(set(probabilities), {"FISTS", "FEET"})

    def test_demo_loads_the_eyes_lock_only_for_the_eyes_task(self):
        import joblib
        from scripts.training.eyes_model import fit_eyes_model

        X, y = self._epochs()
        fitted = fit_eyes_model(X, y, "S01", 3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "S01" / "eyes"
            folder.mkdir(parents=True)
            joblib.dump(fitted["decoders"]["eyes_alpha"], folder / "eyes_alpha.joblib")
            lock = {"participant_id": "S01", "task": "eyes", "locked_model": "eyes_alpha", "threshold": 0.8}
            (folder / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
            decoder, payload = load_locked_decoder("S01", root, task="eyes")
            self.assertEqual(payload["locked_model"], "eyes_alpha")
            with self.assertRaises(DecisionError):
                load_locked_decoder("S01", root)
            lock["task"] = "imagery"
            (folder / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
            with self.assertRaises(DecisionError):
                load_locked_decoder("S01", root, task="eyes")

    def test_manual_threshold_is_recorded_beside_the_curve_choice(self):
        with self.assertRaises(TrainingError):
            train_participant("S01", sessions_root=Path(tempfile.gettempdir()) / "no-sessions-here", task="eyes", threshold=0.4)
        source = inspect.getsource(train_participant)
        self.assertIn('fitted["threshold_source"] = "manual"', source)
        self.assertIn("threshold_from_curve", source)

    def test_scan_mode_selects_only_on_a_confident_close(self):
        items = [{"id": "water", "label": "WATER", "spoken": "Water."}, {"id": "food", "label": "FOOD", "spoken": "Food."}]
        menu = MenuSession(items, threshold=0.85, cooldown_s=0.0, scan=True)
        for label, confidence, action, item in (
            ("FEET", 0.75, "next", "FOOD"),
            ("FISTS", 0.80, "next", "WATER"),
            ("FISTS", 0.95, "select", "WATER"),
            ("FEET", 0.99, "next", "FOOD"),
        ):
            menu.open_window(0.0)
            result = menu.close_window(label, confidence, 0.0)
            self.assertEqual((result["action"], result["item"]), (action, item))
        self.assertIn("moved on to FOOD", feedback_text({**result, "reason": "scan_advance"}, "eyes")[0])
        plain = MenuSession(items, threshold=0.85, cooldown_s=0.0)
        plain.open_window(0.0)
        self.assertEqual(plain.close_window("FEET", 0.75, 0.0)["action"], "not_sure")

    def test_eyes_ea_score_is_reported_beside_the_writeup_models(self):
        X, y = self._epochs()
        X2, y2 = self._epochs(seed=1)
        scores = fit_ea_scores(X, y, X2, y2, include_eyes=True)
        self.assertIn("eyes_alpha", scores)
        self.assertGreaterEqual(scores["eyes_alpha"]["primary_ea"], 0.9)
        self.assertNotIn("eyes_alpha", fit_ea_scores(X, y, X2, y2))

    def test_eyes_winner_prefers_the_writeup_model_on_a_tie(self):
        from scripts.training.eyes_model import choose_eyes_winner

        self.assertEqual(choose_eyes_winner({"tangent_svm": 0.998, "csp_lda": 1.0, "mdm": 1.0, "eyes_alpha": 0.97}), "tangent_svm")
        self.assertEqual(choose_eyes_winner({"tangent_svm": 0.90, "csp_lda": 0.95, "mdm": None, "eyes_alpha": 0.97}), "eyes_alpha")
        with self.assertRaises(TrainingError):
            choose_eyes_winner({"tangent_svm": None})

    def test_eyes_lock_is_aligned_and_asks_for_realignment(self):
        from scripts.training.eyes_model import fit_eyes_model

        X, y = self._epochs()
        fitted = fit_eyes_model(X, y, "S01", 3)
        self.assertTrue(fitted["realign_per_session"])
        self.assertIn(fitted["winner"], fitted["decoders"])
        for decoder in fitted["decoders"].values():
            self.assertEqual(decoder.alignment.shape, (8, 8))

    def test_demo_uses_a_realignment_only_on_its_own_day(self):
        from scripts.demo.realign import todays_realignment

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            matrix, sentence = todays_realignment(folder, today="2026-11-08")
            self.assertIsNone(matrix)
            payload = {"session": "2026-11-08_09-00-00", "session_date": "2026-11-08", "matrix": np.eye(8).tolist()}
            (folder / "realign.json").write_text(json.dumps(payload), encoding="utf-8")
            matrix, sentence = todays_realignment(folder, today="2026-11-08")
            self.assertEqual(matrix.shape, (8, 8))
            self.assertIn("today", sentence)
            matrix, sentence = todays_realignment(folder, today="2026-11-09")
            self.assertIsNone(matrix)
            self.assertIn("not today", sentence)

    def test_a_lock_made_after_the_heldout_session_is_flagged(self):
        from types import SimpleNamespace

        from scripts.evaluation.evaluate_model import _created_after

        heldout = SimpleNamespace(path=Path("2026-11-07_09-06-39"))
        self.assertTrue(_created_after({"created": "2026-11-07T12:00:00"}, heldout))
        self.assertFalse(_created_after({"created": "2026-11-06T17:07:47"}, heldout))

    def test_eyes_feedback_uses_eye_words(self):
        selected = {"action": "select", "item": "WATER", "spoken": "", "read_as": "FISTS",
                    "probabilities": {"FISTS": 0.9, "FEET": 0.1}}
        text = feedback_text(selected, "eyes")[0]
        self.assertIn("Read as EYES CLOSED. Selected WATER.", text)
        self.assertIn("EYES CLOSED 0.90, EYES OPEN 0.10", text)


class HeldoutDaysTests(unittest.TestCase):
    def test_ledger_keeps_other_locks_and_pools_only_clean_days(self):
        from scripts.evaluation.evaluate_model import _update_ledger

        def day(lock_created, model, session, clean, correct):
            return {
                "lock_created": lock_created, "locked_model": model, "session": session,
                "clean": clean, "n_correct": correct, "n_trials": 80, "balanced_accuracy": correct / 80,
            }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eyes_heldout_days.json"
            _update_ledger(path, "S01", "eyes", {}, [day("2026-11-06T17:13:57", "eyes_alpha", "d1", True, 69)])
            ledger = _update_ledger(
                path, "S01", "eyes", {},
                [day("2026-11-07T09:19:27", "csp_lda", "d1", False, 78), day("2026-11-07T09:19:27", "csp_lda", "d2", True, 70)],
            )
            # Rescoring the same lock and day replaces only that entry.
            ledger = _update_ledger(path, "S01", "eyes", {}, [day("2026-11-07T09:19:27", "csp_lda", "d2", True, 72)])
        self.assertEqual(len(ledger["entries"]), 3)
        alpha = ledger["summary"]["eyes_alpha @ 2026-11-06T17:13:57"]
        self.assertEqual((alpha["clean_days"], alpha["clean_correct"]), (1, 69))
        csp = ledger["summary"]["csp_lda @ 2026-11-07T09:19:27"]
        self.assertEqual((csp["days"], csp["clean_days"], csp["clean_correct"], csp["clean_trials"]), (2, 1, 72, 80))

    def test_calibration_block_uses_only_the_first_trials_for_the_reference(self):
        from scripts.evaluation.evaluate_model import _calibration_split

        rng = np.random.default_rng(3)
        x = rng.normal(size=(30, 8, 50))
        y = np.array([0, 1] * 15)
        rest_x, rest_y = _calibration_split(x, y, 10)
        self.assertEqual(rest_x.shape[0], 20)
        np.testing.assert_array_equal(rest_y, y[10:])
        changed = x.copy()
        changed[10:] *= 5.0  # Later trials must not move the reference.
        rest_changed, _ = _calibration_split(changed, y, 10)
        np.testing.assert_allclose(rest_changed, rest_x * 5.0)
        self.assertIsNone(_calibration_split(x, y, None))



class ReferenceStepTests(unittest.TestCase):
    FS = 250.0

    def _eeg(self, seconds=30, steps=(), seed=0):
        rng = np.random.default_rng(seed)
        n = int(seconds * self.FS)
        data = rng.normal(0.0, 10.0, size=(8, n)) + np.linspace(-9000, 9000, 8)[:, None]
        for at_s, size in steps:
            data[:, int(at_s * self.FS) :] += size
        return data

    def test_common_step_is_found_and_a_single_channel_shift_is_not(self):
        from scripts.acquisition.board_session import detect_common_steps

        data = self._eeg(steps=[(12.0, 9000.0)])
        found = detect_common_steps(data, self.FS)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["time_s"], 12.0, delta=0.6)
        self.assertGreater(found[0]["size_uv"], 8000)
        one = self._eeg()
        one[3, int(12 * self.FS) :] += 9000.0
        self.assertEqual(detect_common_steps(one, self.FS), [])
        self.assertEqual(detect_common_steps(self._eeg(), self.FS), [])
        down = detect_common_steps(self._eeg(steps=[(8.0, -3000.0), (20.0, 5000.0)]), self.FS)
        self.assertEqual(len(down), 2)

    def test_channel_line_shows_hum_and_rms_and_offsets_are_not_called_bad_electrodes(self):
        from scripts.acquisition.board_session import assess_channels, channel_status_text

        t = np.arange(int(4 * self.FS)) / self.FS
        rng = np.random.default_rng(1)
        quiet = rng.normal(0, 10.0, t.size)
        humming = quiet + 40.0 * np.sin(2 * np.pi * 60.0 * t)
        reports = assess_channels(np.vstack([quiet, humming]), ["C3", "Cz"], self.FS)
        self.assertLess(reports[0]["line_60hz_uv"], 3.0)
        self.assertGreater(reports[1]["line_60hz_uv"], 20.0)
        self.assertTrue(5.0 < reports[0]["rms_1_40_uv"] < 20.0)
        text, bad = channel_status_text(reports)
        self.assertIn("60Hz", text)
        self.assertIn("rms", text)
        self.assertTrue(bad)
        short = assess_channels(np.vstack([quiet[:100]]), ["C3"], self.FS)
        self.assertNotIn("line_60hz_uv", short[0])
        offset = assess_channel("C3", np.full(500, 82_000.0) + np.linspace(-50, 50, 500))
        self.assertNotIn("Check that electrode", channel_warning(offset))
        self.assertIn("reference", channel_warning(offset))

    def test_saved_steps_flag_nearby_trials_and_never_remove_one(self):
        from scripts.acquisition.storage import find_reference_steps, flag_reference_steps

        data = np.zeros((24, int(30 * self.FS)))
        data[1:9] = self._eeg(seconds=30, steps=[(12.0, 9000.0)])
        data[22] = 1000.0 + np.arange(data.shape[1]) / self.FS
        steps = find_reference_steps(data, list(range(1, 9)), 22)
        self.assertEqual(len(steps), 1)
        stamp = steps[0]["timestamp"]
        events = [
            {"condition": "FISTS", "cue_timestamp": stamp + 0.5},
            {"condition": "FEET", "cue_timestamp": stamp + 3.0},
            {"condition": "baseline_start", "cue_timestamp": ""},
        ]
        self.assertEqual(flag_reference_steps(events, steps), 1)
        self.assertEqual([e["reference_step_flag"] for e in events], [True, False, False])
        self.assertEqual(len(events), 3)

    def test_break_shows_the_warning_without_touching_the_marker_callback(self):
        from scripts.acquisition.experiment import Phase

        shown = []

        class View:
            def show_cue(self, display, instruction, progress):
                shown.append(instruction)

        class Board:
            info = {}

        controller = ExperimentController(None, Board(), None, View(), [], None, play=lambda _n: None)
        controller.pending_steps = [(1000.0, 9000.0)]
        phase = Phase("break", None, "Rest", "Press Space.", None, "", wait_for_key=True)
        self.assertIn("Reference moved 1x", controller._instruction_for(phase))
        self.assertEqual(controller.pending_steps, [])
        self.assertEqual(controller._instruction_for(phase), "Press Space.")
        cue = Phase("cue", 4.0, "FISTS", "x", 1, "")
        controller.pending_steps = [(1.0, 9000.0)]
        self.assertEqual(controller._instruction_for(cue), "x")
        source = inspect.getsource(ExperimentController._enter)
        self.assertNotIn("detect_common_steps", source)
        self.assertNotIn("_watch_reference", source)

    def test_report_ignores_a_backwards_counter_step_and_lists_steps(self):
        from scripts.acquisition import quality_report as qr

        n = 1000
        counter = (np.arange(n) % 256).astype(float)
        counter = np.concatenate([counter[:500], counter[501:502], counter[500:501], counter[502:]])
        data = np.zeros((24, n))
        data[0] = counter
        data[22] = np.arange(n) / self.FS
        cont = qr.continuity(data)
        self.assertEqual(cont["out_of_order_steps"], 1)
        self.assertEqual(cont["samples_missing_est"], 0)
        data[1:9] = self._eeg(seconds=n / self.FS, steps=[(2.0, 9000.0)])
        steps = qr.common_steps(data)
        self.assertEqual(len(steps), 1)
        self.assertAlmostEqual(steps[0]["elapsed_s"], 2.0, delta=0.6)

    def test_trial_window_rms_leaves_break_steps_out(self):
        from scripts.acquisition import quality_report as qr

        n = int(60 * self.FS)
        data = np.zeros((24, n))
        data[22] = 500.0 + np.arange(n) / self.FS
        data[1:9] = self._eeg(seconds=60, steps=[(40.0, 90_000.0), (48.0, -90_000.0)])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (folder / "events.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["condition", "cue_timestamp"])
                writer.writerow(["FISTS", 510.0])
                writer.writerow(["FEET", 520.0])
            result = qr.trial_window_rms(data, folder / "events.csv", {"timing": {"imagery_s": 4.0}})
        self.assertEqual(result["n_trials"], 2)
        for value in result["rms_1_40_uv"].values():
            self.assertLess(value, 15.0)


if __name__ == "__main__":
    unittest.main()
