"""WP3 offline candidate study for S01 imagery. Read-only.

Every recording here is development data. Nothing scored here is a headline, no
lock is created or replaced, and no held-out day chooses a model: the numbers
only shortlist pipelines for new recordings (Gate 1 in
docs/imagery_improvement_plan.md).

``annotate_and_epoch`` rewrites the artifact flags in ``events.csv``, so each
session folder is copied into a temporary folder first and only the copy is
epoched. Nothing under data/ or models/ is written.

Scoring (no shuffled CV):
- leave-one-block-out (LOBO) within a day: the held-out block uses the
  alignment reference of the training blocks;
- train one day -> test the other, three ways: ``train_ref`` (the training
  day's reference, what the saved lock does today), ``calib10`` (reference from
  the test day's first 10 trials, labels unused, only the other 70 scored; the
  deployable number) and ``own_ref`` (reference from all test-day trials,
  transductive, labels unused).

The eight candidates are fixed in CANDIDATES before any score was seen.

Run from the repository root:
    python -m scripts.analysis.imagery_candidates --part a
    python -m scripts.analysis.imagery_candidates --part b --physionet-lr <folder with runs 4/8/12>
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SESSIONS = REPO / "data" / "openbci" / "sessions" / "S01"
ARCHIVE = REPO / "data" / "openbci" / "archive" / "2026-11-06" / "sessions" / "S01"
LOCK_DIR = REPO / "models" / "subject_specific" / "S01"
PHYSIONET_FF = REPO / "data" / "MNE-eegbci-data"
OUT = REPO / "results" / "openbci" / "S01" / "imagery_candidates.json"

DAY_1107 = SESSIONS / "2026-11-07_09-50-41"
DAY_1111 = SESSIONS / "2026-11-11_09-48-20"
MOVE_FF = ARCHIVE / "2026-11-01_15-44-14"
MOVE_LR = (ARCHIVE / "2026-11-01_18-21-07", ARCHIVE / "2026-11-01_18-43-50")
SESSION_NOTES = {
    "2026-11-07_09-50-41": "fists/feet imagery, the lock's train day",
    "2026-11-11_09-48-20": "fists/feet imagery with slight real movement on purpose (debug step)",
    "2026-11-01_15-44-14": "fists/feet real movement (archived pilot), diagnosis only",
    "2026-11-01_18-21-07": "right/left hand real movement, 10+10 (archived pilot), diagnosis only",
    "2026-11-01_18-43-50": "right/left hand real movement, 10+10 (archived pilot), diagnosis only",
}
COPY_FILES = ("eeg_samples.csv", "events.csv", "session_metadata.json", "raw_brainflow.csv")
CALIB_TRIALS = 10
FS = 128.0
WIDE_TMIN, WIDE_TMAX = -2.0, 4.0
MOTOR3 = ("C3", "Cz", "C4")
MOTOR_PARIETAL = ("C3", "Cz", "C4", "P3", "Pz", "P4")
FILTER_BANK = ((8.0, 12.0), (12.0, 16.0), (16.0, 24.0), (24.0, 30.0))
BIPOLAR = (("Cz", "C3"), ("Cz", "C4"), ("C3", "C4"))
BP_BANDS = ((8.0, 13.0), (13.0, 30.0))
EXPECTED_LOCK_SCORE = 0.65

# Fixed before scoring. Items 3, 4 and 8 have two variants each, as the plan lists them.
CANDIDATES = {
    "c1_baseline": "Current lock: 8 ch, -0.5-4 s, 7-30 Hz, EA, Ledoit-Wolf, Riemannian tangent space, tuned RBF SVM (calibrated).",
    "c2_ts_lda": "Same EA tangent features, shrinkage LDA (lsqr, Ledoit-Wolf shrinkage).",
    "c3a_motor3": "C3, Cz, C4 only; otherwise the baseline (EA, tangent space, tuned SVM).",
    "c3b_motor_parietal": "C3, Cz, C4, P3, Pz, P4 (O1/O2 dropped); otherwise the baseline.",
    "c4a_win_0p5_4": "Window 0.5-4.0 s (baselined -0.5-0 first, EA on the crop); otherwise the baseline.",
    "c4b_win_1_4": "Window 1.0-4.0 s; otherwise the baseline.",
    "c5_bipolar_bandpower": "Reference-free: log Welch power of Cz-C3, Cz-C4, C3-C4 in 8-13 and 13-30 Hz over 0.5-4 s, centred on each day's (or block set's) mean, shrinkage LDA. No EA.",
    "c6_filterbank_ts": "Filter bank 8-12, 12-16, 16-24, 24-30 Hz; EA and tangent space per band; 144 features; shrinkage LDA.",
    "c7_physionet_pretrain": "PhysioNet runs of the same pair on the same 8 channels (each subject EA-aligned), plus the S01 training trials weighted to equal total weight; tangent space on the pool; standardised logistic regression (C=1).",
    "c8a_fists_vs_rest": "FISTS-slot imagery 1-3 s vs the same trials' fixation -2-0 s; EA, tangent space, shrinkage LDA. Early read for WP7.",
    "c8b_feet_vs_rest": "FEET-slot imagery 1-3 s vs the same trials' fixation -2-0 s; as c8a.",
}


# ---------------------------------------------------------------------------
# Loading


def load_session(folder: Path) -> dict:
    """Epochs from a temporary copy of the folder. The original is not touched."""
    from scripts.preprocessing.epoch_trials import (
        BASELINE,
        PRIMARY_TMAX,
        PRIMARY_TMIN,
        analysis_copy,
        annotate_and_epoch,
        cut_epoch,
        load_eeg_columns,
        map_index,
        nearest_sample,
    )

    folder = Path(folder)
    with tempfile.TemporaryDirectory(prefix="wp3_") as tmp:
        copy = Path(tmp) / folder.name
        copy.mkdir()
        for name in COPY_FILES:
            if (folder / name).exists():
                shutil.copy2(folder / name, copy / name)
        ep = annotate_and_epoch(copy, processed_root=None)
        meta = json.loads((copy / "session_metadata.json").read_text(encoding="utf-8"))
        eeg_uv, timestamps, _ = load_eeg_columns(copy / "eeg_samples.csv")
        sfreq = float(meta["sampling_rate_hz"])
        analysis = analysis_copy(eeg_uv, sfreq)
        wide, blocks = [], []
        for trial in ep["trial_ids"]:
            row = ep["events_by_trial"][trial]
            cue_in = nearest_sample(timestamps, float(row["cue_timestamp"]), sfreq)
            cue_out = map_index(cue_in, eeg_uv.shape[1], analysis.shape[1])
            wide.append(cut_epoch(analysis, cue_out, WIDE_TMIN, WIDE_TMAX, None))
            blocks.append(int(row["block_index"]))
        flags = sum(1 for t in ep["trial_ids"] if str(ep["events_by_trial"][t].get("artifact_flag")) == "True")
    wide = np.stack(wide)
    # The primary epoch rebuilt from the wide cut must equal annotate_and_epoch's.
    rebuilt = np.stack([_window(w, PRIMARY_TMIN, PRIMARY_TMAX, BASELINE) for w in wide])
    if not np.allclose(rebuilt, ep["X_primary"], atol=1e-12):
        raise RuntimeError(f"{folder.name}: rebuilt primary epochs differ from annotate_and_epoch.")
    return {
        "name": folder.name,
        "X": np.asarray(ep["X_primary"]),
        "wide": wide,
        "y": np.asarray(ep["y"], dtype=int),
        "block": np.asarray(blocks, dtype=int),
        "order": np.arange(len(ep["y"])),
        "channels": list(ep["channel_names"]),
        "cue_labels": meta.get("cue_labels", {"FISTS": "FISTS", "FEET": "FEET"}),
        "artifact_trials": flags,
        "seed": int(meta.get("master_seed") or 0),
    }


def _idx(t: float) -> int:
    return int(round((t - WIDE_TMIN) * FS))


def _window(wide_trial: np.ndarray, tmin: float, tmax: float, baseline=None) -> np.ndarray:
    seg = np.array(wide_trial[:, _idx(tmin) : _idx(tmax) + 1], dtype=np.float64)
    if baseline is not None:
        b = wide_trial[:, _idx(baseline[0]) : _idx(baseline[1]) + 1]
        seg -= b.mean(axis=1, keepdims=True)
    return seg


# ---------------------------------------------------------------------------
# Trial sets ("views"): what each candidate is fed


def view_primary(sess: dict, channels=None, tmin: float = -0.5) -> dict:
    """Primary epoch (baselined -0.5-0), optionally channel-picked and cropped from tmin."""
    X = sess["X"]
    if channels is not None:
        X = X[:, [sess["channels"].index(c) for c in channels], :]
    if tmin > -0.5:
        X = X[:, :, int(round((tmin + 0.5) * FS)) :]
    return {"X": np.ascontiguousarray(X), "y": sess["y"], "group": sess["block"], "order": sess["order"]}


def view_vs_rest(sess: dict, code: int) -> dict:
    """Class `code` imagery 1-3 s (label 1) vs the same trials' fixation -2-0 s (label 0)."""
    keep = np.flatnonzero(sess["y"] == code)
    xs, ys, gs, os_ = [], [], [], []
    for i in keep:
        for label, (a, b) in ((0, (-2.0, 0.0)), (1, (1.0, 3.0))):
            seg = _window(sess["wide"][i], a, b)
            xs.append(seg - seg.mean(axis=1, keepdims=True))
            ys.append(label)
            gs.append(sess["block"][i])
            os_.append(2 * sess["order"][i] + label)
    return {"X": np.stack(xs), "y": np.asarray(ys), "group": np.asarray(gs), "order": np.asarray(os_)}


# ---------------------------------------------------------------------------
# Models. fit(X, y); predict(X, ref_X=None): ref_X gives the test alignment reference
# (None = the training reference).


def _lda():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


class TangentModel:
    """EA (per band) + Ledoit-Wolf + Riemannian tangent space + classifier."""

    def __init__(self, classifier: str, bands=None, seed: int = 1):
        self.classifier = classifier
        self.bands = bands
        self.seed = seed

    def _band(self, X, band):
        if band is None:
            return X
        from scipy.signal import butter, sosfiltfilt

        sos = butter(4, band, btype="bandpass", fs=FS, output="sos")
        return sosfiltfilt(sos, X, axis=-1)

    def fit(self, X, y):
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace

        from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix
        from scripts.training.models import build_pipeline, tune_tangent_svm

        y = np.asarray(y, dtype=int)
        bands = self.bands or [None]
        self.refs = [reference_matrix(self._band(X, b)) for b in bands]
        aligned = [apply_alignment(self._band(X, b), r) for b, r in zip(bands, self.refs)]
        if self.classifier == "svm_tuned":
            params = tune_tangent_svm(aligned[0], y, self.seed)
            self.params = {"C": float(params["C"]), "gamma": params["gamma"]}
            self.pipe = build_pipeline("tangent_svm", svm_C=params["C"], svm_gamma=params["gamma"])
            self.pipe.fit(aligned[0], y)
            return self
        self.ts = []
        feats = []
        for a in aligned:
            covs = Covariances(estimator="lwf").fit_transform(a)
            ts = TangentSpace(metric="riemann").fit(covs)
            self.ts.append(ts)
            feats.append(ts.transform(covs))
        self.clf = _lda().fit(np.hstack(feats), y)
        return self

    def predict(self, X, ref_X=None):
        from pyriemann.estimation import Covariances

        from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix

        bands = self.bands or [None]
        refs = self.refs if ref_X is None else [reference_matrix(self._band(ref_X, b)) for b in bands]
        aligned = [apply_alignment(self._band(X, b), r) for b, r in zip(bands, refs)]
        if self.classifier == "svm_tuned":
            return self.pipe.predict(aligned[0])
        feats = [ts.transform(Covariances(estimator="lwf").fit_transform(a)) for ts, a in zip(self.ts, aligned)]
        return self.clf.predict(np.hstack(feats))


class BipolarPowerModel:
    """Log band power of bipolar pairs over 0.5-4 s; LDA. Mean-centred per reference set."""

    def __init__(self, channels):
        self.pairs = [(channels.index(a), channels.index(b)) for a, b in BIPOLAR]

    def _feat(self, X):
        from scipy.signal import welch

        seg = X[:, :, int(round(1.0 * FS)) :]  # primary starts at -0.5 s; 0.5 s is sample 128
        bip = np.stack([seg[:, a] - seg[:, b] for a, b in self.pairs], axis=1)
        f, p = welch(bip, fs=FS, nperseg=128, axis=-1)
        out = [np.log(p[:, :, (f >= lo) & (f <= hi)].mean(axis=-1)) for lo, hi in BP_BANDS]
        return np.concatenate(out, axis=1)

    def fit(self, X, y):
        F = self._feat(X)
        self.mu = F.mean(axis=0)
        self.clf = _lda().fit(F - self.mu, y)
        return self

    def predict(self, X, ref_X=None):
        mu = self.mu if ref_X is None else self._feat(ref_X).mean(axis=0)
        return self.clf.predict(self._feat(X) - mu)


class PretrainModel:
    """PhysioNet (EA per subject) + S01 training trials, tangent space, logistic regression."""

    def __init__(self, pool_X, pool_y):
        self.pool_X = pool_X
        self.pool_y = np.asarray(pool_y, dtype=int)
        self._pool_covs = None

    def fit(self, X, y):
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix

        y = np.asarray(y, dtype=int)
        if self._pool_covs is None:
            self._pool_covs = Covariances(estimator="lwf").fit_transform(self.pool_X)
        self.ref = reference_matrix(X)
        covs = Covariances(estimator="lwf").fit_transform(apply_alignment(X, self.ref))
        all_covs = np.concatenate([self._pool_covs, covs])
        all_y = np.concatenate([self.pool_y, y])
        weight = np.concatenate([np.ones(len(self.pool_y)), np.full(len(y), len(self.pool_y) / max(len(y), 1))])
        self.ts = TangentSpace(metric="riemann").fit(all_covs)
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        self.clf.fit(self.ts.transform(all_covs), all_y, logisticregression__sample_weight=weight)
        return self

    def predict(self, X, ref_X=None):
        from pyriemann.estimation import Covariances

        from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix

        ref = self.ref if ref_X is None else reference_matrix(ref_X)
        covs = Covariances(estimator="lwf").fit_transform(apply_alignment(X, ref))
        return self.clf.predict(self.ts.transform(covs))


# ---------------------------------------------------------------------------
# Scoring


def ba_se(y, pred) -> dict:
    """Balanced accuracy with the standard error of the two recall rates."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    recalls, var = [], 0.0
    for code in (0, 1):
        mask = y == code
        n = int(mask.sum())
        r = float(np.mean(pred[mask] == code)) if n else float("nan")
        recalls.append(r)
        var += r * (1 - r) / n if n else 0.0
    return {
        "ba": round(float(np.mean(recalls)), 4),
        "se": round(float(np.sqrt(var) / 2), 4),
        "n": int(len(y)),
        "correct": int(np.sum(pred == y)),
        "recall_0": round(recalls[0], 4),
        "recall_1": round(recalls[1], 4),
    }


def lobo(view: dict, factory) -> dict:
    preds = np.full(len(view["y"]), -1)
    per_block = {}
    for g in np.unique(view["group"]):
        test = view["group"] == g
        model = factory().fit(view["X"][~test], view["y"][~test])
        preds[test] = model.predict(view["X"][test])
        per_block[int(g)] = round(float(np.mean(preds[test] == view["y"][test])), 3)
    out = ba_se(view["y"], preds)
    out["per_block_accuracy"] = per_block
    return out


def cross(train: dict, test: dict, factory, calib: int = CALIB_TRIALS) -> dict:
    model = factory().fit(train["X"], train["y"])
    out = {
        "train_ref": ba_se(test["y"], model.predict(test["X"])),
        "own_ref": ba_se(test["y"], model.predict(test["X"], ref_X=test["X"])),
    }
    order = np.argsort(test["order"])
    first, rest = order[:calib], order[calib:]
    if calib and len(rest) >= 10 and len(np.unique(test["y"][rest])) == 2:
        out["calib10"] = ba_se(test["y"][rest], model.predict(test["X"][rest], ref_X=test["X"][first]))
    return out


# ---------------------------------------------------------------------------
# Part A


def self_check(day_train: dict, day_test: dict) -> dict:
    """The saved lock and a refit of it must both give 0.650 on 11/11."""
    import joblib

    from scripts.training.models import tune_tangent_svm  # noqa: F401  (same path as the trainer)

    lock = json.loads((LOCK_DIR / "lock.json").read_text(encoding="utf-8"))
    decoder = joblib.load(LOCK_DIR / f"{lock['locked_model']}.joblib")
    saved = ba_se(day_test["y"], decoder.predict_labels(day_test["X"]))
    refit = TangentModel("svm_tuned", seed=day_train["seed"] or 1).fit(day_train["X"], day_train["y"])
    refit_score = ba_se(day_test["y"], refit.predict(day_test["X"]))
    saved_alignment_matches = bool(np.allclose(decoder.alignment, refit.refs[0]))
    passed = abs(saved["ba"] - EXPECTED_LOCK_SCORE) < 1e-3 and abs(refit_score["ba"] - EXPECTED_LOCK_SCORE) < 1e-3
    return {
        "expected": EXPECTED_LOCK_SCORE,
        "saved_lock": saved,
        "saved_lock_model": lock["locked_model"],
        "saved_lock_created": lock.get("created"),
        "saved_lock_svm_params": lock.get("svm_params"),
        "refit_from_11_07": refit_score,
        "refit_svm_params": refit.params,
        "refit_alignment_equals_saved": saved_alignment_matches,
        "passed": bool(passed),
    }


def factories(sess: dict, pools: dict, pair: str) -> dict:
    ch = sess["channels"]
    seed = sess["seed"] or 1
    f = {
        "c1_baseline": (lambda s: view_primary(s), lambda: TangentModel("svm_tuned", seed=seed)),
        "c2_ts_lda": (lambda s: view_primary(s), lambda: TangentModel("lda")),
        "c3a_motor3": (lambda s: view_primary(s, MOTOR3), lambda: TangentModel("svm_tuned", seed=seed)),
        "c3b_motor_parietal": (lambda s: view_primary(s, MOTOR_PARIETAL), lambda: TangentModel("svm_tuned", seed=seed)),
        "c4a_win_0p5_4": (lambda s: view_primary(s, tmin=0.5), lambda: TangentModel("svm_tuned", seed=seed)),
        "c4b_win_1_4": (lambda s: view_primary(s, tmin=1.0), lambda: TangentModel("svm_tuned", seed=seed)),
        "c5_bipolar_bandpower": (lambda s: view_primary(s), lambda: BipolarPowerModel(ch)),
        "c6_filterbank_ts": (lambda s: view_primary(s), lambda: TangentModel("lda", bands=FILTER_BANK)),
        "c8a_fists_vs_rest": (lambda s: view_vs_rest(s, 0), lambda: TangentModel("lda")),
        "c8b_feet_vs_rest": (lambda s: view_vs_rest(s, 1), lambda: TangentModel("lda")),
    }
    if pair in pools:
        model = PretrainModel(*pools[pair])  # one object, so the pool covariances are computed once
        f["c7_physionet_pretrain"] = (lambda s: view_primary(s), lambda: model)
    return f


def physionet_pool(pair: str, root: Path, cache: Path | None):
    from scripts.analysis.physionet_epochs import CYTON_EIGHT, load_pair, pick
    from scripts.preprocessing.euclidean_alignment import euclidean_align

    data = load_pair(root, pair, cache=cache)
    X = euclidean_align(pick(data, CYTON_EIGHT), groups=data["group"])
    return X, data["y"], {
        "subjects": int(len(np.unique(data["group"]))),
        "trials": int(len(data["y"])),
        "skipped": [str(s) for s in data["skipped"]],
    }


def physionet_only(pool_X, pool_y, test: dict) -> dict:
    """Diagnostic for c7: the PhysioNet pool alone (no S01 trials), test day on its own reference."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from scripts.preprocessing.euclidean_alignment import euclidean_align

    covs = Covariances(estimator="lwf").fit_transform(pool_X)
    ts = TangentSpace(metric="riemann").fit(covs)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(ts.transform(covs), pool_y)
    test_covs = Covariances(estimator="lwf").fit_transform(euclidean_align(test["X"]))
    return ba_se(test["y"], clf.predict(ts.transform(test_covs)))


def part_a(cache: Path | None, physionet_lr: Path | None) -> dict:
    import mne

    mne.set_log_level("ERROR")
    started = time.time()
    d07, d11, mff = load_session(DAY_1107), load_session(DAY_1111), load_session(MOVE_FF)
    lr = [load_session(p) for p in MOVE_LR]
    check = self_check(d07, d11)
    print(f"self-check: saved lock {check['saved_lock']['ba']:.3f}, refit {check['refit_from_11_07']['ba']:.3f} "
          f"(expected {EXPECTED_LOCK_SCORE}) -> {'PASS' if check['passed'] else 'FAIL'}", flush=True)
    pools, pool_info = {}, {}
    X, y, info = physionet_pool("fists_feet", PHYSIONET_FF, cache)
    pools["fists_feet"], pool_info["fists_feet"] = (X, y), info
    if physionet_lr is not None:
        X, y, info = physionet_pool("left_right", physionet_lr, cache)
        pools["left_right"], pool_info["left_right"] = (X, y), info

    results = {name: {"description": desc} for name, desc in CANDIDATES.items()}
    ff = factories(d07, pools, "fists_feet")
    for name, (view, make) in ff.items():
        t0 = time.time()
        r = results[name]
        v07, v11, vmv = view(d07), view(d11), view(mff)
        r["lobo_11_07"] = lobo(v07, make)
        r["lobo_11_11"] = lobo(v11, make)
        r["cross_07_to_11"] = cross(v07, v11, make)
        r["cross_11_to_07"] = cross(v11, v07, make)
        r["diag_lobo_11_01_movement_fists_feet"] = lobo(vmv, make)
        print(f"{name}: lobo07 {r['lobo_11_07']['ba']:.3f} lobo11 {r['lobo_11_11']['ba']:.3f} "
              f"07->11 {r['cross_07_to_11']['train_ref']['ba']:.3f}/{r['cross_07_to_11'].get('calib10', {}).get('ba', float('nan')):.3f} "
              f"mv {r['diag_lobo_11_01_movement_fists_feet']['ba']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    # Right/left real movement: the two 20-trial sessions, train one -> test the other.
    lrf = factories(lr[0], pools, "left_right")
    for name, (view, make) in lrf.items():
        a, b = view(lr[0]), view(lr[1])
        results[name]["diag_11_01_movement_right_left"] = {
            "18-21_to_18-43": cross(a, b, make, calib=0),
            "18-43_to_18-21": cross(b, a, make, calib=0),
        }
    if "fists_feet" in pools:
        results["c7_physionet_pretrain"]["diag_physionet_only"] = {
            "on_11_07": physionet_only(*pools["fists_feet"], view_primary(d07)),
            "on_11_11": physionet_only(*pools["fists_feet"], view_primary(d11)),
        }
    return {
        "self_check": check,
        "sessions": {
            s["name"]: {"note": SESSION_NOTES[s["name"]], "trials": int(len(s["y"])), "blocks": int(len(np.unique(s["block"]))),
                        "artifact_trials": s["artifact_trials"], "cue_labels": s["cue_labels"]}
            for s in (d07, d11, mff, *lr)
        },
        "physionet_pools": pool_info,
        "candidates": results,
        "seconds": round(time.time() - started),
    }


# ---------------------------------------------------------------------------
# Output


def write(update: dict) -> dict:
    current = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    current.update(update)
    current.update(
        {
            "participant_id": "S01",
            "label": "wp3_offline_candidate_study",
            "headline": False,
            "note": (
                "Development data only. No number here is a headline, no lock was created or replaced, "
                "and no held-out day chose a model. These scores shortlist pipelines for new recordings. "
                "With 80 trials one balanced accuracy has a standard error of about 0.055, so a gap under "
                "about 0.10 between two candidates is not evidence. 2026-11-11_09-48-20 included slight "
                "real movement on purpose."
            ),
            "scoring": {
                "lobo": "leave-one-block-out within a day; held-out block uses the training blocks' alignment reference",
                "train_ref": "train one day, test the other with the training day's alignment (what the saved lock does)",
                "calib10": "test-day reference from its first 10 trials (labels unused), the other 70 scored; deployable",
                "own_ref": "test-day reference from all its trials (labels unused); transductive",
                "se": "standard error of balanced accuracy from the two class recalls",
            },
            "updated": datetime.now().isoformat(timespec="seconds"),
        }
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def table(doc: dict) -> str:
    rows = ["| Candidate | LOBO 11/07 | LOBO 11/11 | 07→11 train ref | 07→11 calib10 | 11→07 calib10 | Movement LOBO 11/01 |",
            "|---|---|---|---|---|---|---|"]
    fmt = lambda r: "–" if not r else f"{r['ba']:.3f} ± {r['se']:.3f}"  # noqa: E731
    for name, r in doc.get("part_a", {}).get("candidates", {}).items():
        if "lobo_11_07" not in r:
            continue
        rows.append(
            f"| {name} | {fmt(r['lobo_11_07'])} | {fmt(r['lobo_11_11'])} | {fmt(r['cross_07_to_11']['train_ref'])} | "
            f"{fmt(r['cross_07_to_11'].get('calib10'))} | {fmt(r['cross_11_to_07'].get('calib10'))} | "
            f"{fmt(r['diag_lobo_11_01_movement_fists_feet'])} |"
        )
    return "\n".join(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("a", "b", "table"), required=True)
    parser.add_argument("--physionet-lr", type=Path, default=None,
                        help="Folder holding PhysioNet runs 4/8/12 (S001/S001R04.edf ...). Not downloaded here.")
    parser.add_argument("--cache", type=Path, default=None, help="Folder for cached PhysioNet epochs (outside the repo).")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    if args.part == "a":
        doc = write({"part_a": part_a(args.cache, args.physionet_lr)})
        print(table(doc))
    elif args.part == "b":
        from scripts.analysis.physionet_pair_check import run

        if args.physionet_lr is None:
            parser.error("--part b needs --physionet-lr")
        write({"physionet_check": run(PHYSIONET_FF, args.physionet_lr, args.cache)})
    else:
        print(table(json.loads(OUT.read_text(encoding="utf-8"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
