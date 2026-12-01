"""CSP+LDA, tangent-space SVM, and MDM. The demo calls predict()."""

from __future__ import annotations

import numpy as np
from mne.decoding import CSP
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix

CLASS_NAMES = ("FISTS", "FEET")
MODEL_NAMES = ("csp_lda", "tangent_svm", "mdm")
# PhysioNet study (notebook 11), subject-independent table. The highest 8-channel result is the
# tuned tangent-space SVM after Euclidean alignment (0.638 balanced accuracy).
SVM_C_GRID = [0.1, 1, 10, 100, 300, 1000]
SVM_GAMMA_GRID = ["scale", "auto", 0.01, 0.1]
WRITEUP_MODEL = "tangent_svm"
# pipeline_name written to lock.json. hand_arithmetic was chosen at Gate 2 with the
# WP3 c1 baseline: the same tuned tangent SVM on the -0.5-4.0 s primary epoch.
# Its decoder file is still tangent_svm.joblib; the name says which study chose it.
PIPELINE_NAMES = {
    "imagery": "writeup_v1_tuned_tangent_svm",
    "hand_arithmetic": "wp3_c1_tuned_tangent_svm_-0.5_4.0s",
}


class TrainingError(RuntimeError):
    """The trainer refused to fit or to change a lock."""


def build_pipeline(name: str, svm_C: float = 1.0, svm_gamma: str | float = "scale"):
    if name == "csp_lda":
        return make_pipeline(
            CSP(n_components=4, reg="ledoit_wolf", log=True),
            LinearDiscriminantAnalysis(),
        )
    if name == "tangent_svm":
        return make_pipeline(
            Covariances(estimator="lwf"),
            TangentSpace(metric="riemann"),
            CalibratedClassifierCV(
                SVC(kernel="rbf", C=svm_C, gamma=svm_gamma, random_state=42),
                ensemble=False,
            ),
        )
    if name == "mdm":
        return make_pipeline(
            Covariances(estimator="lwf"),
            MDM(metric="riemann"),
        )
    raise TrainingError(f"Unknown model {name}.")


def choose_winner(scores: dict, failed: set[str]) -> str:
    """Tie, or a higher CSP score, locks CSP+LDA. MDM is the fallback."""
    available = [name for name in ("csp_lda", "tangent_svm") if name not in failed and scores.get(name) is not None]
    if not available:
        if "mdm" not in failed and scores.get("mdm") is not None:
            return "mdm"
        raise TrainingError("CSP+LDA, tangent-space SVM, and MDM all failed to fit.")
    if len(available) == 1:
        return available[0]
    if float(scores["tangent_svm"]) > float(scores["csp_lda"]):
        return "tangent_svm"
    return "csp_lda"


class SubjectDecoder:
    """predict(window) -> label, confidence, probabilities.

    `window` is one primary epoch in volts, shape (channels, times).
    """

    def __init__(self, participant_id: str, model_name: str, pipeline, class_names=CLASS_NAMES, alignment=None):
        self.participant_id = participant_id
        self.model_name = model_name
        self.pipeline = pipeline
        self.class_names = tuple(class_names)
        # R^{-1/2} from the calibration session. None on an older saved decoder.
        self.alignment = None if alignment is None else np.asarray(alignment, dtype=np.float64)

    def transform(self, windows: np.ndarray) -> np.ndarray:
        array = np.asarray(windows, dtype=np.float64)
        alignment = getattr(self, "alignment", None)
        if alignment is not None:
            array = apply_alignment(array, alignment)
        if array.ndim == 2:
            array = array[None, ...]
        return array

    def predict_labels(self, windows: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(self.transform(windows))

    def predict(self, window: np.ndarray):
        array = self.transform(window)
        if array.ndim != 3:
            raise TrainingError("The decoder expected one epoch shaped (channels, times).")
        proba = np.asarray(self.pipeline.predict_proba(array), dtype=float)[0]
        classes = [int(item) for item in self.pipeline.classes_]
        ordered = np.array([proba[classes.index(index)] for index in range(len(self.class_names))])
        best = int(np.argmax(ordered))
        probabilities = {name: float(value) for name, value in zip(self.class_names, ordered)}
        return self.class_names[best], float(ordered[best]), probabilities

    def predict_microvolts(self, continuous_uv: np.ndarray, sfreq: float, cue_sample: int):
        from scripts.preprocessing.epoch_trials import analysis_copy, epochs_at_cue, map_index

        uv = np.asarray(continuous_uv, dtype=np.float64)
        analysis = analysis_copy(uv, sfreq)
        cue_out = map_index(int(cue_sample), uv.shape[1], analysis.shape[1])
        primary, _control = epochs_at_cue(analysis, cue_out)
        return self.predict(primary)


def _folds(y: np.ndarray, seed: int, max_splits: int = 5) -> StratifiedKFold:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        raise TrainingError("Both FISTS and FEET are required to lock a model.")
    smallest = int(np.min(np.bincount(y.astype(int))))
    if smallest < 2:
        raise TrainingError("Need at least two trials in each class to lock a model.")
    return StratifiedKFold(n_splits=min(max_splits, smallest), shuffle=True, random_state=seed)


def cross_validated_scores(X: np.ndarray, y: np.ndarray, seed: int, max_splits: int = 5) -> tuple[dict, set[str], object]:
    """Inner CV on the training epochs only. Session 2 is not an argument."""
    y = np.asarray(y, dtype=int)
    cv = _folds(y, seed, max_splits)
    scores: dict[str, float | None] = {}
    failed: set[str] = set()
    for name in MODEL_NAMES:
        fold_scores = []
        try:
            for train_index, test_index in cv.split(X, y):
                pipeline = build_pipeline(name)
                pipeline.fit(X[train_index], y[train_index])
                predicted = pipeline.predict(X[test_index])
                fold_scores.append(balanced_accuracy_score(y[test_index], predicted))
        except (TypeError, AttributeError, ImportError, KeyboardInterrupt):
            raise
        except Exception:
            failed.add(name)
            scores[name] = None
            continue
        scores[name] = float(np.mean(fold_scores))
    return scores, failed, cv


def tune_tangent_svm(X: np.ndarray, y: np.ndarray, seed: int) -> dict:
    """Inner search from the writeup: C and gamma, scored by balanced accuracy."""
    y = np.asarray(y, dtype=int)
    smallest = int(np.min(np.bincount(y)))
    splits = min(3, smallest)
    if splits < 2:
        return {"C": 1.0, "gamma": "scale"}
    search = GridSearchCV(
        make_pipeline(
            Covariances(estimator="lwf"),
            TangentSpace(metric="riemann"),
            SVC(kernel="rbf", random_state=42),
        ),
        {"svc__C": SVM_C_GRID, "svc__gamma": SVM_GAMMA_GRID},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed),
        n_jobs=1,
        refit=False,
    )
    search.fit(X, y)
    return {"C": search.best_params_["svc__C"], "gamma": search.best_params_["svc__gamma"]}


def out_of_fold_proba(name: str, X: np.ndarray, y: np.ndarray, cv, svm_C: float = 1.0, svm_gamma: str | float = "scale") -> np.ndarray:
    y = np.asarray(y, dtype=int)
    proba = np.zeros((len(y), 2), dtype=float)
    for train_index, test_index in cv.split(X, y):
        pipeline = build_pipeline(name, svm_C=svm_C, svm_gamma=svm_gamma)
        pipeline.fit(X[train_index], y[train_index])
        raw = np.asarray(pipeline.predict_proba(X[test_index]), dtype=float)
        classes = [int(item) for item in pipeline.classes_]
        ordered = np.column_stack([raw[:, classes.index(0)], raw[:, classes.index(1)]])
        proba[test_index] = ordered
    return proba


def coverage_curve(y: np.ndarray, proba: np.ndarray) -> list[dict]:
    y = np.asarray(y, dtype=int)
    confidence = proba.max(axis=1)
    predicted = proba.argmax(axis=1)
    rows = []
    for step in range(10, 20):
        threshold = round(step / 20.0, 2)
        accepted = confidence >= threshold - 1e-12
        n_accepted = int(accepted.sum())
        row = {
            "threshold": threshold,
            "coverage": float(n_accepted / len(y)) if len(y) else 0.0,
            "n_accepted": n_accepted,
            "balanced_accuracy": None,
        }
        if n_accepted >= 2 and len(set(y[accepted].tolist())) == 2:
            row["balanced_accuracy"] = float(balanced_accuracy_score(y[accepted], predicted[accepted]))
        rows.append(row)
    return rows


def choose_threshold(curve: list[dict], default: float = 0.8) -> dict:
    """Pick a coverage-curve point, or abstain aggressively when the curve is thin."""
    usable = [
        row
        for row in curve
        if row["balanced_accuracy"] is not None and row["coverage"] >= 0.30 and row["n_accepted"] >= 10
    ]
    if not usable:
        return {"threshold": float(default), "threshold_source": "default_aggressive"}
    usable.sort(key=lambda row: (row["balanced_accuracy"], row["threshold"]))
    best = usable[-1]
    return {"threshold": float(best["threshold"]), "threshold_source": "train_oof_coverage"}


def align_train_days(X: np.ndarray, groups: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Aligned training trials and the matrix saved on the decoder.

    Without ``groups`` every trial is one session: one reference, as before. With
    ``groups`` (one integer per trial, higher = later train day) each day is aligned
    on its own reference before pooling, and the saved matrix is the latest day's,
    the demo's fallback when no same-day realignment exists. Labels are not used.
    """
    X = np.asarray(X, dtype=np.float64)
    if groups is None:
        alignment = reference_matrix(X)
        return apply_alignment(X, alignment), alignment
    groups = np.asarray(groups)
    if groups.shape != (X.shape[0],):
        raise TrainingError("Train-day groups need one id per trial.")
    aligned = np.empty_like(X)
    alignment = None
    for day in sorted(np.unique(groups).tolist()):
        index = np.flatnonzero(groups == day)
        alignment = reference_matrix(X[index])
        aligned[index] = apply_alignment(X[index], alignment)
    return aligned, alignment


def fit_models(
    X: np.ndarray,
    y: np.ndarray,
    participant_id: str,
    seed: int,
    abstain_default: float = 0.8,
    max_splits: int = 5,
    groups: np.ndarray | None = None,
    pipeline_name: str = PIPELINE_NAMES["imagery"],
) -> dict:
    import mne

    mne.set_log_level("ERROR")
    aligned, alignment = align_train_days(X, groups)
    scores, failed, cv = cross_validated_scores(aligned, y, seed, max_splits)
    svm_params = {"C": 1.0, "gamma": "scale"}
    try:
        svm_params = tune_tangent_svm(aligned, y, seed)
        gamma = svm_params["gamma"]
        svm_params = {
            "C": float(svm_params["C"]),
            "gamma": gamma if isinstance(gamma, str) else float(gamma),
        }
    except (TypeError, AttributeError, ImportError, KeyboardInterrupt):
        raise
    except Exception:
        failed.add(WRITEUP_MODEL)
    winner = WRITEUP_MODEL if WRITEUP_MODEL not in failed else choose_winner(scores, failed)
    saved = {}
    for name in MODEL_NAMES:
        if name in failed and name != winner:
            continue
        if name == WRITEUP_MODEL and name not in failed:
            pipeline = build_pipeline(name, svm_C=svm_params["C"], svm_gamma=svm_params["gamma"])
        elif name in failed:
            continue
        else:
            pipeline = build_pipeline(name)
        pipeline.fit(aligned, y)
        saved[name] = SubjectDecoder(participant_id, name, pipeline, alignment=alignment)
    curve = []
    threshold = {"threshold": float(abstain_default), "threshold_source": "default_aggressive"}
    if winner in saved:
        try:
            params = svm_params if winner == WRITEUP_MODEL else {"C": 1.0, "gamma": "scale"}
            curve = coverage_curve(
                y,
                out_of_fold_proba(winner, aligned, y, cv, svm_C=params["C"], svm_gamma=params["gamma"]),
            )
            threshold = choose_threshold(curve, default=abstain_default)
        except (TypeError, AttributeError, ImportError, KeyboardInterrupt):
            raise
        except Exception:
            curve = []
    return {
        "scores": scores,
        "failed": sorted(failed),
        "winner": winner,
        "svm_params": svm_params,
        "alignment": "euclidean" if groups is None else "euclidean_per_train_day",
        "pipeline_name": pipeline_name,
        "decoders": saved,
        "coverage_curve": curve,
        **threshold,
    }


def first_n_per_class(y: np.ndarray, n_per_class: int) -> np.ndarray | None:
    """Time order: the earliest n trials of each class. None when either class is short."""
    y = np.asarray(y, dtype=int)
    chosen = []
    for code in (0, 1):
        hits = np.flatnonzero(y == code)[:n_per_class]
        if len(hits) < n_per_class:
            return None
        chosen.extend(int(item) for item in hits)
    return np.asarray(sorted(chosen), dtype=int)
