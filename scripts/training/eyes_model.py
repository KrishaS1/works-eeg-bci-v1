"""The eyes task: eyes closed versus eyes open.

This is the fail-safe switch, not motor imagery. Every candidate reads the same
primary epoch as the imagery models (epoch_trials, 7-30 Hz, 128 Hz, -0.5 to
4.0 s) after Euclidean alignment (notebook 11 D1), so training and the demo
share one epoch function and one alignment step.

Candidates, compared by repeated cross-validation on the training session only:
- tangent_svm, csp_lda, mdm: the write-up pipelines on all eight channels.
- eyes_alpha: log 8-13 Hz power at O1 and O2 from 1.0 to 4.0 s, then logistic
  regression. Alpha needs about half a second to rise after the eyes close.
The highest mean wins. Within TIE_TOLERANCE the earlier name in
EYES_CANDIDATES wins, so the write-up model is preferred on a tie.

Across days the gain from alignment needs that day's own reference, so the lock
asks for a per-session realignment (scripts.demo.realign). Labels are never
used to align.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.common.config import MONTAGE
from scripts.preprocessing.epoch_trials import PRIMARY_TMIN, RESAMPLE_HZ
from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix
from scripts.training.models import (
    CLASS_NAMES,
    SubjectDecoder,
    TrainingError,
    _folds,
    align_train_days,
    build_pipeline,
    choose_threshold,
    coverage_curve,
    out_of_fold_proba,
    tune_tangent_svm,
)

EYES_MODEL = "eyes_alpha"
EYES_CANDIDATES = ("tangent_svm", "csp_lda", "mdm", EYES_MODEL)
CV_REPEATS = 5
TIE_TOLERANCE = 0.005
ALPHA_BAND = (8.0, 13.0)
FEATURE_WINDOW_S = (1.0, 4.0)
FEATURE_CHANNELS = ("O1", "O2")


def alpha_features(windows: np.ndarray, sfreq: float = RESAMPLE_HZ) -> np.ndarray:
    """(n, channels, times) or (channels, times) primary epochs -> (n, 2) log alpha power."""
    array = np.asarray(windows, dtype=np.float64)
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3:
        raise TrainingError("The eyes decoder expected epochs shaped (channels, times).")
    start = int(round((FEATURE_WINDOW_S[0] - PRIMARY_TMIN) * sfreq))
    stop = int(round((FEATURE_WINDOW_S[1] - PRIMARY_TMIN) * sfreq)) + 1
    if array.shape[2] < stop:
        raise TrainingError("The epoch is shorter than the 1.0-4.0 s alpha window.")
    rows = [MONTAGE.index(name) for name in FEATURE_CHANNELS]
    segment = array[:, rows, start:stop]
    segment = segment - segment.mean(axis=2, keepdims=True)
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(segment.shape[2]), axis=2)) ** 2
    freqs = np.fft.rfftfreq(segment.shape[2], d=1.0 / sfreq)
    band = (freqs >= ALPHA_BAND[0]) & (freqs <= ALPHA_BAND[1])
    power = spectrum[:, :, band].mean(axis=2)
    return np.log(np.maximum(power, 1e-30))


def build_eyes_pipeline():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))


class EyesDecoder:
    """Same interface as SubjectDecoder. FISTS slot = eyes closed, FEET slot = eyes open."""

    def __init__(self, participant_id: str, pipeline, class_names=CLASS_NAMES, alignment=None):
        self.participant_id = participant_id
        self.model_name = EYES_MODEL
        self.pipeline = pipeline
        self.class_names = tuple(class_names)
        self.alignment = None if alignment is None else np.asarray(alignment, dtype=np.float64)

    def transform(self, windows: np.ndarray) -> np.ndarray:
        array = np.asarray(windows, dtype=np.float64)
        alignment = getattr(self, "alignment", None)
        if alignment is not None:
            array = apply_alignment(array, alignment)
        return alpha_features(array)

    def predict_labels(self, windows: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(self.transform(windows))

    def predict(self, window: np.ndarray):
        proba = np.asarray(self.pipeline.predict_proba(self.transform(window)), dtype=float)[0]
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


def _make(name: str, svm_params: dict):
    if name == EYES_MODEL:
        return build_eyes_pipeline()
    if name == "tangent_svm":
        return build_pipeline(name, svm_C=svm_params["C"], svm_gamma=svm_params["gamma"])
    return build_pipeline(name)


def _inputs(name: str, aligned: np.ndarray) -> np.ndarray:
    return alpha_features(aligned) if name == EYES_MODEL else aligned


def repeated_cv(name: str, aligned: np.ndarray, y: np.ndarray, seed: int, svm_params: dict) -> float:
    """Mean balanced accuracy over CV_REPEATS shuffled stratified folds of the training session."""
    data = _inputs(name, aligned)
    splits = _folds(y, seed).n_splits
    scores = []
    for repeat in range(CV_REPEATS):
        cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed + repeat)
        for train_index, test_index in cv.split(data, y):
            model = _make(name, svm_params).fit(data[train_index], y[train_index])
            scores.append(balanced_accuracy_score(y[test_index], model.predict(data[test_index])))
    return float(np.mean(scores))


def choose_eyes_winner(scores: dict[str, float | None]) -> str:
    fitted = [name for name in EYES_CANDIDATES if scores.get(name) is not None]
    if not fitted:
        raise TrainingError("No eyes candidate could be fitted.")
    best = max(float(scores[name]) for name in fitted)
    return next(name for name in fitted if float(scores[name]) >= best - TIE_TOLERANCE)


def _oof_proba(name: str, aligned: np.ndarray, y: np.ndarray, cv, svm_params: dict) -> np.ndarray:
    if name != EYES_MODEL:
        return out_of_fold_proba(name, aligned, y, cv, svm_C=svm_params["C"], svm_gamma=svm_params["gamma"])
    features = alpha_features(aligned)
    proba = np.zeros((len(y), 2), dtype=float)
    for train_index, test_index in cv.split(features, y):
        pipeline = build_eyes_pipeline().fit(features[train_index], y[train_index])
        raw = np.asarray(pipeline.predict_proba(features[test_index]), dtype=float)
        classes = [int(item) for item in pipeline.classes_]
        proba[test_index] = np.column_stack([raw[:, classes.index(0)], raw[:, classes.index(1)]])
    return proba


def fit_eyes_model(
    X: np.ndarray,
    y: np.ndarray,
    participant_id: str,
    seed: int,
    abstain_default: float = 0.8,
    max_splits: int = 5,
    groups: np.ndarray | None = None,
) -> dict:
    """Align the training session, pick the best candidate by its own CV, fit every candidate."""
    import mne

    mne.set_log_level("ERROR")
    y = np.asarray(y, dtype=int)
    # With groups (several train days) each day is aligned on its own reference.
    aligned, alignment = align_train_days(X, groups)
    cv = _folds(y, seed, max_splits)
    svm_params = {"C": 1.0, "gamma": "scale"}
    try:
        tuned = tune_tangent_svm(aligned, y, seed)
        gamma = tuned["gamma"]
        svm_params = {"C": float(tuned["C"]), "gamma": gamma if isinstance(gamma, str) else float(gamma)}
    except (TypeError, AttributeError, ImportError, KeyboardInterrupt):
        raise
    except Exception:
        pass
    scores: dict[str, float | None] = {}
    failed = []
    for name in EYES_CANDIDATES:
        try:
            scores[name] = repeated_cv(name, aligned, y, seed, svm_params)
        except (TypeError, AttributeError, ImportError, KeyboardInterrupt):
            raise
        except Exception:
            scores[name] = None
            failed.append(name)
    winner = choose_eyes_winner(scores)
    decoders = {}
    for name in EYES_CANDIDATES:
        if scores.get(name) is None:
            continue
        pipeline = _make(name, svm_params).fit(_inputs(name, aligned), y)
        if name == EYES_MODEL:
            decoders[name] = EyesDecoder(participant_id, pipeline, alignment=alignment)
        else:
            decoders[name] = SubjectDecoder(participant_id, name, pipeline, alignment=alignment)
    curve = coverage_curve(y, _oof_proba(winner, aligned, y, cv, svm_params))
    threshold = choose_threshold(curve, default=abstain_default)
    return {
        "scores": scores,
        "failed": failed,
        "winner": winner,
        "svm_params": svm_params,
        "alignment": "euclidean" if groups is None else "euclidean_per_train_day",
        "realign_per_session": True,
        "pipeline_name": "eyes_ea_best_of_" + "_".join(EYES_CANDIDATES),
        "decoders": decoders,
        "coverage_curve": curve,
        **threshold,
    }
