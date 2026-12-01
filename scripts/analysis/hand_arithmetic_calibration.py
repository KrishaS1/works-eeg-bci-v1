"""Offline check for hand_arithmetic: does a short labelled calibration block, or a
different classifier, fix the day-to-day one-class bias? Read-only.

Data: the two hand_arithmetic train days (11/14, 11/15). Both are development data
here; nothing is a headline, no lock is created or replaced, and no held-out day is
read. Each folder is epoched from a temporary copy (``imagery_candidates.load_session``),
so ``events.csv`` under data/ is not rewritten.

Train on one whole day, test on the other. On the test day, block 1 (10 RIGHT HAND +
10 SUBTRACT, the first 20 trials) is the calibration block and only blocks 2-6 (100
trials) are scored, in every method, so all methods score the same trials.

Methods, fixed before any score was seen:
- ``train_ref``: the training day's alignment (what the lock does with no realign).
- ``block1_unlabelled``: re-centre on block 1, labels unused (what ``realign`` does).
- ``block1_labelled_shift``: re-centre on block 1, then move the decision line to the
  midpoint of the two class means of logit P(SUBTRACT) on block 1. The model is not refit.
- ``block1_labelled_refit``: refit on the training day (own reference) plus block 1
  (block 1's reference), then score blocks 2-6 with block 1's reference.
- ``own_ref_all``: re-centre on every test-day trial, labels unused. Transductive,
  shown only as a ceiling; not deployable.

Classifiers, all on the same aligned -0.5-4.0 s epoch:
- ``tangent_svm``: the locked c1 pipeline (tuned RBF SVM, calibrated).
- ``tangent_lda``: same tangent space, shrinkage LDA (linear).
- ``csp_lda``, ``mdm``: the other two saved write-up pipelines.

    python -m scripts.analysis.hand_arithmetic_calibration
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.analysis import imagery_candidates as ic
from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix

REPO = Path(__file__).resolve().parents[2]
SESSIONS = REPO / "data" / "openbci" / "sessions" / "S01"
OUT = REPO / "results" / "openbci" / "S01" / "hand_arithmetic_calibration_check.json"
DAYS = {
    "11-14": SESSIONS / "2026-11-14_13-15-10_right_sub_train1",
    "11-15": SESSIONS / "2026-11-15_11-20-52_righ_sub_train2",
}
CALIB_BLOCK = 1
CLASSIFIERS = ("tangent_svm", "tangent_lda", "csp_lda", "mdm")
METHODS = ("train_ref", "block1_unlabelled", "block1_labelled_shift", "block1_labelled_refit", "own_ref_all")
SEED = 1


def _fit(name: str, X: np.ndarray, y: np.ndarray):
    """Fit one classifier on already aligned trials."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.pipeline import make_pipeline

    from scripts.training.models import build_pipeline, tune_tangent_svm

    if name == "tangent_svm":
        params = tune_tangent_svm(X, y, SEED)
        return build_pipeline("tangent_svm", svm_C=params["C"], svm_gamma=params["gamma"]).fit(X, y)
    if name == "tangent_lda":
        return make_pipeline(Covariances(estimator="lwf"), TangentSpace(metric="riemann"), ic._lda()).fit(X, y)
    return build_pipeline(name).fit(X, y)


def _logit(model, X: np.ndarray) -> np.ndarray:
    """logit P(code 1 = SUBTRACT)."""
    proba = np.asarray(model.predict_proba(X), dtype=float)
    p = proba[:, list(model.classes_).index(1)]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def score_direction(train: dict, test: dict, name: str) -> dict:
    calib = test["block"] == CALIB_BLOCK
    rest = ~calib
    y_rest = test["y"][rest]
    ref_train = reference_matrix(train["X"])
    train_aligned = apply_alignment(train["X"], ref_train)
    model = _fit(name, train_aligned, train["y"])
    ref_block1 = reference_matrix(test["X"][calib])
    out = {}

    pred = (_logit(model, apply_alignment(test["X"][rest], ref_train)) > 0).astype(int)
    out["train_ref"] = ic.ba_se(y_rest, pred)

    rest_b1 = apply_alignment(test["X"][rest], ref_block1)
    calib_b1 = apply_alignment(test["X"][calib], ref_block1)
    out["block1_unlabelled"] = ic.ba_se(y_rest, (_logit(model, rest_b1) > 0).astype(int))

    calib_scores = _logit(model, calib_b1)
    y_calib = test["y"][calib]
    line = 0.5 * (calib_scores[y_calib == 0].mean() + calib_scores[y_calib == 1].mean())
    out["block1_labelled_shift"] = ic.ba_se(y_rest, (_logit(model, rest_b1) > line).astype(int))
    out["block1_labelled_shift"]["line"] = round(float(line), 3)

    refit = _fit(name, np.concatenate([train_aligned, calib_b1]), np.concatenate([train["y"], y_calib]))
    out["block1_labelled_refit"] = ic.ba_se(y_rest, (_logit(refit, rest_b1) > 0).astype(int))

    ref_all = reference_matrix(test["X"])
    pred = (_logit(model, apply_alignment(test["X"][rest], ref_all)) > 0).astype(int)
    out["own_ref_all"] = ic.ba_se(y_rest, pred)
    return out


def main() -> int:
    import mne

    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore")
    days = {key: ic.load_session(path) for key, path in DAYS.items()}
    for key, day in days.items():
        calib = day["y"][day["block"] == CALIB_BLOCK]
        if len(calib) != 20 or int(calib.sum()) != 10:
            raise RuntimeError(f"{key}: block 1 is not 10 + 10 trials.")
    results = {}
    for a, b in (("11-14", "11-15"), ("11-15", "11-14")):
        direction = f"{a}->{b}"
        results[direction] = {name: score_direction(days[a], days[b], name) for name in CLASSIFIERS}
    doc = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Development data only (the two hand_arithmetic train days). Train on one day, test on the "
            "other; the test day's block 1 (10 + 10) is the calibration block and blocks 2-6 (100 trials) "
            "are scored in every method. recall_0 = RIGHT HAND, recall_1 = SUBTRACT. own_ref_all is "
            "transductive and not deployable."
        ),
        "sessions": {key: path.name for key, path in DAYS.items()},
        "methods": list(METHODS),
        "classifiers": list(CLASSIFIERS),
        "results": results,
    }
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"{'direction':<14}{'classifier':<13}" + "".join(f"{m:>24}" for m in METHODS))
    for direction, by_clf in results.items():
        for name, scores in by_clf.items():
            cells = "".join(
                f"{scores[m]['ba']:>10.2f} ({scores[m]['recall_0']:.2f}/{scores[m]['recall_1']:.2f})" for m in METHODS
            )
            print(f"{direction:<14}{name:<13}{cells}")
    print(f"Wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
