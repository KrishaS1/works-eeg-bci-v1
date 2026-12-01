"""WP3 Part B: which imagery pair and which 8-channel montage public data favours.

Notebook 11 pipeline: Euclidean alignment per subject (unsupervised), Ledoit-Wolf
covariance, Riemannian tangent space, RBF SVM tuned over the write-up grid by
balanced accuracy with an inner GroupKFold(3) over subjects. Outer folds are
subject-independent, 5 folds, and identical for all four cells: subjects common
to both pairs, sorted, fold = rank mod 5. Muscle ICA and the CSP screening step
of notebook 11 are not applied (the Cyton apps do not apply them either), so
numbers are not the write-up's 0.638.

Secondary, closer to a personal decoder: within each subject, leave-one-run-out
over the three runs, tuned SVM, alignment reference from the training runs.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from scripts.analysis.physionet_epochs import CYTON_EIGHT, MOTOR_EIGHT, PAIRS, load_pair, pick

MONTAGES = {"cyton_eight": CYTON_EIGHT, "motor_eight": MOTOR_EIGHT}
N_FOLDS = 5


def _subject_independent(X, y, g, folds) -> dict:
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import SVC

    from scripts.preprocessing.euclidean_alignment import euclidean_align
    from scripts.training.models import SVM_C_GRID, SVM_GAMMA_GRID

    X = euclidean_align(X, groups=g)
    preds = np.full(len(y), -1)
    rows = []
    for k in range(N_FOLDS):
        test = folds == k
        search = GridSearchCV(
            make_pipeline(Covariances(estimator="lwf"), TangentSpace(metric="riemann"), SVC(kernel="rbf")),
            {"svc__C": SVM_C_GRID, "svc__gamma": SVM_GAMMA_GRID},
            scoring="balanced_accuracy",
            cv=GroupKFold(n_splits=3),
            n_jobs=-1,
        )
        search.fit(X[~test], y[~test], groups=g[~test])
        preds[test] = search.predict(X[test])
        rows.append({
            "fold": k,
            "balanced_accuracy": round(float(balanced_accuracy_score(y[test], preds[test])), 4),
            "test_subjects": int(len(np.unique(g[test]))),
            "params": {"C": search.best_params_["svc__C"], "gamma": search.best_params_["svc__gamma"]},
        })
    folds_ba = [r["balanced_accuracy"] for r in rows]
    return {
        "mean": round(float(np.mean(folds_ba)), 4),
        "sd_over_folds": round(float(np.std(folds_ba, ddof=1)), 4),
        "pooled": round(float(balanced_accuracy_score(y, preds)), 4),
        "folds": rows,
    }


def _one_subject(X, y, runs, seed=42) -> float:
    from sklearn.metrics import balanced_accuracy_score

    from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix
    from scripts.training.models import build_pipeline, tune_tangent_svm

    preds = np.full(len(y), -1)
    for run in np.unique(runs):
        test = runs == run
        ref = reference_matrix(X[~test])
        tr = apply_alignment(X[~test], ref)
        params = tune_tangent_svm(tr, y[~test], seed)
        pipe = build_pipeline("tangent_svm", svm_C=params["C"], svm_gamma=params["gamma"]).fit(tr, y[~test])
        preds[test] = pipe.predict(apply_alignment(X[test], ref))
    return float(balanced_accuracy_score(y, preds))


def _within_subject(X, y, g, runs) -> dict:
    import warnings

    from joblib import Parallel, delayed

    def job(s):
        warnings.filterwarnings("ignore")
        m = g == s
        try:
            return int(s), _one_subject(X[m], y[m], runs[m])
        except Exception:  # noqa: BLE001 - a subject that cannot fit is reported, not hidden
            return int(s), None

    out = dict(Parallel(n_jobs=-1)(delayed(job)(s) for s in np.unique(g)))
    vals = np.array([v for v in out.values() if v is not None])
    return {
        "mean": round(float(vals.mean()), 4),
        "se_over_subjects": round(float(vals.std(ddof=1) / np.sqrt(len(vals))), 4),
        "median": round(float(np.median(vals)), 4),
        "share_at_or_above_0p70": round(float(np.mean(vals >= 0.70)), 3),
        "subjects": int(len(vals)),
        "per_subject": {str(k): (None if v is None else round(v, 4)) for k, v in out.items()},
    }


def run(ff_root: Path, lr_root: Path, cache: Path | None) -> dict:
    import mne

    mne.set_log_level("ERROR")
    started = time.time()
    data = {"fists_feet": load_pair(ff_root, "fists_feet", cache=cache), "left_right": load_pair(lr_root, "left_right", cache=cache)}
    subjects = sorted(set(np.unique(data["fists_feet"]["group"])) & set(np.unique(data["left_right"]["group"])))
    fold_of = {s: i % N_FOLDS for i, s in enumerate(subjects)}
    cells = {}
    for pair, d in data.items():
        keep = np.isin(d["group"], subjects)
        g, y, runs = d["group"][keep], d["y"][keep], d["run"][keep]
        folds = np.array([fold_of[s] for s in g])
        for montage, channels in MONTAGES.items():
            X = pick(d, channels)[keep]
            t0 = time.time()
            cell = {
                "pair": pair,
                "classes": list(PAIRS[pair]["names"]),
                "runs": list(PAIRS[pair]["runs"]),
                "channels": list(channels),
                "trials": int(len(y)),
                "subject_independent": _subject_independent(X, y, g, folds),
                "within_subject_leave_one_run_out": _within_subject(X, y, g, runs),
            }
            cells[f"{pair}/{montage}"] = cell
            print(f"{pair}/{montage}: subject-independent {cell['subject_independent']['mean']:.3f} "
                  f"within-subject {cell['within_subject_leave_one_run_out']['mean']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    paired = {}
    for a, b in (("fists_feet/cyton_eight", "left_right/cyton_eight"), ("fists_feet/motor_eight", "left_right/motor_eight"),
                 ("fists_feet/cyton_eight", "fists_feet/motor_eight"), ("left_right/cyton_eight", "left_right/motor_eight")):
        pa = cells[a]["within_subject_leave_one_run_out"]["per_subject"]
        pb = cells[b]["within_subject_leave_one_run_out"]["per_subject"]
        common = [s for s in pa if pa[s] is not None and pb.get(s) is not None]
        diff = np.array([pa[s] - pb[s] for s in common])
        paired[f"{a} minus {b}"] = {
            "mean_difference": round(float(diff.mean()), 4),
            "se": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 4),
            "subjects_a_better": int(np.sum(diff > 0)),
            "subjects_b_better": int(np.sum(diff < 0)),
            "subjects": len(common),
        }
    return {
        "method": __doc__.strip(),
        "subjects": len(subjects),
        "skipped": {pair: [str(s) for s in d["skipped"]] for pair, d in data.items()},
        "fold_rule": "subjects common to both pairs, sorted by id, fold = rank mod 5",
        "data_note": "Runs 6/10/14 from data/MNE-eegbci-data; runs 4/8/12 downloaded from physionet.org on 2026-11-13 into a scratch folder outside the repo.",
        "cells": cells,
        "within_subject_paired_differences": paired,
        "seconds": round(time.time() - started),
    }
