"""Does refitting the cap on the SAME day also break a hand_arithmetic model? Read-only.

Sibling of ``hand_arithmetic_settled``; reuses its helpers (temporary-copy epoching via
``imagery_candidates.load_session``; nothing under data/ or models/ is written). The 11/14
10:00 pilot is saved as task imagery / trainable_task false; it is read here only.

Test set in every row: all 40 trials of the pilot. Rows:
1. train 11/14 13:15 (cap refitted, same day), training-day reference
2. same, pilot aligned on all its own trials (transductive)
3. train 11/15 (other day), training-day reference
4. same, pilot aligned on all its own trials
5. leave-one-block-out inside the pilot (2 blocks, aligned on the training block)
Classifiers: tuned tangent SVM (5 tuning seeds) and tangent + LDA.

    python -m scripts.analysis.hand_arithmetic_refit
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime

import numpy as np

from scripts.analysis import hand_arithmetic_calibration as hc
from scripts.analysis import imagery_candidates as ic
from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix

REPO = hc.REPO
OUT = REPO / "results" / "openbci" / "S01" / "hand_arithmetic_refit_check.json"
PILOT = hc.SESSIONS / "2026-11-14_10-00-37_right_subtraction"
SEEDS = (1, 2, 3, 4, 5)
ROWS = {
    "1_same_day_train_ref": "train 11/14 13:15, training-day reference",
    "2_same_day_own_ref": "train 11/14 13:15, pilot aligned on its own 40 trials",
    "3_other_day_train_ref": "train 11/15, training-day reference",
    "4_other_day_own_ref": "train 11/15, pilot aligned on its own 40 trials",
    "5_pilot_lobo": "leave one block out inside the pilot (2 blocks)",
}


def _pred(model, X):
    return (hc._logit(model, X) > 0).astype(int)


def rows_for(name: str, seed: int, pilot: dict, d14: dict, d15: dict) -> dict:
    hc.SEED = seed
    out = {}
    own = reference_matrix(pilot["X"])
    for tag, day, key in (("1", d14, "same_day"), ("3", d15, "other_day")):
        ref = reference_matrix(day["X"])
        model = hc._fit(name, apply_alignment(day["X"], ref), day["y"])
        out[f"{tag}_{key}_train_ref"] = ic.ba_se(pilot["y"], _pred(model, apply_alignment(pilot["X"], ref)))
        nxt = "2" if tag == "1" else "4"
        out[f"{nxt}_{key}_own_ref"] = ic.ba_se(pilot["y"], _pred(model, apply_alignment(pilot["X"], own)))
    preds = np.full(len(pilot["y"]), -1)
    for g in np.unique(pilot["block"]):
        te = pilot["block"] == g
        ref = reference_matrix(pilot["X"][~te])
        model = hc._fit(name, apply_alignment(pilot["X"][~te], ref), pilot["y"][~te])
        preds[te] = _pred(model, apply_alignment(pilot["X"][te], ref))
    out["5_pilot_lobo"] = ic.ba_se(pilot["y"], preds)
    return out


def summarise(runs: list[dict]) -> dict:
    res = {}
    for row in ROWS:
        g = lambda k: np.array([r[row][k] for r in runs], float)  # noqa: E731
        res[row] = {
            "ba": round(float(g("ba").mean()), 3),
            "ba_min": round(float(g("ba").min()), 3),
            "ba_max": round(float(g("ba").max()), 3),
            "recall_0": round(float(g("recall_0").mean()), 3),
            "recall_1": round(float(g("recall_1").mean()), 3),
            "se": round(float(g("se").mean()), 3),
            "n_seeds": len(runs),
        }
    return res


def distances(pilot: dict, d14: dict, d15: dict) -> dict:
    """Riemannian distance between covariance means (Ledoit-Wolf per-trial covariances, raw epochs)."""
    from pyriemann.estimation import Covariances
    from pyriemann.utils.distance import distance_riemann
    from pyriemann.utils.mean import mean_covariance

    def cm(day, mask=None):
        X = day["X"] if mask is None else day["X"][mask]
        return mean_covariance(Covariances(estimator="lwf").fit_transform(X), metric="riemann")

    m = {"pilot": cm(pilot), "14": cm(d14), "15": cm(d15)}
    d = lambda a, b: round(float(distance_riemann(m[a], m[b])), 3)  # noqa: E731
    power = lambda X: float(np.mean(np.var(X, axis=2)))  # noqa: E731
    return {
        "pilot_vs_train1_11-14": d("pilot", "14"),
        "pilot_vs_train2_11-15": d("pilot", "15"),
        "train1_vs_train2": d("14", "15"),
        "power_ratio_pilot_over_train1_blocks2-6": round(
            power(pilot["X"]) / power(d14["X"][d14["block"] >= 2]), 3
        ),
        "power_ratio_pilot_over_train2_blocks2-6": round(
            power(pilot["X"]) / power(d15["X"][d15["block"] >= 2]), 3
        ),
    }


def main() -> int:
    import mne

    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore")
    pilot = ic.load_session(PILOT)
    d14, d15 = ic.load_session(hc.DAYS["11-14"]), ic.load_session(hc.DAYS["11-15"])
    if len(pilot["y"]) != 40:
        raise RuntimeError(f"pilot has {len(pilot['y'])} trials, expected 40.")
    results = {}
    for name in ("tangent_svm", "tangent_lda"):
        seeds = SEEDS if name == "tangent_svm" else (1,)
        results[name] = summarise([rows_for(name, s, pilot, d14, d15) for s in seeds])
        print(name, "done", flush=True)
    dist = distances(pilot, d14, d15)
    doc = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Development data only; 40 pilot trials, SE about 0.08. recall_0 = RIGHT HAND, recall_1 = SUBTRACT. "
            "Rows 2 and 4 are transductive. tangent_svm is the mean and range over 5 tuning seeds."
        ),
        "rows": ROWS,
        "sessions": {"pilot": PILOT.name, **{k: p.name for k, p in hc.DAYS.items()}},
        "results": results,
        "distances": dist,
    }
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    for name, rows in results.items():
        for row, c in rows.items():
            print(f"{name:<12}{row:<24}{c['ba']:.2f} [{c['ba_min']:.2f}-{c['ba_max']:.2f}] ({c['recall_0']:.2f}/{c['recall_1']:.2f})")
    print(dist)
    print(f"Wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
