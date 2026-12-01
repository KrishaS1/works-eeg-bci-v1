"""Offline test of the "block 1 is still settling" idea for hand_arithmetic. Read-only.

Sibling of ``hand_arithmetic_calibration``; reuses its helpers. Epochs come from temporary
copies (``imagery_candidates.load_session``); nothing under data/ or models/ is written.

Train on one hand_arithmetic train day, test on the other (both directions). Every cell is
scored on blocks 3-6 of the test day only (80 trials), so columns are comparable.

- A: train on all six blocks (own reference); test aligned on test block 1, labels unused.
- B: train on blocks 2-6 (aligned on those blocks only); test uses the training reference.
- C: as B; test aligned on test block 2, labels unused.
- D: as B; test aligned on block 2, decision line moved to the midpoint of the two class means
  of logit P(SUBTRACT) on block 2 (labelled).
- E: as B; refit on train blocks 2-6 plus labelled test block 2 (block 2's reference).
- F: as B; test aligned on all of its blocks 2-6 (transductive upper bound).
- G: as F but trained on all six blocks (isolates dropping block 1 from training).

The tuned tangent SVM is repeated over 5 tuning seeds (mean and range); the others are
deterministic. Recall 0 = RIGHT HAND, recall 1 = SUBTRACT.

    python -m scripts.analysis.hand_arithmetic_settled
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.analysis import hand_arithmetic_calibration as hc
from scripts.analysis import imagery_candidates as ic
from scripts.preprocessing.euclidean_alignment import apply_alignment, reference_matrix

REPO = hc.REPO
OUT = REPO / "results" / "openbci" / "S01" / "hand_arithmetic_settled_check.json"
CELLS = ("A", "B", "C", "D", "E", "F", "G")
SEEDS = (1, 2, 3, 4, 5)
SCORED = (3, 4, 5, 6)


def _fit(name: str, X, y, seed: int):
    hc.SEED = seed
    return hc._fit(name, X, y)


def score(train: dict, test: dict, name: str, seed: int) -> dict:
    blk = test["block"]
    tr6, tr26 = np.ones(len(train["y"]), bool), train["block"] >= 2
    b1, b2, b26 = blk == 1, blk == 2, blk >= 2
    scored = np.isin(blk, SCORED)
    y_s, Xs = test["y"][scored], test["X"][scored]
    out = {}

    def ba(pred):
        return ic.ba_se(y_s, pred)

    def pred_with(model, ref, line=0.0):
        return (hc._logit(model, apply_alignment(Xs, ref)) > line).astype(int)

    ref6 = reference_matrix(train["X"])
    m6 = _fit(name, apply_alignment(train["X"], ref6), train["y"], seed)
    out["A"] = ba(pred_with(m6, reference_matrix(test["X"][b1])))

    ref26 = reference_matrix(train["X"][tr26])
    X26 = apply_alignment(train["X"][tr26], ref26)
    m26 = _fit(name, X26, train["y"][tr26], seed)
    out["B"] = ba(pred_with(m26, ref26))

    ref_b2 = reference_matrix(test["X"][b2])
    out["C"] = ba(pred_with(m26, ref_b2))

    sc = hc._logit(m26, apply_alignment(test["X"][b2], ref_b2))
    yb = test["y"][b2]
    line = 0.5 * (sc[yb == 0].mean() + sc[yb == 1].mean())
    out["D"] = ba(pred_with(m26, ref_b2, line))

    refit = _fit(
        name,
        np.concatenate([X26, apply_alignment(test["X"][b2], ref_b2)]),
        np.concatenate([train["y"][tr26], yb]),
        seed,
    )
    out["E"] = ba(pred_with(refit, ref_b2))

    ref_t26 = reference_matrix(test["X"][b26])
    out["F"] = ba(pred_with(m26, ref_t26))
    out["G"] = ba(pred_with(m6, ref_t26))
    return out


def summarise(runs: list[dict]) -> dict:
    """Mean and range over seeds for each cell."""
    res = {}
    for cell in CELLS:
        vals = {k: np.array([r[cell][k] for r in runs], float) for k in ("ba", "recall_0", "recall_1")}
        res[cell] = {
            "ba": round(float(vals["ba"].mean()), 3),
            "ba_min": round(float(vals["ba"].min()), 3),
            "ba_max": round(float(vals["ba"].max()), 3),
            "recall_0": round(float(vals["recall_0"].mean()), 3),
            "recall_1": round(float(vals["recall_1"].mean()), 3),
            "se": round(float(np.mean([r[cell].get("se", np.nan) for r in runs])), 3),
            "n_seeds": len(runs),
        }
    return res


def main() -> int:
    import mne

    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore")
    days = {k: ic.load_session(p) for k, p in hc.DAYS.items()}
    for k, d in days.items():
        counts = np.bincount(d["block"])[1:]
        n = int(np.isin(d["block"], SCORED).sum())
        if n != 80 or len(counts) != 6:
            raise RuntimeError(f"{k}: expected 6 blocks and 80 trials in blocks 3-6, got {counts.tolist()}.")
    results = {}
    for a, b in (("11-14", "11-15"), ("11-15", "11-14")):
        d = f"{a}->{b}"
        results[d] = {}
        for name in hc.CLASSIFIERS:
            seeds = SEEDS if name == "tangent_svm" else (1,)
            runs = [score(days[a], days[b], name, s) for s in seeds]
            results[d][name] = summarise(runs)
            print(d, name, "done", flush=True)
    doc = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Development data only. Train on one hand_arithmetic day, test on the other; every cell is "
            "balanced accuracy on test blocks 3-6 (80 trials, SE about 0.055). tangent_svm is the mean and "
            "range over 5 tuning seeds. recall_0 = RIGHT HAND, recall_1 = SUBTRACT. F and G are transductive."
        ),
        "cells": {
            "A": "train all 6 blocks; unlabelled alignment from test block 1",
            "B": "train blocks 2-6; training-day reference",
            "C": "train blocks 2-6; unlabelled alignment from test block 2",
            "D": "train blocks 2-6; test block 2 labelled, decision line moved",
            "E": "train blocks 2-6; test block 2 labelled, refit",
            "F": "train blocks 2-6; test aligned on its blocks 2-6",
            "G": "train all 6 blocks; test aligned on its blocks 2-6",
        },
        "sessions": {k: p.name for k, p in hc.DAYS.items()},
        "results": results,
    }
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"{'direction':<13}{'classifier':<13}" + "".join(f"{c:>13}" for c in CELLS))
    for d, by in results.items():
        for name, cells in by.items():
            print(f"{d:<13}{name:<13}" + "".join(f"{cells[c]['ba']:>6.2f}" + f"({cells[c]['recall_0']:.2f}/{cells[c]['recall_1']:.2f})"[:7].rjust(7) for c in CELLS))
    print(f"Wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
