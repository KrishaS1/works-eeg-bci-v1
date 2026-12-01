"""Unsupervised Euclidean alignment, notebook 11 section D1.

Per session (one group): the mean of the trial covariances X @ X.T / n_times is
symmetrized, a relative ridge of 1e-6 times the mean eigenvalue is added, and
each trial is left-multiplied by R^{-1/2}. Class labels are not an input. A
train session and a later-day session are aligned separately. Raw files are
not modified.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import fractional_matrix_power

from scripts.preprocessing.epoch_trials import CONTROL_TMIN, PRIMARY_TMIN, RESAMPLE_HZ, control_length

EA_REG = 1e-6


def euclidean_align(trials: np.ndarray, groups: np.ndarray | None = None, reg: float = EA_REG) -> np.ndarray:
    """Return aligned trials shaped (n_trials, channels, times).

    ``groups`` is the notebook 11 subject id per trial. Omit it when every trial
    belongs to the one session being aligned.
    """
    data = np.asarray(trials, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError("Euclidean alignment expects trials shaped (trials, channels, times).")
    n_trials, _n_channels, n_times = data.shape
    if n_trials < 1 or n_times < 1:
        raise ValueError("Euclidean alignment needs at least one trial and one sample.")
    if groups is None:
        return _align_group(data, reg)
    group_ids = np.asarray(groups)
    if group_ids.shape != (n_trials,):
        raise ValueError("Euclidean alignment groups must have one id per trial.")
    aligned = np.empty_like(data)
    for subject in np.unique(group_ids):
        index = np.flatnonzero(group_ids == subject)
        aligned[index] = _align_group(data[index], reg)
    return aligned


def reference_matrix(trials: np.ndarray, reg: float = EA_REG) -> np.ndarray:
    """R to the power -1/2 for one session. Notebook 11 section D1."""
    data = np.asarray(trials, dtype=np.float64)
    if data.ndim != 3 or data.shape[0] < 1 or data.shape[2] < 1:
        raise ValueError("The alignment reference needs trials shaped (trials, channels, times).")
    covariances = np.array([trial @ trial.T / trial.shape[1] for trial in data])
    reference = covariances.mean(axis=0)
    reference = 0.5 * (reference + reference.T)
    scale = float(np.trace(reference) / reference.shape[0])
    reference = reference + float(reg) * scale * np.eye(reference.shape[0])
    return np.real(fractional_matrix_power(reference, -0.5))


def apply_alignment(trials: np.ndarray, inverse_sqrt: np.ndarray) -> np.ndarray:
    """Apply a saved session reference to one epoch or a stack of epochs."""
    data = np.asarray(trials, dtype=np.float64)
    matrix = np.asarray(inverse_sqrt, dtype=np.float64)
    if data.ndim == 2:
        return matrix @ data
    if data.ndim == 3:
        return np.einsum("ij,njt->nit", matrix, data)
    raise ValueError("Alignment expected an epoch or a stack of epochs.")


def _align_group(data: np.ndarray, reg: float) -> np.ndarray:
    """Notebook 11 D1 for one subject or one session."""
    return apply_alignment(data, reference_matrix(data, reg))


def control_window(primary_trials: np.ndarray) -> np.ndarray:
    """Crop aligned primary epochs to 0.5–4.0 s. Alignment itself stays spatial."""
    offset = int(round((CONTROL_TMIN - PRIMARY_TMIN) * RESAMPLE_HZ))
    cropped = np.asarray(primary_trials, dtype=np.float64)[:, :, offset:]
    if cropped.shape[-1] != control_length():
        raise ValueError("The aligned control window length drifted from 0.5–4.0 s.")
    return cropped
