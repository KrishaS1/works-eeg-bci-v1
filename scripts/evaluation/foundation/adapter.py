"""Refuse a foundation checkpoint that does not match this montage.

The only question this adapter is allowed to answer, once a checkpoint exists:
can a pretrained EEG representation reduce the number of personal motor-imagery
trials needed on C3, Cz, C4, P3, Pz, P4, O1, O2? This pass does not download
weights and does not score a zero-trial model.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.common.config import RESULTS_ROOT, channel_names, load_foundation


class FoundationError(RuntimeError):
    """The adapter will not rename, zero-fill, or invent a score."""


def assert_compatible(recording_channels: list[str], model_channels: list[str], missing_policy: str = "error") -> None:
    if missing_policy != "error":
        raise FoundationError("Only missing_policy=error is implemented. Channels are not zero-filled.")
    if not list(model_channels):
        raise FoundationError("Foundation model is not configured. No weights are downloaded.")
    if list(recording_channels) != list(model_channels):
        raise FoundationError(
            "Refusing to rename or zero-fill channels. "
            f"Recording montage is {list(recording_channels)}. "
            f"Checkpoint channels are {list(model_channels)}."
        )


def adapter_status(results_root: Path | None = None) -> dict:
    """Check the yaml contract and write a status file. Never a fake accuracy."""
    cfg = load_foundation()
    status = {"available": False, "in_main_figure": False, "panel": "separate", "reason": ""}
    try:
        assert_compatible(channel_names(), list(cfg.get("model_channels") or []), str(cfg.get("missing_policy") or "error"))
    except FoundationError as exc:
        status["reason"] = str(exc)
    else:
        status["reason"] = "No foundation checkpoint is loaded. This pass does not download weights."
    destination = (results_root or RESULTS_ROOT) / "foundation"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status
