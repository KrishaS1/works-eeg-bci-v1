"""Anonymous participant IDs discovered from session folders."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.common.config import (
    PARTICIPANT_RE,
    PARTICIPANTS_PATH,
    SESSIONS_ROOT,
    normalize_participant_id,
)


def list_participant_ids(sessions_root: Path | None = None) -> list[str]:
    root = sessions_root or SESSIONS_ROOT
    if not root.exists():
        return []
    found = [path.name for path in root.iterdir() if path.is_dir() and PARTICIPANT_RE.fullmatch(path.name)]
    return sorted(found, key=lambda item: int(item[1:]))


def suggest_next_id(existing: list[str] | None = None) -> str:
    ids = list_participant_ids() if existing is None else list(existing)
    used = {int(item[1:]) for item in ids if PARTICIPANT_RE.fullmatch(item)}
    number = 1
    while number in used:
        number += 1
    if number < 100:
        return f"S{number:02d}"
    return f"S{number:03d}"


def list_session_summaries(participant_id: str, sessions_root: Path | None = None) -> list[dict]:
    participant_id = normalize_participant_id(participant_id)
    folder = (sessions_root or SESSIONS_ROOT) / participant_id
    if not folder.exists():
        return []
    rows = []
    for session_dir in sorted(path for path in folder.iterdir() if path.is_dir()):
        meta_path = session_dir / "session_metadata.json"
        if not meta_path.exists():
            rows.append(
                {
                    "folder": session_dir.name,
                    "date": "",
                    "session_role": "",
                    "session_type": "",
                    "status": "incomplete",
                    "purpose": "",
                }
            )
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "folder": session_dir.name,
                "date": str(meta.get("date", "")),
                "session_role": str(meta.get("session_role", "")),
                "session_type": str(meta.get("session_type", "")),
                "status": str(meta.get("status", "")),
                "purpose": str(meta.get("purpose", "")),
            }
        )
    return rows


def remember_participant(participant_id: str, reference_note: str = "") -> None:
    """Optional notes only. The ID list itself is the session folders."""
    participant_id = normalize_participant_id(participant_id)
    PARTICIPANTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    if PARTICIPANTS_PATH.exists():
        payload = json.loads(PARTICIPANTS_PATH.read_text(encoding="utf-8"))
    entry = payload.get(participant_id, {})
    if reference_note:
        entry["reference_note"] = reference_note
    entry.setdefault("id", participant_id)
    payload[participant_id] = entry
    PARTICIPANTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
