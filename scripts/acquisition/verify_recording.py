"""Print every nonzero marker in a saved BrainFlow file.

Usage, from the repo root:
    python -m scripts.acquisition.verify_recording data/openbci/sessions/S01/<stamp>
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def nonzero_markers(directory: Path) -> list[tuple[int, float]]:
    meta = json.loads((directory / "session_metadata.json").read_text(encoding="utf-8"))
    from brainflow.data_filter import DataFilter

    data = DataFilter.read_file(str(directory / "raw_brainflow.csv"))
    marker_row = int(meta["marker_row"])
    marker = data[marker_row]
    return [(index, float(value)) for index, value in enumerate(marker) if abs(float(value)) >= 0.1]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("Give the session folder path.")
        return 2
    directory = Path(args[0])
    hits = nonzero_markers(directory)
    if not hits:
        print("No nonzero markers.")
        return 1
    counts = Counter(int(round(value)) for _index, value in hits)
    for index, value in hits:
        print(f"{index}\t{value:.3f}")
    print("counts", dict(sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
