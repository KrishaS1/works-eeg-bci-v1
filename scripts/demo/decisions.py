"""One cued decision, then at most one action.

Unsure is an abstention, not a third class. A second close without a new
window cannot fire again.

Scan mode (the eyes task) only trusts the select side: a confident FISTS slot
reading selects, and every other window moves the highlight on. A wrong move
costs one more pass through the list; a select still needs the threshold.
"""

from __future__ import annotations


class DecisionError(RuntimeError):
    """The menu was asked to open two windows at once."""


class MenuSession:
    def __init__(self, items: list[dict], threshold: float, cooldown_s: float, scan: bool = False):
        if len(items) < 1:
            raise DecisionError("The menu needs at least one item.")
        self.items = [dict(item) for item in items]
        self.threshold = float(threshold)
        self.cooldown_s = float(cooldown_s)
        self.scan = bool(scan)
        self.index = 0
        self.phase = "idle"
        self.cooldown_until = 0.0

    @property
    def current(self) -> dict:
        return self.items[self.index]

    def open_window(self, now: float) -> bool:
        if self.phase == "open":
            raise DecisionError("A decision window is already open.")
        if now < self.cooldown_until:
            return False
        self.phase = "open"
        return True

    def close_window(self, label: str, confidence: float, now: float) -> dict:
        item = self.current
        if self.phase != "open":
            return self._result("none", "no_open_window", item, "", label)
        self.phase = "idle"
        confident = float(confidence) >= self.threshold
        if self.scan and not (confident and label == "FISTS"):
            self.index = (self.index + 1) % len(self.items)
            self.cooldown_until = now + self.cooldown_s
            return self._result("next", "scan_advance", self.current, "", label)
        if not confident:
            return self._result("not_sure", "abstain", item, "", label)
        if label == "FEET":
            self.index = (self.index + 1) % len(self.items)
            self.cooldown_until = now + self.cooldown_s
            return self._result("next", "accepted", self.current, "", label)
        if label == "FISTS":
            self.cooldown_until = now + self.cooldown_s
            return self._result("select", "accepted", item, str(item.get("spoken") or ""), label)
        return self._result("none", "unknown_label", item, "", label)

    def _result(self, action: str, reason: str, item: dict, spoken: str, read_as: str) -> dict:
        return {
            "action": action,
            "reason": reason,
            "item": item.get("label", ""),
            "spoken": spoken,
            "moved": action == "next",
            "read_as": read_as,
        }
