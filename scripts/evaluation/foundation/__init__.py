"""Offline foundation-model adapter. It does not download weights."""

from scripts.evaluation.foundation.adapter import FoundationError, adapter_status, assert_compatible

__all__ = ["FoundationError", "adapter_status", "assert_compatible"]
