"""Key-path helpers for the ``hermes config`` key validator, split out of :mod:`hermes_cli.config`
(code-health size ratchet): the closest-name suggestion and the ``platform_hints`` path shape."""

from __future__ import annotations

import difflib
from typing import Optional

_PLATFORM_HINT_MODES = frozenset({"append", "replace"})


def _suggest_closest_key(key: str, candidates: set[str], cutoff: float = 0.6) -> Optional[str]:
    """Closest candidate key name for a typo'd ``key``, or None."""
    return next(iter(difflib.get_close_matches(key, sorted(candidates), n=1, cutoff=cutoff)), None)


def _validate_platform_hints_key(segments: list[str]) -> tuple[bool, Optional[str]]:
    """``platform_hints[.<platform>[.append|.replace]]``: the platform name is user-chosen and its override is a
    string or an append/replace mapping (agent/system_prompt.py reads nothing else), so an empty segment, a
    deeper path or another leaf is refused; a near-miss leaf gets the fully qualified suggestion (a dot inside
    the platform name re-escaped)."""
    if not all(segments) or len(segments) > 3:
        return False, None
    if len(segments) <= 2 or segments[2] in _PLATFORM_HINT_MODES:
        return True, None
    sibling = _suggest_closest_key(segments[2], set(_PLATFORM_HINT_MODES))
    if sibling is None:
        return False, None
    prefix = ".".join(seg.replace(".", r"\.") for seg in segments[:2])
    return False, f"{prefix}.{sibling}"
