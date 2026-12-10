"""Case-insensitive HTTP header merging, shared by primary, auxiliary and async client builders.

Stdlib-only on purpose: importing it must never load the OpenAI SDK (``aux_probe_mode`` relies on that).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def merge_headers_ci(*layers: Mapping[str, Any] | None) -> dict[str, str]:
    """Merge header mappings case-insensitively so later overrides replace earlier keys without duplicates."""
    merged: dict[str, str] = {}
    for layer in layers:
        if not isinstance(layer, Mapping):
            continue
        for key, value in layer.items():
            if value is None:
                continue
            key_str = str(key)
            key_lower = key_str.lower()
            merged = {ek: ev for ek, ev in merged.items() if ek.lower() != key_lower}
            merged[key_str] = str(value)
    return merged
