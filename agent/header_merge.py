"""Case-insensitive HTTP header merging, shared by primary, auxiliary and async client builders.

Stdlib-only on purpose: importing it must never load the OpenAI SDK (``aux_probe_mode`` relies on that).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def merge_headers_ci(*layers: Mapping[str, Any] | None) -> dict[str, str]:
    """Merge header mappings case-insensitively so later overrides replace earlier keys without duplicates.

    Any Authorization spelling comes out as ``Authorization``: the OpenAI SDK merges these headers onto
    its own ``Authorization`` bearer with a case-sensitive dict, so another spelling would send both."""
    merged: dict[str, str] = {}
    for layer in layers:
        if not isinstance(layer, Mapping):
            continue
        for key, value in layer.items():
            if value is None:
                continue
            key_lower = str(key).lower()
            key_str = "Authorization" if key_lower == "authorization" else str(key)
            merged = {ek: ev for ek, ev in merged.items() if ek.lower() != key_lower}
            merged[key_str] = str(value)
    return merged
