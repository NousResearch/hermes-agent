"""Case-insensitive HTTP header merging, shared by primary, auxiliary and async client builders.

Stdlib-only on purpose: importing it must never load the OpenAI SDK (``aux_probe_mode`` relies on that).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


# Header names the OpenAI and Anthropic SDKs set themselves, in their spelling. The SDKs merge a client's
# ``default_headers`` over their own with a case-sensitive dict, so another spelling would send both.
_SDK_HEADER_NAMES = {name.lower(): name for name in (
    "Authorization", "X-Api-Key", "User-Agent", "Accept", "Content-Type", "anthropic-version",
    "OpenAI-Organization", "OpenAI-Project", "X-Stainless-Lang", "X-Stainless-Package-Version", "X-Stainless-OS",
    "X-Stainless-Arch", "X-Stainless-Runtime", "X-Stainless-Runtime-Version", "X-Stainless-Async",
)}


def merge_headers_ci(*layers: Mapping[str, Any] | None) -> dict[str, str]:
    """Merge header mappings case-insensitively so later overrides replace earlier keys without duplicates.

    An SDK-owned name comes out in the SDK's spelling (``_SDK_HEADER_NAMES``), so a configured
    ``user-agent`` or ``authorization`` replaces the SDK's own value instead of going out beside it."""
    merged: dict[str, str] = {}
    for layer in layers:
        if not isinstance(layer, Mapping):
            continue
        for key, value in layer.items():
            if value is None:
                continue
            key_lower = str(key).lower()
            key_str = _SDK_HEADER_NAMES.get(key_lower, str(key))
            merged = {ek: ev for ek, ev in merged.items() if ek.lower() != key_lower}
            merged[key_str] = str(value)
    return merged
