"""Shared leaf helpers for the gateway hosted-room modules.

Each hosted-room module validates identifiers, bounded integers, exact field sets and
canonical JSON with its own error class and pinned error strings; these helpers take the
error class and message templates as parameters so failures stay byte-identical while the
logic lives once. Must stay a leaf: never import a hosted_room* module (import cycle).
"""

from __future__ import annotations

from session_rules.hosted_rooms import (
    IDENTIFIER_RE, bounded_int, canonical_json, clock, compact_json, exact_fields, identifier, text, utf8_len,
)

__all__ = [
    "IDENTIFIER_RE", "bounded_int", "canonical_json", "clock", "compact_json", "exact_fields", "identifier", "text",
    "utf8_len",
]
