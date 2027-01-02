"""The phrases that confirm a destructive host action, and how a compaction summary quotes one safely."""

from __future__ import annotations

import re
from typing import Any

# Phrases that unlock destructive host actions; case-insensitive substring match so trailing punctuation /
# extra context still matches. Includes i18n variants from the original incident.
_DANGEROUS_CONFIRMATION_PATTERNS: tuple = (
    "confirm forced restart", "confirm forced reboot", "confirm shutdown", "confirm reboot", "confirm power off",
    "yes, delete everything", "confirm wipe", "confirm factory reset",
    "確認強制重開機", "確認強制重開", "確認重啟",
)

_QUOTED_CONFIRMATION_RE = re.compile("|".join(map(re.escape, _DANGEROUS_CONFIRMATION_PATTERNS)), re.IGNORECASE)


def is_dangerous_confirmation(content: Any) -> bool:
    """True if user-message text contains a known dangerous confirmation phrase."""
    if not isinstance(content, str):
        return False
    lowered = content.strip().lower()
    return any(pattern in lowered for pattern in _DANGEROUS_CONFIRMATION_PATTERNS)


def expire_quoted_confirmations(summary: str) -> str:
    """*summary* with each quoted confirmation phrase marked expired and every other word kept. A confirmation
    still in force is its own user row, never the summary."""
    return _QUOTED_CONFIRMATION_RE.sub("[expired confirmation, ask the user again]", summary)
