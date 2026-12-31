"""What a ``pre_llm_call`` veto keeps of the text the user typed.

The vetoed row's ``content`` is the withheld placeholder (``session_rules/turns.py``). What the user typed
stays under ``display_metadata[WITHHELD_PROMPT]`` for transcript views and ``/retry``, unless the winning
veto returned ``store_prompt: false`` (a login check that was handed a password): then the turn carries
``UNSTORED_PROMPT`` in its place from the hook onwards (``agent/turn_context.py``).
"""

from __future__ import annotations

from typing import Any

from session_rules.turns import TYPED_ASK, WITHHELD_PROMPT

UNSTORED_PROMPT = "[redacted: the vetoing hook asked not to retain this payload]"
# Copies of the typed text a vetoed row loses, so the vetoed text never reaches providers and has one place
# to be kept or refused: the typed-ask stamp and the titler's preview of a large paste (a vetoed turn is
# never titled). A null merges as a delete: ``{**metadata, **DROPPED_COPIES}`` clears them from a stored row.
DROPPED_COPIES: dict[str, None] = {TYPED_ASK: None, "title_preview": None}


def vetoed_display_metadata(metadata: Any, shown: str) -> dict[str, Any]:
    """A vetoed row's display metadata: *shown* (the typed text, or the marker) for transcript views, without
    the copies above."""
    kept = {k: v for k, v in metadata.items() if k not in DROPPED_COPIES} if isinstance(metadata, dict) else {}
    return {**kept, WITHHELD_PROMPT: shown}
