"""The user's emoji reactions as a one-time note on their next message (``display.message_reactions``).

The note rides that message only, never an edit of the reacted one, so the provider's cached prefix
holds. Shared by gateway turns (Desktop, web) and the ``tui_gateway`` prompt path.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def reaction_notes_text(entries) -> str:
    """The model-bound note for taken reactions, or ``""`` when there are none."""
    notes = []
    for entry in entries or ():
        snippet = (entry.text or "").strip().replace("\n", " ")
        if len(snippet) > 120:
            snippet = snippet[:120] + "…"
        emoji = entry.emoji or ""
        whose = "their own" if entry.role == "user" else "your"
        if snippet:
            notes.append(f'[The user reacted {emoji} to {whose} message: "{snippet}"]')
        else:
            # Attachment-only / tool-call-only rows: no quote beats an empty quote.
            notes.append(f"[The user reacted {emoji} to {whose} earlier message]")
    return "\n".join(notes)


async def pending_reaction_note(runner, session_key: str, session_id: str) -> str:
    """Take the conversation's unannounced reactions for this turn's note, marking them announced.
    ``session_key`` routes to the profile's store; the rows belong to ``session_id``. A failed read
    never fails the turn: the note is an annotation, not a precondition."""
    from gateway.run import _load_gateway_config
    from gateway.turn_setup_io import run_setup_io

    if not (_load_gateway_config().get("display") or {}).get("message_reactions"):
        return ""

    def take():
        store = runner.session_store._persistence_for_key(session_key)
        return store.messages.take_unseen_reactions(session_id, author="user")

    try:
        return reaction_notes_text(await run_setup_io(runner, take))
    except Exception:  # health: allow BLE001 -- see docstring
        logger.warning("Could not read pending reactions for %s", session_id, exc_info=True)
        return ""
