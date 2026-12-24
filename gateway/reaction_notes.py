"""User reactions since the last turn as one-time note text riding the next user message.

Reactions live in ``messages.display_metadata`` and are announced on the NEXT user turn (never by
rewriting the reacted message: cache-safe); the read stamps them ``seen`` so each one is announced
exactly once. ``tui_gateway.methods_prompt._pending_reaction_notes`` formats the TUI stdio path;
the canonical gateway path (Desktop app and webapp chats) reads through
``GatewayTurnPrepareMixin._reaction_sidecar_note``, which shares the formatter here (#175651).
"""

from __future__ import annotations

import logging

logger = logging.getLogger("gateway.session")


def reaction_notes_text(entries) -> str:
    """The model-bound note block for taken reactions, or ``""`` when there are none."""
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


def pending_reaction_note(persistence, session_key: str, *, enabled: bool) -> str:
    """Take this session's unseen user reactions (stamping them seen) and format the note block.

    ``""`` when disabled, when no store is available or when nothing is pending. A read failure
    never fails the turn: the reaction note is an annotation, not a precondition.
    """
    if not enabled or not session_key or persistence is None:
        return ""
    try:
        pending = persistence.messages.take_unseen_reactions(session_key, author="user")
    except Exception:  # health: allow BLE001 -- a reaction note must never fail the turn
        logger.debug("Failed to read pending reactions", exc_info=True)
        return ""
    return reaction_notes_text(pending)
