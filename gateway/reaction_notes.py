"""The user's emoji reactions as a one-time note on their next message (``display.message_reactions``).

The note rides that message only, never an edit of the reacted one, so the provider's cached prefix
holds. Shared by gateway turns (Desktop, web) and the ``tui_gateway`` prompt path.

A gateway turn reads the reactions while it is prepared and marks them seen only once the model answered
it: a turn that never got that far (stopped, refused, sent through a proxy or the Codex app-server, which
take no notes) leaves them for the next message.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)


def reaction_notes_text(entries) -> str:
    """The model-bound note for unseen reactions, or ``""`` when there are none."""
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


class ReactionNote(str):
    """The note, with the reactions it announces, on its way to the turn that carries it."""

    entries: tuple = ()


async def pending_reaction_note(runner, session_key: str, session_id: str) -> ReactionNote:
    """The note for the conversation's unseen reactions; reading leaves them unseen (:func:`marking_seen`).
    ``session_key`` routes to the profile's store; the rows belong to ``session_id``. A failed read
    never fails the turn: the note is an annotation, not a precondition."""
    from gateway.run import _load_gateway_config
    from gateway.turn_setup_io import run_setup_io

    if not (_load_gateway_config().get("display") or {}).get("message_reactions"):
        return ReactionNote()

    def read():
        store = runner.session_store._persistence_for_key(session_key)
        return store.messages.take_unseen_reactions(session_id, author="user", mark=False)

    try:
        entries = await run_setup_io(runner, read)
    except Exception:  # health: allow BLE001 -- see docstring
        logger.warning("Could not read pending reactions for %s", session_id, exc_info=True)
        return ReactionNote()
    note = ReactionNote(reaction_notes_text(entries))
    note.entries = entries
    return note


@contextmanager
def marking_seen(runner, session_key: str | None, session_id: str | None, agent, notes):
    """Around the turn that carries *notes*: mark the reactions they announce seen if the model answered it."""
    entries = [entry for note in notes if isinstance(note, ReactionNote) for entry in note.entries]
    if not (entries and session_key and session_id):
        yield
        return
    agent._current_streamed_assistant_text = ""  # the last turn's text is no answer to this one
    calls = agent.session_api_calls
    try:
        yield
    finally:
        # A completed request, or a reply the user stopped halfway.
        answered = agent.session_api_calls != calls or bool(agent._current_streamed_assistant_text)
        if answered and agent.api_mode != "codex_app_server":
            try:
                runner.session_store._persistence_for_key(session_key).messages.take_unseen_reactions(
                    session_id, author="user", only=entries)
            except Exception:  # health: allow BLE001 -- the reply stands; the note may repeat once
                logger.warning("Could not mark reactions seen for %s", session_id, exc_info=True)
