"""Discord triggering-note helpers for the inbound pipeline.

``discord_triggering_note`` builds the model-facing routing note that rides the API-bound user
message only; ``strip_discord_triggering_note`` peels exactly that note back off before text is
persisted as the durable user row — it is a model instruction, not authored text (see #71304,
#114719), and keeps riding ``message_text`` / the replay-only ``api_content`` sidecar.
"""

from __future__ import annotations

from typing import Any


def discord_triggering_note(message_id: Any) -> str:
    """Model-facing routing note for a Discord turn (rides the API-bound user message only)."""
    return (
        f"[Triggering message id: `{message_id}` — use as `message_id` for reply/react/pin "
        f"via the discord tools.]"
    )


def strip_discord_triggering_note(event: Any, message_text: Any) -> Any:
    """Authored text for the durable user row: peel off exactly the note
    ``_prepend_inbound_reply_context`` added for THIS event, if present. The note is a
    model instruction, not something the user wrote — persisted as ``content`` it renders
    verbatim in every transcript surface and pollutes FTS/memory (#71304, #114719). It
    keeps riding ``message_text`` (and the replay-only ``api_content`` sidecar)."""
    message_id = getattr(event, "message_id", None)
    if not message_id or not isinstance(message_text, str):
        return message_text
    prefix = f"{discord_triggering_note(message_id)}\n\n"
    return message_text.removeprefix(prefix)