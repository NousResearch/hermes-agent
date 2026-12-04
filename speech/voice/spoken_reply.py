"""Spoken block for Desktop voice-conversation turns (``voice.spoken_reply``, opt-in).

In a chained voice conversation the Desktop speaks the reply text as it streams, so a reply
written for the screen (lists, paths, IDs, trailing sections) is read out verbatim. With
``voice.spoken_reply: true`` a spoken turn carries a per-turn note asking the model to OPEN its
reply with ``<spoken>…</spoken>``: one to three conversational sentences written to be heard. The
Desktop speaks only that block and hides it from the chat (``apps/desktop/src/lib/spoken-block.ts``),
so the written reply stays complete on screen while the voice says something short and natural.
A reply without the block is spoken and shown whole, exactly as before.

The note rides the user message (never the system prompt), like the other surface notes, and
only on admissions committed as voice turns (Desktop/TUI voice conversation). Messaging voice
notes are not admissions with a surface and never get it.
"""
from __future__ import annotations

from typing import Any

SPOKEN_REPLY_NOTE = (
    "[Note: the user is talking to you by voice and your reply is read aloud. Open your reply with "
    "<spoken>…</spoken>: one to three short, natural, conversational sentences in the user's "
    "language, written to be heard (no markdown, lists, code, paths, URLs, IDs or long numbers; no "
    "trailing sections such as pending-item lists). Only that block is spoken; it is hidden on "
    "screen. After it, write your full reply as you normally would; it is shown, not spoken. When "
    "the details are only on screen, say so naturally (e.g. that you left them on screen). Do the "
    "work with your tools as usual and never claim an action succeeded before it did.]"
)


def spoken_reply_enabled(voice: dict[str, Any] | None = None) -> bool:
    """``voice.spoken_reply`` (default off). Fails closed when HERMES_HOME is unusable.

    ``load_config`` already answers a malformed config.yaml with defaults; what is left to raise
    is filesystem access to HERMES_HOME (``OSError``)."""
    if voice is None:
        try:
            from hermes_cli.config import load_config
            voice = load_config().get("voice")
        except OSError:
            return False
    if not isinstance(voice, dict):
        return False
    raw = voice.get("spoken_reply")
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return raw is True


def spoken_reply_note(voice: dict[str, Any] | None = None) -> str:
    """The per-turn note for a spoken voice turn, or ``""`` when the option is off."""
    return SPOKEN_REPLY_NOTE if spoken_reply_enabled(voice) else ""
