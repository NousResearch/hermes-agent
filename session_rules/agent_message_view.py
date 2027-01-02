"""What people read of another agent's message (``agent.peer_messages``): who wrote it and its words, without the
label, the closing line and the note to an asked chat, which address the model. The same for a message read between
two work steps and for one that started the turn."""

from __future__ import annotations

import re
from typing import Any

from session_rules.display_kinds import (
    INTERNAL_NOTIFICATION_DISPLAY_KIND, NOTICE_PRESENTATION, PRESENTATION_KEY, is_agent_message,
)

# ``agent.peer_messages.render``: the label is the whole first line, the closing line the whole last one.
_FRAME_RE = re.compile(r"\[AGENT MESSAGE from ([^\n]+), id \S+\. [^\n]*\]\n(.*)\n\[/AGENT MESSAGE\]", re.DOTALL)
# Ends the body of a question another chat asked (``bots.chat_mailbox``).
ASK_NOTE = ("(That chat asked you this. Your final reply of this turn is sent back to it as the answer, "
            "so answer it there.)")


def agent_message_view(message: Any) -> dict[str, Any] | None:
    """A display copy of a stored agent message: its words as content, who wrote it as ``display_text``. None for any
    other row. Only a row its producer declared a notice is read, never words a person typed."""
    metadata = message.get("display_metadata") if isinstance(message, dict) else None
    if (not isinstance(metadata, dict) or metadata.get(PRESENTATION_KEY) != NOTICE_PRESENTATION
            or message.get("role") != "user" or message.get("display_kind") != INTERNAL_NOTIFICATION_DISPLAY_KIND
            or not isinstance(message.get("content"), str)):
        return None
    frame = _FRAME_RE.fullmatch(message["content"].strip())
    if frame is None:  # a label this version does not know: still never the user's words
        return message if is_agent_message(message) else None
    return {**message, "content": frame[2].removesuffix(ASK_NOTE).strip(),
            "display_metadata": {**metadata, "display_text": metadata.get("display_text") or frame[1]}}
