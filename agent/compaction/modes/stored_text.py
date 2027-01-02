"""What a message's text becomes once the chat is saved, so a live message and its reloaded copy compare equal."""

from __future__ import annotations

import hashlib
from typing import Any


def stored_text_digest(content: Any) -> str:
    from agent.message_sanitization import _sanitize_surrogates
    from session_rules.turns import _text_from_part, durable_content, flatten_message_text, sanitize_context

    if isinstance(content, list):
        # Caller-supplied history may still use input_text or bare strings. Keep those words
        # alongside the media markers the store writes in place.
        content = [{"type": "text", "text": words} if (words := _text_from_part(part)) else part
                   for part in content]
    text = sanitize_context(flatten_message_text(durable_content(content))).strip()
    return hashlib.blake2b(_sanitize_surrogates(text).encode("utf-8"), digest_size=8).hexdigest()
