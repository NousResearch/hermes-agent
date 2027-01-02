"""Inline markdown → Telegram HTML for question-card text.

MCP servers write their elicitation messages and field descriptions in markdown (`**From:**`,
`[text](url)`); a clarify card is sent with ``ParseMode.HTML``, so escaping alone shows that
markdown literally (#180424). Escape first, then render the small inline subset — bold, inline
code, links — so no raw HTML from a server survives and the card renders like a chat message
would. Block-level markdown is left as escaped text: a question card is prose, not a document.
"""
from __future__ import annotations

import html as _html
import re

_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_INLINE_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_INLINE_BOLD_RE = re.compile(r"\*\*([^*\n]+)\*\*")


def question_text_html(text: str) -> str:
    """``text`` escaped for ``ParseMode.HTML`` with its inline markdown rendered.

    Order matters: code spans first (their contents must not gain entities), then links (the
    already-escaped href is valid HTML), then bold — so emphasis inside a link's label nests
    instead of leaking into the href."""
    escaped = _html.escape(text or "")
    escaped = _INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = _INLINE_LINK_RE.sub(r'<a href="\2">\1</a>', escaped)
    return _INLINE_BOLD_RE.sub(r"<b>\1</b>", escaped)
