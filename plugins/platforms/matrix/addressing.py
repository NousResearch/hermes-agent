"""Matrix room addressing and reply fallbacks, independent of the transport."""

from __future__ import annotations

import re
from enum import Enum, auto
from html.parser import HTMLParser
from typing import Optional
from urllib.parse import unquote


# Reply fallback prefix: "> <@alice:example.org> quoted\n> more\n\nactual reply".
_MATRIX_REPLY_FALLBACK_PILL_RE = re.compile(r"^>\s*<(@[^>]+)>\s*(.*)$")


def _extract_reply_fallback(body: str) -> tuple[Optional[str], Optional[str]]:
    """Return (quoted_text, author_mxid) from the inline reply fallback; author from the first-line pill."""
    if not body or not body.startswith("> "):
        return None, None
    quoted_lines: list[str] = []
    author_id: Optional[str] = None
    for line in body.split("\n"):
        if not line.startswith("> "):
            break
        content = line[2:]
        if author_id is None:
            pill_match = _MATRIX_REPLY_FALLBACK_PILL_RE.match(line)
            if pill_match:
                author_id = pill_match.group(1)
                content = pill_match.group(2)  # drop the pill from the visible quote
        quoted_lines.append(content)
    quoted_text = "\n".join(quoted_lines).strip() or None
    return quoted_text, author_id


def _strip_reply_fallback(body: str) -> str:
    """Strip the inline ``> quote\\n\\nreply`` fallback prefix; unchanged if absent."""
    if not body or not body.startswith("> "):
        return body
    stripped = []
    past_fallback = False
    for line in body.split("\n"):
        if not past_fallback:
            if line.startswith("> ") or line == ">":
                continue
            past_fallback = True
            if line == "":
                continue
        stripped.append(line)
    return "\n".join(stripped) if stripped else body


def _split_reply_fallback(body: str) -> tuple[str, str]:
    """Split ``> quote\\n\\nreply`` into ``(quote_block, reply_text)``; ``("", body)`` when absent.

    The two halves always concatenate back to *body* verbatim (``quote + reply == body``), so
    callers can transform one half and rebuild the body without disturbing the other. The blank
    separator line belongs to the quote block. Used to keep the ``> <@user:srv>`` reply pill —
    the only mention text in a reply-to-the-bot — out of whole-body rewrites.
    """
    if not body or not body.startswith("> "):
        return "", body
    lines = body.split("\n")
    idx = 0
    while idx < len(lines) and (lines[idx].startswith("> ") or lines[idx] == ">"):
        idx += 1
    if idx < len(lines) and lines[idx] == "":
        idx += 1  # the blank line separating the quote from the reply belongs to the quote
    head = "\n".join(lines[:idx])
    return (head, "") if idx >= len(lines) else (head + "\n", "\n".join(lines[idx:]))


# Matrix IDs contain a localpart and a server name; retain the port when present.
_USER_ID = re.compile(r"@[0-9A-Za-z._=/-]+:(?:[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|\[[0-9A-Fa-f:]+\])(?::[0-9]+)?")
_USER_ID_IN_TEXT = re.compile(r"(?<![\w/@])" + _USER_ID.pattern)
_SEPARATORS = " \t\r\n,;:"


class Address(Enum):
    SELF = auto()
    OTHER = auto()
    UNADDRESSED = auto()


class _PillText(HTMLParser):
    """Render user pills as MXIDs so their position in the message is retained."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.in_reply = False
        self.in_pill = False

    def handle_starttag(self, tag, attrs):
        if tag == "mx-reply":
            self.in_reply = True
        if self.in_reply or self.in_pill:
            return
        if tag in {"p", "div", "br", "li"}:
            self.parts.append(" ")
        if tag == "a":
            href = dict(attrs).get("href") or ""
            prefix = "https://matrix.to/#/"
            if href.startswith(prefix):
                mxid = unquote(href[len(prefix):].split("?", 1)[0])
                if _USER_ID.fullmatch(mxid):
                    self.parts.append(mxid)
                    self.in_pill = True

    def handle_endtag(self, tag):
        if tag == "mx-reply":
            self.in_reply = False
        if tag == "a" and self.in_pill:
            self.in_pill = False
            self.parts.append(" ")
        if not self.in_reply and tag in {"p", "div", "li"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.in_reply and not self.in_pill:
            self.parts.append(data)


def _leading_ids(text: str) -> set[str]:
    found = set()
    text = text.lstrip()
    while match := _USER_ID.match(text):
        found.add(match.group())
        text = text[match.end():].lstrip(_SEPARATORS)
    return found


def _structured_ids(content: dict) -> set[str]:
    mentions = content.get("m.mentions")
    ids = mentions.get("user_ids") if isinstance(mentions, dict) else None
    return {value for value in ids if isinstance(value, str) and _USER_ID.fullmatch(value)} if isinstance(ids, list) else set()


def classify(body: str, content: dict, own_id: str, relates_to: dict) -> Address:
    """Self-address wins; only a leading run of foreign IDs addresses someone else.

    MSC3952 metadata has no offsets. When no mention position is visible in either
    representation (e.g. a display-name-only client), use the structured IDs.
    """
    if not own_id:
        return Address.UNADDRESSED
    if relates_to.get("m.in_reply_to"):
        body = _split_reply_fallback(body)[1]
    sources = [body]
    formatted = content.get("formatted_body")
    if isinstance(formatted, str) and formatted:
        parser = _PillText()
        parser.feed(formatted)
        parser.close()
        sources.append("".join(parser.parts))
    structured = _structured_ids(content)
    visible = {match.group() for source in sources for match in _USER_ID_IN_TEXT.finditer(source)}
    if own_id in structured or own_id in visible:
        return Address.SELF
    if any(_leading_ids(source) for source in sources) or (structured and not visible):
        return Address.OTHER
    return Address.UNADDRESSED


def is_configured_peer(extra: dict, sender: str) -> bool:
    """Matrix events have no reliable bot flag; use the existing profile-local bot_users list."""
    users = extra.get("bot_users")
    if isinstance(users, str):
        users = users.split(",")
    return isinstance(users, (list, tuple, set)) and sender in {str(user).strip() for user in users}
