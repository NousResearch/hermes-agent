"""Put back the URLs Google Chat's plain message text drops from labelled links."""

from __future__ import annotations

import re
from typing import Any, Optional

# ``formattedText`` markup for a hyperlink: ``<https://x|label>``.
_LINK_RE = re.compile(r"<(https?://[^|<>\s]+)\|([^<>]+)>")
# A mention's id markup (``<users/123>``) never appears in the plain text, so it is no label occurrence.
_MENTION_RE = re.compile(r"<users/[^<>\s]+>")


def _spots(label: str, text: str) -> list[int]:
    """Every place ``label`` occurs, overlapping ones included ("ana" is in "banana" twice)."""
    return [m.start() for m in re.finditer(f"(?={re.escape(label)})", text)]


def restore_link_urls(text: str, formatted: Optional[str]) -> str:
    """Rewrite each labelled link in ``text`` to ``[label](url)``.

    A link written in the Chat UI reaches ``text``/``argumentText`` as its label only; the URL
    survives solely in ``formattedText``. The label may also occur as ordinary words ("not Docs, use
    <url|Docs>"), so a link is placed at the same occurrence it has in ``formattedText``. When the two
    texts do not hold the label equally often (Chat strips the bot's mention from one of them), its place
    is a guess: the link is appended instead, never attached to other words.
    """
    formatted = formatted or ""
    rendered, end, found = "", 0, []
    for match in _LINK_RE.finditer(formatted):
        url, label = match.groups()
        rendered += _MENTION_RE.sub("", formatted[end:match.start()])
        end = match.end()
        if label != url:
            found.append((len(rendered), label, url))
        rendered += label
    rendered += _MENTION_RE.sub("", formatted[end:])
    placed, unplaced, free = [], [], 0
    for offset, label, url in found:
        shown, spots = _spots(label, rendered), _spots(label, text)
        at = spots[shown.index(offset)] if len(spots) == len(shown) else -1
        if at >= free:
            placed.append((at, label, url))
            free = at + len(label)
        else:
            unplaced.append(f"[{label}]({url})")
    for at, label, url in reversed(placed):
        text = f"{text[:at]}[{label}]({url}){text[at + len(label):]}"
    return f"{text}\n{' '.join(unplaced)}".strip() if unplaced else text


def inbound_text(msg: dict[str, Any]) -> str:
    """The message's text with its links restored; a slash command's arguments stay as typed."""
    text = (msg.get("argumentText") or msg.get("text") or "").strip()
    command = text.startswith("/") and "/" not in text.split(maxsplit=1)[0][1:].split("@", 1)[0]  # not a file path
    if msg.get("slashCommand") or command:
        return text
    return restore_link_urls(text, msg.get("formattedText"))
