"""Put back the URLs Google Chat's plain message text drops from labelled links."""

from __future__ import annotations

import re
from typing import Optional

# ``formattedText`` markup for a hyperlink: ``<https://x|label>``.
_LINK_RE = re.compile(r"<(https?://[^|<>\s]+)\|([^<>]+)>")
# A mention's id markup (``<users/123>``) never appears in the plain text, so it is no label occurrence.
_MENTION_RE = re.compile(r"<users/[^<>\s]+>")


def _find_nth(text: str, label: str, n: int) -> int:
    """Start of the ``n``-th (0-based) non-overlapping ``label`` in ``text``, or -1."""
    at = text.find(label)
    while n and at >= 0:
        at = text.find(label, at + len(label))
        n -= 1
    return at


def restore_link_urls(text: str, formatted: Optional[str]) -> str:
    """Rewrite each labelled link in ``text`` to ``[label](url)``.

    A link written in the Chat UI reaches ``text``/``argumentText`` as its label only; the URL
    survives solely in ``formattedText``. The label may also occur as ordinary words ("not Docs, use
    <url|Docs>"), so a link is placed at the same occurrence it has in ``formattedText``. A URL whose
    label the plain text does not carry there is appended, never attached to other words.
    """
    formatted = formatted or ""
    rendered, end, links, unplaced = "", 0, [], []
    for match in _LINK_RE.finditer(formatted):
        url, label = match.groups()
        rendered += _MENTION_RE.sub("", formatted[end:match.start()])
        end = match.end()
        if label != url:
            at = _find_nth(text, label, rendered.count(label))
            if at < 0:
                unplaced.append(url)
            else:
                links.append((at, label, url))
        rendered += label
    for at, label, url in reversed(links):
        text = f"{text[:at]}[{label}]({url}){text[at + len(label):]}"
    return f"{text}\n{' '.join(unplaced)}".strip() if unplaced else text
