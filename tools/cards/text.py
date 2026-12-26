from __future__ import annotations

import re

from tools.cards.model import CardView

# With a scheme, with www., or a host with a path. A bare name such as acme.com stays: it shows where it leads.
_ADDRESS = re.compile(r"(?:[a-z][a-z0-9+.-]*://|www\.|(?:[\w-]+\.)+[a-z]{2,}/)[^\s()\[\]<>|]*", re.IGNORECASE)
_LINK_MARKUP = str.maketrans("[]<>", "()‹›")


def _unlinked(words: str) -> str:
    """The agent's words without link markup or addresses. Next to a real button, a link of theirs could pass for it."""
    return _ADDRESS.sub("…", " ".join(words.split())).translate(_LINK_MARKUP)


def _head(view: CardView) -> str:
    return _unlinked(" · ".join([view.title, *(fact.value for fact in view.facts)]))


def card_text(view: CardView) -> str:
    """Plain words with the card's address, for a client that shows no button."""
    lines = [_head(view)]
    if view.detail:
        lines.append(f"“{_unlinked(view.detail)}”")
    if view.link:
        lines.append(f"{view.link.label}: {view.link.url}")
    return "\n".join(lines)


def chat_text(view: CardView) -> str | None:
    """Markdown without the address, which the button beside it opens. None for a card without a page to answer on."""
    if view.link is None:
        return None
    quote = [f"> {_unlinked(view.detail)}"] if view.detail else []
    return "\n".join([f"**{_head(view)}**", *quote])
