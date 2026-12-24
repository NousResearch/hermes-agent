from __future__ import annotations

from tools.cards.model import CardView


def card_text(view: CardView) -> str | None:
    if view.link is None:
        return None
    lines = [view.title]
    if view.detail:
        lines.append(f"“{view.detail}”")
    lines += [f"{fact.label}: {fact.value}" for fact in view.facts]
    return "\n".join([*lines, f"{view.link.label}: {view.link.url}"])


def chat_text(view: CardView) -> str | None:
    """:func:`card_text` for a chat the person writes in, where a "yes" would look like an answer."""
    text = card_text(view)
    return text and f"{text}\nAnswer on that page. A reply here does not allow it."
