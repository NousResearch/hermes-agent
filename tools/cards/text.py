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
