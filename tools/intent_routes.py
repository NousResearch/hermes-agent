"""Opt-in routes for common productivity requests using already allowed tools."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class ProductivityIntent(str, Enum):
    CALENDAR = "calendar"
    TASKS = "tasks"


_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,128}\Z")
_CALENDAR = re.compile(
    r"\b(?:calendars?|calendari[oa]|agendas?|appointments?|appuntament[oi]|"
    r"(?:my|our) (?:events|meetings|schedule)|cosa ho in programma|(?:gli|i|le|miei|mie) (?:eventi|riunioni))\b",
    re.IGNORECASE,
)
_TASKS = re.compile(
    r"\b(?:microsoft\s+to[ -]?do|apple\s+(?:reminders|promemoria)|promemoria (?:di )?apple|to-do(?:s)?|"
    r"(?:my|our|the) (?:tasks?|reminders?)|task lists?|liste? (?:di |delle )?(?:attività|promemoria)|"
    r"(?:mie|le) (?:attività|task|promemoria)|(?:attività|promemoria) (?:di oggi|per oggi)|"
    r"(?:add|create|update|complete|show|list) (?:a |an )?(?:tasks?|reminders?)|"
    r"(?:completa|aggiorna|spunta|mostra|leggi|elenca|aggiungi) (?:\w+ )?(?:task|promemoria))\b",
    re.IGNORECASE,
)
_EXPLANATION = re.compile(
    r"^\s*[\"“]?(?:what is|how (?:does|do|can i)|explain|cos['’]è|come (?:funziona|posso|si)|spiega)\b",
    re.IGNORECASE,
)
_GUIDANCE = {
    ProductivityIntent.CALENDAR: "Use the configured calendar for events and appointments. Keep task lists separate.",
    ProductivityIntent.TASKS: (
        "Use the configured task service for tasks, including items shown in a synced reminders app. "
        "Update each item once in its source. For updates in the same list, resolve the list once and use one "
        "targeted task query for all requested items. Ask if a target is ambiguous. Send patches for different "
        "items in the same tool round, then verify the changed IDs in one round of point reads. "
        "Keep required approvals and report any failed or unverified items."
    ),
}


def _names(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(
        dict.fromkeys(
            name for name in raw if isinstance(name, str) and _TOOL_NAME.fullmatch(name)
        )
    )[:12]


@dataclass(frozen=True, slots=True)
class QuickRoutes:
    calendar: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()

    @classmethod
    def from_raw(cls, raw: object) -> QuickRoutes:
        if not isinstance(raw, dict):
            return cls()
        return cls(calendar=_names(raw.get("calendar")), tasks=_names(raw.get("tasks")))

    @property
    def tool_names(self) -> frozenset[str]:
        return frozenset(self.calendar + self.tasks)

    def guidance(self, intent: ProductivityIntent, visible: set[str]) -> str:
        names = [name for name in getattr(self, intent.value) if name in visible]
        if not names:
            return ""
        return (
            f"For this request, prefer these already loaded tools when they cover the action: {', '.join(names)}. "
            f"Call them directly with their supplied schemas. {_GUIDANCE[intent]}"
        )


def recognize_intent(user_text: str) -> ProductivityIntent | None:
    """Recognize brief, unambiguous requests; the result is guidance, never authorization."""
    text = user_text.split("\n[User sent audio:", 1)[0].strip()
    if (
        not text
        or len(text) > 400
        or text.startswith("/")
        or "```" in text
        or _EXPLANATION.search(text)
    ):
        return None
    calendar, tasks = bool(_CALENDAR.search(text)), bool(_TASKS.search(text))
    if calendar == tasks:
        return None
    return ProductivityIntent.CALENDAR if calendar else ProductivityIntent.TASKS
