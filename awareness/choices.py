"""The two one-tap choices a wake offers per person, as short replies Hermes recognises.

Every wake message about a verified sender ends with a line suggesting two replies: "Don't
interrupt me for <name>" (their items never wake the user again; they wait for the digest) and
"Always let <name> through" (their urgent items reach the user even in quiet hours). Wakes are
delivered as text (the Awareness Inbox item, or a home channel), so the choice is a reply, not a
button: any of the user's own turns (``awareness.turns.own_turn``: the Awareness session itself,
the CLI, TUI, Desktop, a DM) whose whole message is one of the two phrases records it, and the turn
gets a one-shot note (behind the cached prompt prefix) asking the model to confirm it. No setting is
written: the choice is kept with the person in the awareness DB.

The same seam learns from reactions: a reply in the Awareness session soon after a wake, or a
message elsewhere that names a person a recent wake was about, raises that person.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional, Sequence

from awareness import people
from awareness.turns import in_awareness_session, own_turn
from awareness.consent import watched_accounts
from awareness.people import Choice
from hermes_time import now as _hermes_now

__all__ = ["choice_note", "footer", "without_footer"]

_MAX_OFFERED = 3
_NEVER = re.compile(r"^(?:please\s+)?(?:don't|dont|do not)\s+interrupt\s+me\s+for\s+(?P<name>.{1,60}?)[\s.!]*$", re.IGNORECASE)
_ALWAYS = re.compile(r"^(?:please\s+)?always\s+let\s+(?P<name>.{1,60}?)\s+through[\s.!]*$", re.IGNORECASE)
_PATTERNS = ((_NEVER, Choice.never), (_ALWAYS, Choice.always))


_FOOTER_LINE = re.compile(r"^\s*Reply \"Don't interrupt me for .+\" or \"Always let .+ through\".*$\n?", re.MULTILINE)


def without_footer(reply: str) -> str:
    """``reply`` without any choice line the model wrote itself: it sees the line under its earlier
    wakes in its history and copies it, and Hermes adds the real one (``footer``), so it showed twice."""
    return _FOOTER_LINE.sub("", reply).strip()


def footer(about: Sequence[tuple[str, str]]) -> str:
    """The line under a wake: the two replies, per verified sender it was about (at most three)."""
    lines = [f"Reply \"Don't interrupt me for {name}\" or \"Always let {name} through\" to choose how {name} reaches you."
             for _person_id, name in about[:_MAX_OFFERED] if name]
    return "\n".join(lines)


_CONFIRM = {
    Choice.never: ("From now on Hermes will not interrupt the user for {name}: their messages wait for the "
                   "daily digest, even urgent ones. (\"Always let {name} through\" undoes it.)"),
    Choice.always: ("From now on {name}'s urgent messages reach the user even during quiet hours. "
                    "(\"Don't interrupt me for {name}\" undoes it.)"),
}
_NOTE = ("[Hermes: the user's choice, recorded by Hermes itself] {fact} Confirm it to the user in one short "
         "sentence, then answer anything else they said.")
_UNKNOWN = ("[Hermes] The user asked about \"{name}\", but Hermes has nobody by that name from its alerts. "
            "Ask them which person they mean, by the name the alert used.")


def _text(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    return str(content or "")


def _choose(name: str, choice: Choice) -> str:
    person = people.find_person(name)
    if person is None:
        return _UNKNOWN.format(name=people.clean_name(name))
    people.set_choice(person.person_id, choice)
    return _NOTE.format(fact=_CONFIRM[choice].format(name=person.label))


def _mentioned(text: str, pending: Sequence[dict]) -> list[str]:
    words = set(re.findall(r"[\w'@.-]+", text.lower()))
    found = []
    for row in pending:
        name = str(row.get("name") or "").lower()
        first = name.split(" ", 1)[0]
        if (name and name in text.lower()) or (len(first) >= 3 and first in words) or row["person_id"] in words:
            found.append(row["person_id"])
    return found


def _learn(agent: Any, text: str, now: datetime) -> None:
    """A reply in the Awareness session reacts to every pending wake; elsewhere, naming the person does."""
    pending = people.pending_wake_people()
    if not pending:
        return
    about = [row["person_id"] for row in pending] if in_awareness_session(agent) else _mentioned(text, pending)
    if about:
        people.mark_engaged(about, now)


def choice_note(agent: Any, content: Any, *, now: Optional[datetime] = None) -> str:
    """The one-shot note for a turn whose message is one of the two choices (``""`` otherwise);
    any other message of the user's may still count as a reaction to a recent wake."""
    if not own_turn(agent) or not watched_accounts():
        return ""
    text = " ".join(_text(content).replace("\u2019", "'").split())
    for pattern, choice in _PATTERNS:
        match = pattern.match(text)
        if match:
            return _choose(match.group("name"), choice)
    _learn(agent, text, now or _hermes_now())
    return ""
