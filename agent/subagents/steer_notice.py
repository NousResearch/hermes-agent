"""Parent-facing text for a steer accepted after a child's last delivery boundary.

The child runner records such a steer only as the typed ``missed_steer`` field of the result entry; it never
splices it into ``summary`` or ``error`` (a schema-valid summary is the exact validated deliverable). Every
consumer that flattens an entry to text appends the note from that field with the wording here, so the note is
never dropped and never repeated, and rendering does not depend on the runner."""

from typing import Any, Optional


def missed_steer_note(steer: str) -> str:
    """The parent-facing line for a steer accepted after the child's last delivery boundary."""
    return f"[steer did not land — the subagent finished before it could be delivered: {steer}]"


def missed_steer_of(entry: Any) -> Optional[str]:
    """The entry's typed missed steer, or None when it has none."""
    steer = entry.get("missed_steer") if isinstance(entry, dict) else None
    return steer if isinstance(steer, str) and steer.strip() else None


def with_missed_steer_note(text: Any, steer: Optional[str]) -> Any:
    """``text`` followed by the note for ``steer``; ``text`` unchanged when there is no steer. Callers pass both
    parts already redacted and clipped, so a length limit never cuts the note off."""
    if not steer:
        return text
    note = missed_steer_note(steer)
    return f"{text}\n\n{note}" if isinstance(text, str) and text else note


def without_missed_steer_note(text: Any, steer: Optional[str]) -> Any:
    """Inverse of ``with_missed_steer_note``: the text a progress event carried before the note was appended, so a
    one-line renderer can show the real reason and render the note itself from the typed field."""
    if not steer or not isinstance(text, str):
        return text
    note = missed_steer_note(steer)
    if text == note:
        return ""
    return text.removesuffix(f"\n\n{note}")
