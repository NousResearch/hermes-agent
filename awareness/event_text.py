"""An app event of any type as a few short texts for the model. Some events carry only ids."""

from __future__ import annotations

import json
from typing import Any, Mapping

from awareness.feeds import clean_body

_TEXT_CHARS, _REST_CHARS, _READ_CHARS = 1500, 2000, 20_000
# The usual names, best first; "a.b" looks inside. ``details`` has the rest, so an unknown type still says something.
_FACTS: Mapping[str, tuple[str, ...]] = {
    "from": ("sender", "organizer_name", "organizer_email", "creator.name", "author.name", "user.name", "user.login",
             "sender.login", "user"),
    "subject": ("subject", "title", "summary", "name", "issue.title", "pull_request.title", "issue_title"),
    "text": ("message_text", "text", "body", "description", "comment.body", "content", "notes"),
}


def _words(event: Mapping[str, Any], path: str) -> str:
    value: Any = event
    for part in path.split("."):
        value = value.get(part) if isinstance(value, Mapping) else None
    return str(value).strip() if isinstance(value, (str, int)) and not isinstance(value, bool) else ""


def _rest(value: Any, told: set[str]) -> Any:
    """*value* without what is told already and without line breaks, which JSON would hide from cron's text scan."""
    if isinstance(value, Mapping):
        return {key: kept for key, entry in value.items() if (kept := _rest(entry, told)) not in (None, "", [], {})}
    if isinstance(value, (list, tuple)):
        return [kept for entry in value if (kept := _rest(entry, told)) not in (None, "", [], {})]
    if isinstance(value, str):
        return "" if value.strip() in told else " ".join(value.split())
    return value


def short(event: Mapping[str, Any]) -> dict[str, str]:
    found = {name: next((words for path in paths if (words := _words(event, path))), "") for name, paths in _FACTS.items()}
    shown = {name: clean_body(words[:_READ_CHARS])[:_TEXT_CHARS] if name == "text" else words[:200]
             for name, words in found.items() if words}
    if rest := _rest(event, set(found.values())):
        shown["details"] = json.dumps(rest, ensure_ascii=False, default=str)[:_REST_CHARS]
    return shown
