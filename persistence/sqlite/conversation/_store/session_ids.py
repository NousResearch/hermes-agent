"""Session ids as a person types them: whole, cut short, or as the label the terminal banner prints."""


from __future__ import annotations
import re
from typing import Optional
from persistence.conversation.sessions import LOCAL_CHAT_PREFIX, printed_label
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import get_session
from persistence.sqlite.conversation._store.sql_common import escape_like as _escape_like

_LABEL_RE = re.compile(r"[0-9a-f]{8}")


def matching_session_ids(holder: StoreHolder, id_or_prefix: str, limit: int) -> list[str]:
    """The exact id alone, else up to *limit* ids that start with it, else those whose ``printed_label`` it is."""
    exact = get_session(holder, id_or_prefix)
    if exact:
        return [exact["id"]]

    def starting_with(prefix: str) -> list[str]:
        rows = holder._read_all(
            "SELECT id FROM sessions WHERE id LIKE ? ESCAPE '\\' ORDER BY started_at DESC LIMIT ?",
            (f"{_escape_like(prefix)}%", limit))
        return [row["id"] for row in rows]

    found = starting_with(id_or_prefix)
    label = id_or_prefix.lower()
    if found or not _LABEL_RE.fullmatch(label):
        return found
    # A dated id's label is a digest, so SQL cannot narrow it; one pass over the dated ids answers.
    dated = holder._read_all(
        "SELECT id FROM sessions WHERE id GLOB '[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_*' ORDER BY started_at DESC", ())
    return (starting_with(LOCAL_CHAT_PREFIX + label)
            + [row["id"] for row in dated if printed_label(row["id"]) == label])[:limit]


def resolve_session_id(holder: StoreHolder, id_or_prefix: str) -> Optional[str]:
    """The one id :func:`matching_session_ids` finds, else None."""
    matches = matching_session_ids(holder, id_or_prefix, 2)
    return matches[0] if len(matches) == 1 else None
