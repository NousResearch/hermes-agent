"""Search snippets of mid-turn steers, cut from the user's words instead of the marker and note stored around them."""

import re
from typing import Any

from persistence.sqlite.conversation._store.messages import _decode_content, _decode_display_metadata
from session_rules.steer_media import carries_steered_image
from session_rules.turns import STEER_DISPLAY_KIND, steer_display_text

_HIT_RE = re.compile(r">>>(.+?)<<<", re.DOTALL)


def _snippet(words: str, found: str) -> str:
    """*words* around the first term the index marked in *found*, or their start when only the wrapping matched."""
    term = next((hit for hit in _HIT_RE.findall(found) if hit.casefold() in words.casefold()), "")
    at = words.casefold().find(term.casefold())
    start, end = max(0, at - 40), at + len(term) + 80
    shown = f"{words[start:at]}>>>{words[at:at + len(term)]}<<<{words[at + len(term):end]}" if term else words[:end]
    return ("..." if start else "") + shown + ("..." if end < len(words) else "")


def show_steer_words(conn, matches: list[dict[str, Any]]) -> None:
    """Rewrite the snippet of every steer among *matches*, in place."""
    users = {match["id"]: match for match in matches if match.get("role") == "user" and "snippet" in match}
    ids = list(users)
    for start in range(0, len(ids), 500):
        batch = ids[start:start + 500]
        rows = conn.execute(
            "SELECT id, content, api_content, display_kind, display_metadata FROM messages "
            f"WHERE id IN ({','.join('?' for _ in batch)}) "
            "AND (display_kind = ? OR display_metadata LIKE '%\"steer-image-%')", (*batch, STEER_DISPLAY_KIND))
        for row in rows:
            message = {**dict(row), "content": _decode_content(row["content"]),
                       "display_metadata": _decode_display_metadata(row["display_metadata"])}
            if message["display_kind"] == STEER_DISPLAY_KIND or carries_steered_image(message):
                if words := steer_display_text(message):
                    users[row["id"]]["snippet"] = _snippet(words, users[row["id"]]["snippet"] or "")
