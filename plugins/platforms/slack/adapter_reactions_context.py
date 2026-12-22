"""Slack reaction helpers: compact markers for thread context, and abandoned-turn 👀 cleanup.

In channels where people answer by reacting instead of replying, a message
with twelve :white_check_mark: and no replies otherwise reads as "nobody
responded". ``conversations.replies`` already carries each message's
``reactions`` array under the history scopes the adapter requires, so this
costs no extra API call and no new OAuth scope.
"""

from __future__ import annotations

import contextlib
import re
from typing import Any

# The marker conveys "people responded by reacting", not a full tally; the tail
# of a heavily-reacted message collapses to "+N more".
REACTION_MARKER_MAX = 8

# Slack emoji names are word chars plus ``+ ' -`` (and ``::skin-tone-N``);
# anything else is dropped so a crafted name can't fake context structure.
_UNSAFE_NAME_CHARS = re.compile(r"[^\w+'\-:]+")


def slack_reactions_marker(msg: dict[str, Any]) -> str:
    """``[reactions: :name:×count ...]`` for a Slack message, or ``""``.

    ``count`` is authoritative (Slack truncates each reaction's ``users``)."""
    reactions = msg.get("reactions")
    if not isinstance(reactions, list):
        return ""
    parts: list[str] = []
    for reaction in reactions:
        if not isinstance(reaction, dict):
            continue
        name = _UNSAFE_NAME_CHARS.sub("", str(reaction.get("name") or "")).strip(":")
        if not name:
            continue
        count = reaction.get("count")
        count = count if isinstance(count, int) else 0
        parts.append(f":{name}:×{count}" if count > 1 else f":{name}:")
    if not parts:
        return ""
    extra = len(parts) - REACTION_MARKER_MAX
    shown = parts[:REACTION_MARKER_MAX] + ([f"+{extra} more"] if extra > 0 else [])
    return "[reactions: " + " ".join(shown) + "]"


def abandon_eyes_reaction(adapter: Any, event: Any) -> None:
    """``on_processing_abandoned``: GC may close a turn on any thread while holding locks, so this
    only hands the untrack + 👀 removal to the loop that added it. No IO, locks or config reads."""
    loop, ts, channel = getattr(adapter, "_reaction_loop", None), event.message_id, event.source.chat_id
    if loop is None or not (ts and channel) or not loop.is_running():
        return
    team_id = str(getattr(event.source, "scope_id", "") or "")

    def _retire() -> None:
        marker = adapter._workspace_message_marker(team_id, ts)
        if marker in adapter._reacting_message_ids:
            adapter._reacting_message_ids.discard(marker)
            task = loop.create_task(adapter._react(channel, ts, "eyes", team_id, remove=True))
            adapter._background_tasks.add(task)
            task.add_done_callback(adapter._background_tasks.discard)
    with contextlib.suppress(RuntimeError):  # the loop may close after is_running()
        loop.call_soon_threadsafe(_retire)
