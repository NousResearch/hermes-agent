"""What the user asked Hermes to keep an eye on: a short list for the "about you" block.

Built in code, never by a model, from the user's own words only: their memory entries (USER.md and
MEMORY.md) and their own messages in their own recent chats (the last ``RECENT``; never a scheduled
run, never the awareness thread, never anything a tool or a mail wrote) that ask to be told about
something: "tell me when Dana's contract arrives", "I'm waiting on the visa letter". Triage reads it
to raise an item that delivers one of them, and the wake to say "this is the contract you were
waiting on".

Rebuilt at most once a day (:func:`watching_for`); a request the user makes in one of their own
turns is added at once (:func:`note_request`), so it counts from the next batch. At most
``MAX_CHARS`` (about 150 tokens).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Any, Iterable, Optional

from awareness import queue

__all__ = ["MAX_CHARS", "RECENT", "STATE_WATCHING_FOR", "asked_for", "note_request", "watching_for"]

STATE_WATCHING_FOR = "watching_for"
RECENT = timedelta(days=14)
_REBUILD_EVERY = timedelta(days=1)
MAX_CHARS = 550  # about 150 tokens
_MAX_ITEM = 80

_ASKS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b(?:tell|let) me know (?:when|if|once|as soon as) (?P<what>.+)",
    r"\btell me (?:when|if|once|as soon as) (?P<what>.+)",
    r"\b(?:notify|ping|alert|message) me (?:when|if|once|as soon as|about) (?P<what>.+)",
    r"\bkeep an eye (?:out )?(?:on|for) (?P<what>.+)",
    r"\b(?:watch|look) out for (?P<what>.+)",
    r"\b(?:i'?m|i am|we'?re|we are|still) (?:waiting|expecting|hoping) (?:on|for) (?P<what>.+)",
    r"\b(?:i'?m|i am|we'?re|we are) expecting (?P<what>.+)",
    r"^waiting (?:on|for) (?P<what>.+)",
))
# Words the FTS search finds candidate messages by (any of them); the patterns above decide.
_SEARCH = "tell OR know OR notify OR ping OR alert OR eye OR waiting OR expecting OR \"look out\" OR \"watch out\""
# "tell me when you're done" is about Hermes's own task, not something to watch the accounts for.
_ABOUT_THE_TASK = re.compile(r"^(?:you|you're|youre|it's|its|it|this|that|done|finished|ready)\b", re.IGNORECASE)
_END = re.compile(r"[.!?\n;]|\bthanks\b|\bplease\b", re.IGNORECASE)


def asked_for(text: str) -> Optional[str]:
    """What ``text`` (the user's own words) asks to be told about, or None."""
    flat = " ".join(str(text or "").replace("\u2019", "'").split())
    for pattern in _ASKS:
        match = pattern.search(flat)
        if match:
            what = _END.split(match.group("what"), maxsplit=1)[0].strip(" ,:-\"'")
            if len(what) >= 3 and not _ABOUT_THE_TASK.match(what):
                return what[:_MAX_ITEM]
    return None


def _memory_entries() -> list[str]:
    from tools import memory_tool
    from tools.memory_tool_store import MemoryStore

    folder = memory_tool.get_memory_dir()
    return [entry for name in ("USER.md", "MEMORY.md") for entry in MemoryStore._read_file(folder / name)]


def _chat_asks(now: datetime) -> list[tuple[float, str]]:
    """``(when, text)`` of the user's own recent messages that may ask to be told about something."""
    from awareness.session import AWARENESS_SESSION_ID, in_awareness_lineage, open_store

    store = open_store()
    try:
        hits = store.search.search_messages(
            _SEARCH, role_filter=["user"], exclude_sources=["cron"], limit=200,
            after_ts=int((now - RECENT).timestamp()), fields=("session_id", "timestamp", "context"))
        found = []
        for hit in hits:
            session = str(hit.session_id or "")
            if session == AWARENESS_SESSION_ID or in_awareness_lineage(store, session):
                continue  # the awareness thread quotes third-party mail
            # The hit's window: the row and its neighbours; in a user-only filter each user row there is theirs.
            found += [(float(hit.timestamp or 0), row.content) for row in hit.context if row.role == "user"]
        return found
    finally:
        store.close()


def _load() -> tuple[str, list[dict[str, Any]]]:
    """``(built_at, items)`` as last stored (``""`` and ``[]`` when never built)."""
    stored = queue.read_state(STATE_WATCHING_FOR)
    raw = json.loads(stored[0]) if stored else {}
    items = raw.get("items") if isinstance(raw, dict) else None
    return str(raw.get("built_at") or "") if isinstance(raw, dict) else "", items if isinstance(items, list) else []


def _fit(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Newest first, one per thing, within ``MAX_CHARS``."""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in sorted(items, key=lambda i: float(i.get("at") or 0), reverse=True):
        key = item["what"].lower()
        if key in seen:
            continue
        if len(json.dumps([i["what"] for i in [*kept, item]], ensure_ascii=False)) > MAX_CHARS:
            break
        seen.add(key)
        kept.append(item)
    return kept


def _rebuild(now: datetime) -> list[dict[str, Any]]:
    items = [{"what": what, "at": 0.0, "from": "memory"} for what in map(asked_for, _memory_entries()) if what]
    items += [{"what": what, "at": at, "from": "chat"} for at, text in _chat_asks(now) if (what := asked_for(text))]
    kept = _fit(items)
    queue.write_state(STATE_WATCHING_FOR, json.dumps({"built_at": now.isoformat(), "items": kept}, ensure_ascii=False))
    return kept


def watching_for(now: datetime) -> list[str]:
    """The user's open asks, in their words, newest first; rebuilt when the last build is a day old.
    A chat ask older than ``RECENT`` falls out; a memory entry stays while it is in memory."""
    built, items = _load()
    if not built or now - datetime.fromisoformat(built) >= _REBUILD_EVERY:
        items = _rebuild(now)
    cutoff = (now - RECENT).timestamp()
    return [i["what"] for i in items if i.get("from") == "memory" or float(i.get("at") or 0) >= cutoff]


def note_request(agent: Any, content: Any, *, now: Optional[datetime] = None) -> None:
    """A request to be told about something in one of the user's own turns joins the list at once."""
    from awareness.choices import _text
    from awareness.consent import watched_accounts
    from awareness.turns import in_working_thread, own_turn
    from hermes_time import now as hermes_now

    if not own_turn(agent) or in_working_thread(agent) or not watched_accounts():
        return
    what = asked_for(_text(content))
    if what is None:
        return
    when = now or hermes_now()
    built, earlier = _load()
    items = [*earlier, {"what": what, "at": when.timestamp(), "from": "chat"}]
    queue.write_state(STATE_WATCHING_FOR, json.dumps({"built_at": built, "items": _fit(items)}, ensure_ascii=False))
