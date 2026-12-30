"""Google Chat threads: outbound placement, per-thread marker slots, the persisted DM side-thread counter, and
which DMs give every session its own thread."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Optional

from gateway.platforms.event import MessageEvent

logger = logging.getLogger("gateway.platforms.google_chat")

# Left in ``_typing_messages`` after ``send()`` patched the typing card: stops
# ``_keep_typing`` from creating a fresh card and ``stop_typing`` from deleting
# (tombstoning) the response we just patched.
_TYPING_CONSUMED_SENTINEL = "<consumed>"


def _thread_body(text: str, thread_id: Optional[str]) -> dict[str, Any]:
    """``{"text": ...}`` plus ``thread.name`` when replying into a thread."""
    body: dict[str, Any] = {"text": text}
    if thread_id:
        body["thread"] = {"name": thread_id}
    return body


def _card_key(chat_id: str, thread: Any) -> str:
    """Typing-card slot: one per (space, session thread). Threads of one space run concurrent
    turns, so a space-wide slot let one thread's turn patch or retire another thread's card."""
    return f"{chat_id}\x00{thread}" if isinstance(thread, str) and thread else chat_id


def _meta_card_key(chat_id: str, metadata: Any) -> str:
    """``_card_key`` from send/typing metadata: the turn's explicit thread, never the space's
    last-inbound fallback (another thread's inbound moves that)."""
    thread = next((metadata[k] for k in ("thread_id", "thread_name", "thread_ts")
                   if metadata.get(k)), None) if isinstance(metadata, dict) else None
    return _card_key(chat_id, thread)


def _event_card_key(event: MessageEvent) -> Optional[str]:
    source = event.source
    return None if source is None else _card_key(source.chat_id, getattr(source, "thread_id", None))


class SessionSpaces:
    """Whether a DM shows each conversation as its own thread (``Space.sessionState == THREAD``, set by
    "Agentic features" on the Chat app). Google documents the field on the Space resource, which events carry,
    but not that every event fills it: one that leaves it out is answered from here, with a ``spaces.get`` at
    most every ``TTL_S`` per space, so a change made in the console is noticed without a restart."""

    TTL_S, RETRY_S, TIMEOUT_S = 600.0, 30.0, 5.0

    def __init__(self, get_space: Callable[[str], Awaitable[dict[str, Any]]]) -> None:
        self._get_space = get_space
        self._known: dict[str, tuple[bool, float]] = {}  # space name → (sessions on, good until)

    async def on(self, space: dict[str, Any]) -> bool:
        name, state = space.get("name") or "", space.get("sessionState")
        if not name or (space.get("spaceType") or "DIRECT_MESSAGE") != "DIRECT_MESSAGE":
            return False
        sessions, good_until = self._known.get(name, (False, 0.0))
        ttl = self.TTL_S
        if state not in ("THREAD", "NOT_SUPPORTED"):
            if time.monotonic() < good_until:
                return sessions
            try:
                state = (await asyncio.wait_for(self._get_space(name), self.TIMEOUT_S)).get("sessionState")
            except Exception as exc:  # health: allow BLE001 -- any failure keeps the last answer; its text may carry a proxy secret
                logger.debug("[GoogleChat] session state lookup failed (%s); keeping %s", type(exc).__name__, sessions)
                state, ttl = "THREAD" if sessions else None, self.RETRY_S
        self._known[name] = (state == "THREAD", time.monotonic() + ttl)
        return state == "THREAD"


class ThreadCountStore:
    """Persisted per-(chat_id, thread_name) inbound counter driving the DM main-flow vs
    side-thread heuristic (0: Chat auto-created the thread for a top-level message; >=1:
    user engaged an existing thread). Persisted because a restart that wiped counts would
    demote active side-threads to main flow and leak context. Format
    ``{"<chat_id>": {"<thread_name>": <int>}}``; missing/corrupt resets to empty."""

    def __init__(self, path: Path):
        self._path = path
        self._counts: dict[str, dict[str, int]] = {}

    def load(self) -> None:
        """Load counts from disk; missing file → empty, corrupt JSON → empty + warn."""
        self._counts = {}
        if not self._path.exists():
            return
        try:
            raw = self._path.read_text(encoding="utf-8-sig")
            data = json.loads(raw) if raw.strip() else {}
        except (json.JSONDecodeError, OSError) as exc:
            fmt = ("[GoogleChat] thread-count store at %s is corrupt; starting fresh: %s" if isinstance(exc, ValueError)
                   else "[GoogleChat] could not read thread-count store at %s: %s")
            logger.warning(fmt, self._path, exc)
            return
        # Anything off-schema is dropped silently.
        for chat_id, threads in (data.items() if isinstance(data, dict) else ()):
            if isinstance(chat_id, str) and isinstance(threads, dict):
                clean = {t: c for t, c in threads.items() if isinstance(t, str) and isinstance(c, int)}
                if clean:
                    self._counts[chat_id] = clean

    def get(self, chat_id: str, thread_name: str) -> int:
        return self._counts.get(chat_id, {}).get(thread_name, 0)

    def incr(self, chat_id: str, thread_name: str) -> int:
        """Increment and write through; returns the PRE-increment value."""
        chat_counts = self._counts.setdefault(chat_id, {})
        prev = chat_counts.get(thread_name, 0)
        chat_counts[thread_name] = prev + 1
        self._save()
        return prev

    def decr(self, chat_id: str, thread_name: str) -> None:
        """Undo one :meth:`incr` for an inbound that was not admitted; never below zero."""
        chat_counts = self._counts.get(chat_id, {})
        if chat_counts.get(thread_name, 0) > 0:
            chat_counts[thread_name] -= 1
            self._save()

    def _save(self) -> None:
        """Atomic write; failure is non-fatal (in-memory counts stay consistent)."""
        from hermes_constants import mkdir_under_hermes_home
        try:
            mkdir_under_hermes_home(self._path.parent)  # a dead profile home: skipped, not recreated
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp.write_text(json.dumps(self._counts, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError as exc:
            logger.warning("[GoogleChat] could not persist thread-count store to %s: %s", self._path, exc)
