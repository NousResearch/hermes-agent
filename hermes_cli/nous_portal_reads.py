"""Which Nous portal account read is current, for every reader and writer in this process.

``hermes_cli.nous_account`` stamps and publishes each answered account request here, whoever asked for it.
``hermes_cli.nous_billing`` invalidates here once the portal confirms a change. ``session.usage`` polls through
``PortalReads.poll``, so many sessions share one request and none is served a read that is known to be stale.
``PortalReads.last`` is the one snapshot behind ``nous_account.cached_nous_portal_account_info``. One rule,
``_overtaken``, decides under one lock what may be joined, kept and served.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Optional

_MAX_ACCOUNTS = 16
_UNANSWERED = object()  # the content of a read in flight: it agrees with nothing


@dataclass(frozen=True)
class PortalRead:
    """Where an account snapshot came from."""

    identity: str  # the portal and token owner the request was sent for; never the token itself
    stored_token_only: bool
    generation: int  # from ``PortalReads.begin``, taken when the request was sent
    content: Any  # what the portal said, comparable between reads


@dataclass(frozen=True)
class _Kept:
    read: PortalRead
    ended: float
    account: Any


@dataclass
class _Account:
    newest: PortalRead  # the latest-sent answered read, in either mode
    kept: dict[bool, _Kept] = field(default_factory=dict)  # by ``stored_token_only``: modes never share a snapshot


@dataclass(frozen=True)
class _Running:
    generation: int  # taken when it was started, so before its request was sent; also tells it from a later one
    began: float
    future: Future[Any]


class PortalReads:
    def __init__(self, max_accounts: int = _MAX_ACCOUNTS) -> None:
        self.max_accounts = max_accounts
        self._lock = threading.Lock()
        self._generation = 0
        self._floor = 0  # reads sent up to here predate a confirmed change
        self._evicted = 0  # newest generation dropped for room: an older read must not bring its account back
        self._accounts: dict[str, _Account] = {}
        self._running: dict[tuple[str, bool], _Running] = {}
        self._last: Optional[tuple[str, _Kept]] = None  # with its caller's cache key

    def begin(self) -> int:
        """The generation of a request that is about to be sent."""
        with self._lock:
            return self._next_generation()

    def _next_generation(self) -> int:
        self._generation += 1
        return self._generation

    def publish(self, read: PortalRead, account: Any, *, cache_key: Optional[str] = None) -> None:
        """An account request was answered. A snapshot this shows to be out of date, in either read mode, goes.
        One that says the same stays, so pollers in both modes do not keep evicting each other. With a
        *cache_key* the answer also becomes ``last``, unless that is a later read of the same account."""
        with self._lock:
            if self._obsolete(read):
                return
            answer = _Kept(read, time.monotonic(), account)
            if cache_key is not None:
                last = self._last[1].read if self._last is not None else None
                if last is None or last.identity != read.identity or last.generation < read.generation:
                    self._last = (cache_key, answer)
            entry = self._accounts.get(read.identity)
            if entry is None:
                entry = self._accounts[read.identity] = _Account(read)
            elif read.generation > entry.newest.generation:
                entry.newest = read
                entry.kept = {mode: kept for mode, kept in entry.kept.items() if kept.read.content == read.content}
            mine = entry.kept.get(read.stored_token_only)
            if mine is None or mine.read.generation < read.generation:
                entry.kept[read.stored_token_only] = answer
            while len(self._accounts) > self.max_accounts:
                oldest = min(self._accounts, key=lambda identity: self._accounts[identity].newest.generation)
                self._evicted = max(self._evicted, self._accounts.pop(oldest).newest.generation)

    def invalidate(self) -> None:
        """The portal confirmed an account change. Nothing read before now is served, joined or kept. This covers
        every account: a change can reach other logins of the same organisation, and costs the rest one read."""
        with self._lock:
            self._invalidate()

    def reset(self) -> None:
        """``invalidate``, and forget ``last`` too."""
        with self._lock:
            self._invalidate()
            self._last = None

    def _invalidate(self) -> None:
        self._floor = self._generation
        self._accounts.clear()

    def last(self, *, max_age: Optional[float] = None, identity: Optional[str] = None,
             cache_key: Optional[str] = None) -> Any:
        """The last account published with a cache key, or None when it is not of *identity* or *cache_key*.
        With *max_age* it must also have ended less than that many seconds ago and not be overtaken; without,
        it is for callers that read only the plan's shape."""
        with self._lock:
            if self._last is None:
                return None
            key, kept = self._last
            if (identity is not None and kept.read.identity != identity) or (cache_key is not None and key != cache_key):
                return None
            if max_age is not None and (time.monotonic() - kept.ended >= max_age or self._obsolete(kept.read)):
                return None
            return kept.account

    def is_obsolete(self, read: PortalRead) -> bool:
        """A confirmed change, or a later read that says something else, has overtaken *read*."""
        with self._lock:
            return self._obsolete(read)

    def _obsolete(self, read: PortalRead) -> bool:
        return self._overtaken(read.identity, read.generation, read.content)

    def _overtaken(self, identity: str, generation: int, content: Any) -> bool:
        if generation <= self._floor:
            return True
        entry = self._accounts.get(identity)
        if entry is None:
            return generation < self._evicted
        return generation < entry.newest.generation and content != entry.newest.content

    def poll(self, identity: str, stored_token_only: bool, *, max_age: float, join_within: float,
             submit: Callable[[Callable[[], Any]], Future[Any]], read: Callable[[], Any]) -> tuple[Future[Any], bool]:
        """A snapshot that ended at most *max_age* seconds ago, else a read in flight that began within
        *join_within* and that no later read or confirmed change has overtaken, else *read* started with
        *submit*. The flag says that another caller's read was joined."""
        key = (identity, stored_token_only)
        with self._lock:
            now = time.monotonic()
            entry = self._accounts.get(identity)
            kept = entry.kept.get(stored_token_only) if entry is not None else None
            if kept is not None and now - kept.ended < max_age:
                remembered: Future[Any] = Future()
                remembered.set_result(kept.account)
                return remembered, False
            running = self._running.get(key)
            if running is not None and now - running.began <= join_within \
                    and not self._overtaken(identity, running.generation, _UNANSWERED):
                return running.future, True
            generation = self._next_generation()
            # The worker finishes under this lock, so it cannot do that before the read is registered.
            future = submit(partial(self._run, key, generation, read))
            self._running[key] = _Running(generation, now, future)
            return future, False

    def _run(self, key: tuple[str, bool], generation: int, read: Callable[[], Any]) -> Any:
        try:
            return read()
        finally:
            with self._lock:
                running = self._running.get(key)
                if running is not None and running.generation == generation:
                    del self._running[key]


READS = PortalReads()
