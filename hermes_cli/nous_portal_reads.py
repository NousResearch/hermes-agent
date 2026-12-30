"""Which Nous portal account read is current, for every reader and writer in this process.

``hermes_cli.nous_account`` stamps and publishes each answered account request here, whoever asked for it.
``hermes_cli.nous_billing`` invalidates here once the portal confirms a change. ``session.usage`` polls through
``PortalReads.poll``, so many sessions share one request and none is served a read that is known to be stale.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Optional

_MAX_ACCOUNTS = 16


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
    token: object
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

    def begin(self) -> int:
        """The generation of a request that is about to be sent."""
        with self._lock:
            self._generation += 1
            return self._generation

    def publish(self, read: PortalRead, account: Any) -> None:
        """An account request was answered. A snapshot this shows to be out of date, in either read mode, goes.
        One that says the same stays, so pollers in both modes do not keep evicting each other."""
        with self._lock:
            if self._obsolete(read):
                return
            entry = self._accounts.get(read.identity)
            if entry is None:
                entry = self._accounts[read.identity] = _Account(read)
            elif read.generation > entry.newest.generation:
                entry.newest = read
                entry.kept = {mode: kept for mode, kept in entry.kept.items() if kept.read.content == read.content}
            mine = entry.kept.get(read.stored_token_only)
            if mine is None or mine.read.generation < read.generation:
                entry.kept[read.stored_token_only] = _Kept(read, time.monotonic(), account)
            while len(self._accounts) > self.max_accounts:
                oldest = min(self._accounts, key=lambda identity: self._accounts[identity].newest.generation)
                self._evicted = max(self._evicted, self._accounts.pop(oldest).newest.generation)

    def invalidate(self) -> None:
        """The portal confirmed an account change. Nothing read before now is served, joined or kept. This covers
        every account: a change can reach other logins of the same organisation, and costs the rest one read."""
        with self._lock:
            self._floor = self._generation
            self._accounts.clear()
            self._running.clear()

    def is_obsolete(self, read: PortalRead) -> bool:
        """A confirmed change, or a later read that says something else, has overtaken *read*."""
        with self._lock:
            return self._obsolete(read)

    def _obsolete(self, read: PortalRead) -> bool:
        if read.generation <= self._floor:
            return True
        entry = self._accounts.get(read.identity)
        if entry is None:
            return read.generation < self._evicted
        return read.generation < entry.newest.generation and read.content != entry.newest.content

    def poll(self, identity: str, stored_token_only: bool, *, max_age: float, join_within: float,
             submit: Callable[[Callable[[], Any]], Future[Any]], read: Callable[[], Any]) -> tuple[Future[Any], bool]:
        """A snapshot that ended at most *max_age* seconds ago, else a read in flight that began within
        *join_within*, else *read* started with *submit*. The flag says that another caller's read was joined."""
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
            if running is not None and now - running.began <= join_within:
                return running.future, True
            token = object()
            # The worker finishes under this lock, so it cannot do that before the read is registered.
            future = submit(partial(self._run, key, token, read))
            self._running[key] = _Running(token, now, future)
            return future, False

    def _run(self, key: tuple[str, bool], token: object, read: Callable[[], Any]) -> Any:
        try:
            return read()
        finally:
            with self._lock:
                running = self._running.get(key)
                if running is not None and running.token is token:
                    del self._running[key]


READS = PortalReads()
