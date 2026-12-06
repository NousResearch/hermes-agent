"""The bounded table every piece of an account's in-process background work lives in.

Device-code sign-ins (:mod:`hermes_cli.cloud_agents.signin`, keyed by flow) and create followers
(:mod:`hermes_cli.cloud_agents.machines`, keyed by account) are each one :class:`Table`. An entry
carries the principal it belongs to (:mod:`hermes_cli.cloud_agents.owner`) and a deadline: every
:meth:`Table.add` first sweeps entries past their deadline, refuses an owner already at its cap, and
every read by another principal answers as for no entry. The work itself ends its entry when it is
done (a settled sign-in keeps its answer briefly and stops counting against the cap, a follower is
dropped once nothing is left to follow), so the table never holds more than ``cap`` counted entries
per principal plus what has not yet reached its deadline.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Generic, Optional, TypeVar

from hermes_cli.cloud_agents import owner

T = TypeVar("T")


@dataclass(frozen=True)
class _Entry(Generic[T]):
    value: T
    owner: Optional[str]
    deadline: float


class Table(Generic[T]):
    def __init__(self, cap_per_owner: Optional[int] = None, counts: Callable[[T], bool] = lambda _value: True) -> None:
        self._entries: dict[str, _Entry[T]] = {}
        self._cap = cap_per_owner
        #: Which entries count against the cap (a settled sign-in no longer does).
        self._counts = counts
        #: Held by callers that must check and change an entry in one step.
        self.lock = threading.RLock()

    def _sweep(self, now: float) -> None:
        for key in [k for k, e in self._entries.items() if e.deadline <= now]:
            del self._entries[key]

    def has_room(self) -> bool:
        """Whether the current principal may add one more entry now."""
        with self.lock:
            self._sweep(time.monotonic())
            who = owner.current()
            return self._cap is None or sum(
                e.owner == who and self._counts(e.value) for e in self._entries.values()) < self._cap

    def add(self, key: str, value: T, deadline: float) -> bool:
        """Add *value* for the current principal; False (nothing added) when it is at its cap."""
        with self.lock:
            if not self.has_room():
                return False
            self._entries[key] = _Entry(value, owner.current(), deadline)
            return True

    def get(self, key: str) -> Optional[T]:
        with self.lock:
            entry = self._entries.get(key)
            return entry.value if entry is not None and owner.owns(entry.owner) else None

    def replace(self, key: str, value: T, deadline: Optional[float] = None) -> bool:
        """Change a present entry's value, keeping its owner and its deadline (or moving it to
        *deadline*); False when it is gone."""
        with self.lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            self._entries[key] = _Entry(value, entry.owner, entry.deadline if deadline is None else deadline)
            return True

    def update(self, key: str, change: Callable[[Optional[T]], Optional[T]], deadline: float) -> Optional[T]:
        """``change(current value or None)`` under the lock: None drops the entry, else it is stored
        (a new entry owned by the current principal, deadline extended to at least *deadline*)."""
        with self.lock:
            entry = self._entries.get(key)
            value = change(entry.value if entry is not None else None)
            if value is None:
                self._entries.pop(key, None)
            else:
                self._entries[key] = _Entry(value, entry.owner if entry else owner.current(),
                                            max(deadline, entry.deadline) if entry else deadline)
            return value

    def pop(self, key: str) -> Optional[T]:
        """Remove the current principal's entry *key*; None when there is none it may see."""
        with self.lock:
            entry = self._entries.get(key)
            if entry is None or not owner.owns(entry.owner):
                return None
            del self._entries[key]
            return entry.value

    def __contains__(self, key: str) -> bool:
        with self.lock:
            return key in self._entries

    def __len__(self) -> int:
        with self.lock:
            return len(self._entries)

    def clear(self) -> None:
        with self.lock:
            self._entries.clear()
