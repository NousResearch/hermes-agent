"""Thread-safe weak-reference listener registry for live gateway work changes."""

from __future__ import annotations

import logging
import threading
import weakref
from typing import Any, Callable

logger = logging.getLogger(__name__)


class WorkChangeNotifier:
    """Broadcast in-flight work count transitions to observers outside the owner lock.

    Bound methods are held via ``WeakMethod`` so a garbage-collected ``GatewayRunner``
    drops out automatically; plain callables stay registered until ``remove()``.
    """

    def __init__(self, label: str) -> None:
        self._label = label
        self._lock = threading.Lock()
        self._entries: list[tuple[Any, bool]] = []

    def add(self, callback: Callable[[], None]) -> None:
        is_bound = getattr(callback, "__self__", None) is not None
        entry: tuple[Any, bool] = (weakref.WeakMethod(callback), True) if is_bound else (callback, False)
        with self._lock:
            self._prune_locked()
            for existing, existing_weak in self._entries:
                target = existing() if existing_weak else existing
                if target == callback:
                    return
            self._entries.append(entry)

    def remove(self, callback: Callable[[], None]) -> None:
        with self._lock:
            kept: list[tuple[Any, bool]] = []
            for existing, existing_weak in self._entries:
                target = existing() if existing_weak else existing
                if target is not None and target != callback:
                    kept.append((existing, existing_weak))
            self._entries = kept

    def notify(self) -> None:
        with self._lock:
            callbacks = self._prune_locked()
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.debug("%s listener raised; continuing", self._label, exc_info=True)

    def _prune_locked(self) -> list[Callable[[], None]]:
        live: list[Callable[[], None]] = []
        kept: list[tuple[Any, bool]] = []
        for entry, is_weak in self._entries:
            target = entry() if is_weak else entry
            if target is not None:
                live.append(target)
                kept.append((entry, is_weak))
        self._entries = kept
        return live
