"""Managed operation leases and bounded failure isolation for optional forum metadata."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import sqlite3
import threading
from typing import Any

from persistence import STORE_FAILURES
from storage_errors import classify_persistence_error

logger = logging.getLogger(__name__)


class GroupTopicCacheStopped(RuntimeError):
    """Disconnect fenced new cache work; only explicit connect may resume it."""


_OPTIONAL_CACHE_ERRORS = (OSError, sqlite3.DatabaseError, *STORE_FAILURES, GroupTopicCacheStopped)


def optional_cache_action(action, fallback=None):
    """Degrade storage metadata only; identity and programming guards remain fatal."""
    try:
        return action()
    except (FileNotFoundError, sqlite3.ProgrammingError, sqlite3.IntegrityError):
        # Preserve named-profile guards, invalid SQL/bindings and violated data invariants.
        raise
    except _OPTIONAL_CACHE_ERRORS as exc:
        if isinstance(exc.__cause__, (sqlite3.ProgrammingError, sqlite3.IntegrityError)):
            raise
        logger.warning("Telegram forum topic cache unavailable (%s/%s)", type(exc).__name__, classify_persistence_error(exc))
        return fallback


class TelegramGroupTopicCacheMixin:
    _update_receipt_dir: Any

    def _init_group_topic_cache(self) -> None:
        self._group_topic_db_lock = threading.Lock()
        self._telegram_group_topic_cache_db: Any = None
        self._group_topic_cache_epoch = 0
        self._group_topic_cache_stopped = False

    def _ensure_group_topic_cache_state(self) -> None:
        if not hasattr(self, "_group_topic_db_lock"):
            self._init_group_topic_cache()

    def _resume_group_topic_cache(self) -> None:
        self._ensure_group_topic_cache_state()
        with self._group_topic_db_lock:
            self._group_topic_cache_epoch += 1
            self._group_topic_cache_stopped = False

    def _group_topic_cache_generation(self):
        self._ensure_group_topic_cache_state()
        with self._group_topic_db_lock:
            if self._group_topic_cache_stopped:
                raise GroupTopicCacheStopped()
            return self._group_topic_cache_epoch

    def _get_telegram_group_topic_cache_db(self):
        """Adapter-owned handle. Production DB use must ALSO hold an operation lease."""
        from persistence_assembly import open_persistence, profile_scope
        epoch = self._group_topic_cache_generation()
        with self._group_topic_db_lock:
            if self._telegram_group_topic_cache_db is not None:
                return self._telegram_group_topic_cache_db
        # Opening may block: never hold the lifecycle lock while waiting for storage/registry.
        store = open_persistence(profile_scope(home=self._update_receipt_dir), eager=True)
        with self._group_topic_db_lock:
            stale = self._group_topic_cache_stopped or epoch != self._group_topic_cache_epoch
            if not stale and self._telegram_group_topic_cache_db is None:
                self._telegram_group_topic_cache_db = store
                return store
            existing = self._telegram_group_topic_cache_db
        store.close()
        if stale:
            raise GroupTopicCacheStopped()
        return existing

    @contextmanager
    def _group_topic_cache_operation(self):
        from persistence_assembly import open_persistence, profile_scope
        epoch = self._group_topic_cache_generation()
        self._get_telegram_group_topic_cache_db()
        store = open_persistence(profile_scope(home=self._update_receipt_dir), eager=True)
        try:
            with self._group_topic_db_lock:
                if self._group_topic_cache_stopped or epoch != self._group_topic_cache_epoch:
                    raise GroupTopicCacheStopped()
            yield store
        finally:
            store.close()

    def _release_telegram_group_topic_cache_db(self) -> None:
        if not hasattr(self, "_group_topic_db_lock"):
            return
        with self._group_topic_db_lock:
            self._group_topic_cache_stopped = True
            self._group_topic_cache_epoch += 1
            store, self._telegram_group_topic_cache_db = self._telegram_group_topic_cache_db, None
        if store is not None:
            store.close()

    def _optional_group_topic_cache(self, operation, fallback=None):
        """Metadata failures never discard user input; identity/programming guards still raise."""
        if getattr(self, "_update_receipt_dir", None) is None:
            return fallback

        def run():
            with self._group_topic_cache_operation() as store:
                return operation(store)
        return optional_cache_action(run, fallback)
