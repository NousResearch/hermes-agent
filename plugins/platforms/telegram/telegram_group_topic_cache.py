"""Managed operation leases and bounded failure isolation for optional forum metadata."""

from contextlib import contextmanager
import logging
import sqlite3
import threading

from persistence.sqlite._state.errors import StateDbReplacedError, classify_persistence_error

logger = logging.getLogger(__name__)


class GroupTopicCacheStopped(RuntimeError):
    """Disconnect fenced new cache work; only explicit connect may resume it."""


def optional_cache_action(action, fallback=None):
    """Degrade storage metadata only; identity and programming guards remain fatal."""
    try:
        return action()
    except (FileNotFoundError, sqlite3.ProgrammingError, sqlite3.IntegrityError):
        # Preserve named-profile guards, invalid SQL/bindings and violated data invariants.
        raise
    except (OSError, sqlite3.DatabaseError, StateDbReplacedError, GroupTopicCacheStopped) as exc:
        logger.warning("Telegram forum topic cache unavailable (%s/%s)", type(exc).__name__, classify_persistence_error(exc))
        return fallback


class TelegramGroupTopicCacheMixin:
    def _init_group_topic_cache(self) -> None:
        self._group_topic_db_lock = threading.Lock()
        self._group_topic_cache_epoch = 0
        self._group_topic_cache_stopped = False

    def _resume_group_topic_cache(self) -> None:
        with self._group_topic_db_lock:
            self._group_topic_cache_epoch += 1
            self._group_topic_cache_stopped = False

    def _group_topic_cache_generation(self):
        with self._group_topic_db_lock:
            if self._group_topic_cache_stopped:
                raise GroupTopicCacheStopped()
            return self._group_topic_cache_epoch

    @contextmanager
    def _group_topic_cache_operation(self):
        from persistence_assembly import open_persistence, profile_scope
        epoch = self._group_topic_cache_generation()
        with open_persistence(profile_scope(home=self._update_receipt_dir)) as store:
            with self._group_topic_db_lock:
                if self._group_topic_cache_stopped or epoch != self._group_topic_cache_epoch:
                    raise GroupTopicCacheStopped()
                if not getattr(self, "_group_topic_storage_ready", False):
                    store.routing.prepare_group_topic_storage()
                    self._group_topic_storage_ready = True
            yield store

    def _release_telegram_group_topic_cache_db(self) -> None:
        with self._group_topic_db_lock:
            self._group_topic_cache_stopped = True
            self._group_topic_cache_epoch += 1

    def _optional_group_topic_cache(self, operation, fallback=None):
        """Metadata failures never discard user input; identity/programming guards still raise."""
        def run():
            with self._group_topic_cache_operation() as db:
                return operation(db)
        return optional_cache_action(run, fallback)
