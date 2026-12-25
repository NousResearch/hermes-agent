"""The bound session row's durable compressor state for ``agent.context_compressor``.

Best-effort reads and writes of the per-session values a rebuilt compressor resumes from (streaks, strike counts,
deadlines, model-config keys, the failure cooldown), through the store's interface handle when it has one, else the
store's own methods. ``ContextCompressor`` takes ``DurableStateMixin`` as a base.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Optional

from persistence.core.errors import PersistenceError

# Log-record parity with the origin module.
logger = logging.getLogger("agent.context_compressor")


# The storage interface verb each durable per-session read or write runs on a writer handle: (repository, verb).
_DURABLE_VERBS = {
    "get_compression_fallback_streak": ("lineage", "compression_fallback_streak"),
    "get_compression_ineffective_count": ("lineage", "compression_ineffective_count"),
    "get_compression_overload_streak": ("lineage", "compression_overload_streak"),
    "get_compression_recovery_deadline": ("lineage", "compression_recovery_deadline"),
    "increment_compression_overload_streak": ("lineage", "increment_compression_overload_streak"),
    "set_compression_fallback_streak": ("lineage", "set_compression_fallback_streak"),
    "set_compression_ineffective_count": ("lineage", "set_compression_ineffective_count"),
    "set_compression_overload_streak": ("lineage", "set_compression_overload_streak"),
    "set_compression_recovery_deadline": ("lineage", "set_compression_recovery_deadline"),
    "get_session_model_config_value": ("sessions", "get_model_config_value"),
    "patch_session_model_config": ("sessions", "patch_model_config"),
    "record_compression_failure_cooldown": ("messages", "record_compression_cooldown"),
    "clear_compression_failure_cooldown": ("messages", "clear_compression_cooldown"),
    "get_compression_failure_cooldown_row": ("messages", "read_compression_cooldown_snapshot"),
}


def _durable_verb(store: Any, session_db: Any, method: str) -> Any:
    """What a durable read or write named ``method`` calls: the interface verb on ``store`` (a writer handle), else
    ``session_db``'s own method (None when it has none)."""
    if store is not None:
        repository, verb = _DURABLE_VERBS[method]
        return getattr(getattr(store, repository), verb)
    return getattr(session_db, method, None)


class DurableStateMixin:
    """``ContextCompressor`` mixin: best-effort reads and writes of the bound row's durable state."""

    def _store_interface(self) -> Any:
        """The bound store's storage interface handle when it is a writer's beside it, else None."""
        from agent.agent_init_session import writer_interface
        return writer_interface(getattr(self, "_persistence", None), getattr(self, "_session_db", None))

    def _durable_read(
        self, method: str, label: str, coerce, default, *args,
        session_db: Any = None, session_id: Optional[str] = None, persistence: Any = None,
    ):
        """Best-effort read of a durable per-session value; ``default`` when unbound/unsupported/failed.
        Returns ``(found, value)``: ``found`` is False when no read happened; ``value`` is None when the
        row held a non-numeric value. ``coerce=None`` returns the stored value as is. Defaults to the bound session row; pass
        ``session_db``/``session_id`` (and the handle beside that store) to read another row (parent lineage)."""
        if session_db is None:
            session_db, persistence = getattr(self, "_session_db", None), getattr(self, "_persistence", None)
        session_id = getattr(self, "_session_id", "") if session_id is None else session_id
        from agent.agent_init_session import writer_interface
        try:
            # Resolving the verb touches the handle, which raises once its owner closed it: still no value.
            getter = _durable_verb(writer_interface(persistence, session_db), session_db, method)
            if not session_id or not callable(getter):
                return False, default
            stored = getter(session_id, *args)
            if coerce is None:  # a structured value (a JSON object), returned as stored
                return True, stored
            if isinstance(stored, (int, float, str)):
                return True, max(default, coerce(stored))
            return True, None
        except Exception as exc:  # health: allow BLE001 -- a durable read is best-effort: any failure reads as no value
            suffix = "" if isinstance(exc, (TypeError, ValueError, sqlite3.Error, PersistenceError)) else " (non-sqlite)"
            logger.debug("%s lookup failed%s: %s", label, suffix, exc)
        return False, default

    def _durable_write(self, method: str, label: str, *args) -> bool:
        """Best-effort write of a durable per-session value; True only when the write succeeded."""
        try:
            # Resolving the verb touches the handle: an engine still bound to a handle its previous owner closed
            # (a reused plugin engine before agent init rebinds it, #163284) fails this write, not the caller.
            # Class-qualified: tests bind this single method onto a bare stub.
            setter = _durable_verb(DurableStateMixin._store_interface(self), getattr(self, "_session_db", None), method)
            session_id = getattr(self, "_session_id", "")
            if not session_id or not callable(setter):
                return False
            setter(session_id, *args)
            return True
        except Exception as exc:  # health: allow BLE001 -- a durable write is best-effort: any failure reports False
            suffix = "" if isinstance(exc, (sqlite3.Error, PersistenceError)) else " (non-sqlite)"
            logger.info("%s persist failed%s: %s", label, suffix, exc)
        return False

    def _load_durable(self, attr: str, method: str, label: str, coerce, default, *args) -> None:
        """Restore ``self.<attr>`` from the bound row; a non-numeric row resets it to ``default``."""
        found, value = self._durable_read(method, label, coerce, default, *args)
        if found:
            setattr(self, attr, default if value is None else value)

    def _load_fallback_compression_streak(self) -> None:
        self._load_durable("_fallback_compression_streak", "get_compression_fallback_streak", "compression fallback streak", int, 0)

    def _persisted_timeout_streak(self) -> int:
        """1 when the bound row's last failure diagnostic is a timeout-class backoff stamp, else 0.

        ``record_timeout_failure`` persists ``backoff:<kind>:...`` and only a healthy summary clears it, so the
        stamp outlives its cooldown. A compressor rebuilt for the session (gateway turn, Desktop resume,
        restart) would otherwise start at zero and never take the deterministic stall fallback that a
        long-lived agent takes once a summary has burned a full window (#112420)."""
        found, row = self._durable_read("get_compression_failure_cooldown_row", "compression timeout streak", None, None)
        error = row.get("error") if isinstance(row, dict) else getattr(row, "error", None)
        return int(found and isinstance(error, str) and error.startswith("backoff:"))
