"""The bound session row's durable compressor state for ``agent.context_compressor``.

Best-effort reads and writes of the per-session values a rebuilt compressor resumes from (streaks, strike counts,
deadlines, model-config keys, the failure cooldown), through the store's interface handle when it has one, else the
store's own methods. ``ContextCompressor`` takes ``DurableStateMixin`` as a base.
"""

from __future__ import annotations

import logging
import sqlite3
import time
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

    def _persist_fallback_compression_streak(self) -> None:
        self._durable_write("set_compression_fallback_streak", "compression fallback streak", self._fallback_compression_streak)

    def _load_consecutive_overload_aborts(self) -> None:
        """Restore the sustained-overload budget so a fresh compressor bound to a resumed session
        inherits it (#123167 review P1; same contract as the fallback streak, #100185)."""
        self._load_durable("_consecutive_overload_aborts", "get_compression_overload_streak", "compression overload streak", int, 0)

    def _persist_consecutive_overload_aborts(self) -> None:
        self._durable_write("set_compression_overload_streak", "compression overload streak", self._consecutive_overload_aborts)

    def _reset_consecutive_overload_aborts(self) -> None:
        """Zero the sustained-overload budget and ALWAYS write the row: the in-memory count is not
        authoritative when two agents share a session, so skipping the write would let another
        agent's streak survive a success or runtime switch."""
        self._consecutive_overload_aborts = 0
        self._persist_consecutive_overload_aborts()

    def _increment_consecutive_overload_aborts(self) -> None:
        """Count one overload abort. The bound row is bumped atomically and is authoritative, so two
        agents on one session cannot lose a strike; memory-only when unbound or the row is missing."""
        found, streak = self._durable_read(
            "increment_compression_overload_streak", "compression overload streak increment", int, 0,
        )
        self._consecutive_overload_aborts = streak if found and streak else self._consecutive_overload_aborts + 1

    def _load_ineffective_compression_count(self) -> None:
        """Load the durable anti-thrash strike count so a restart never disarms a guard."""
        self._load_durable("_ineffective_compression_count", "get_compression_ineffective_count", "compression ineffective count", int, 0)

    def _persist_ineffective_compression_count(self) -> None:
        self._durable_write("set_compression_ineffective_count", "compression ineffective count", self._ineffective_compression_count)

    def _load_anti_thrash_recovery_deadline(self) -> None:
        """Compatibility read for stores predating the atomic breaker tuple (#100185)."""
        self._load_durable("_anti_thrash_recovery_deadline", "get_compression_recovery_deadline", "compression recovery deadline", float, 0.0)

    def _persist_anti_thrash_recovery_deadline(self) -> bool:
        return self._durable_write(
            "set_compression_recovery_deadline", "compression recovery deadline", self._anti_thrash_recovery_deadline,
        )

    def _breaker_verb(self, name: str) -> Any:
        store = self._store_interface()
        return getattr(store.lineage if store is not None else getattr(self, "_session_db", None), name, None)

    def _load_anti_thrash_breaker_state(self) -> bool:
        """Restore counters, deadline, and probe claim as one durable snapshot."""
        getter = self._breaker_verb("get_compression_breaker_state")
        session_id = getattr(self, "_session_id", "")
        if not session_id or not callable(getter):
            return False
        try:
            state = getter(session_id)
            self._ineffective_compression_count = max(0, int(state.get("ineffective_count", 0) or 0))
            self._fallback_compression_streak = max(0, int(state.get("fallback_streak", 0) or 0))
            self._anti_thrash_recovery_deadline = max(0.0, float(state.get("recovery_at", 0) or 0))
            self._anti_thrash_probe_until = max(0.0, float(state.get("probe_until", 0) or 0))
            self._anti_thrash_probe_token = str(state.get("probe_token", "") or "")
            # A reconstructed compressor never inherits ownership merely by
            # reading a token; ownership belongs to the winning transaction.
            self._owns_anti_thrash_probe = False
            return True
        except Exception as exc:  # health: allow BLE001 -- durable breaker lookup is best-effort
            suffix = "" if isinstance(exc, (TypeError, ValueError, sqlite3.Error, PersistenceError)) else " (non-sqlite)"
            logger.debug("compression breaker-state lookup failed%s: %s", suffix, exc)
        return False

    def _persist_anti_thrash_breaker_state(self) -> bool:
        """Persist the durable tuple in one transaction, never a half-update."""
        setter = self._breaker_verb("set_compression_breaker_state")
        session_id = getattr(self, "_session_id", "")
        if not session_id:
            return True
        if not callable(setter):
            return False
        try:
            return bool(setter(
                session_id,
                ineffective_count=self._ineffective_compression_count,
                fallback_streak=self._fallback_compression_streak,
                recovery_at=self._anti_thrash_recovery_deadline,
                probe_until=self._anti_thrash_probe_until,
                probe_token=self._anti_thrash_probe_token,
            ))
        except Exception as exc:  # health: allow BLE001 -- durable breaker persist is best-effort
            suffix = "" if isinstance(exc, (sqlite3.Error, PersistenceError)) else " (non-sqlite)"
            logger.info("compression breaker-state persist failed%s: %s", suffix, exc)
            return False

    def _arm_anti_thrash_recovery_deadline(self, *, now: Optional[float] = None, recovery_seconds: Optional[float] = None) -> bool:
        if self._anti_thrash_recovery_deadline <= 0.0 or self._owns_anti_thrash_probe:
            current = time.time() if now is None else float(now)
            window = float(getattr(self, "_ANTI_THRASH_RECOVERY_SECONDS", 900.0) if recovery_seconds is None else recovery_seconds)
            self._anti_thrash_recovery_deadline = current + window
        self._anti_thrash_probe_until = 0.0
        self._anti_thrash_probe_token = ""
        self._owns_anti_thrash_probe = False
        if callable(self._breaker_verb("set_compression_breaker_state")):
            return self._persist_anti_thrash_breaker_state()
        return self._persist_anti_thrash_recovery_deadline()

    def _clear_anti_thrash_recovery_deadline(self) -> None:
        if (
            self._anti_thrash_recovery_deadline <= 0
            and self._anti_thrash_probe_until <= 0
            and not self._anti_thrash_probe_token
        ):
            return
        self._anti_thrash_recovery_deadline = self._anti_thrash_probe_until = 0.0
        self._anti_thrash_probe_token = ""
        self._owns_anti_thrash_probe = False
        if callable(self._breaker_verb("set_compression_breaker_state")):
            self._persist_anti_thrash_breaker_state()
        else:
            self._persist_anti_thrash_recovery_deadline()

    def _release_anti_thrash_recovery_probe(self, *, now: float) -> bool:
        if not self._owns_anti_thrash_probe:
            return False
        releaser = self._breaker_verb("release_compression_recovery_probe")
        token = self._anti_thrash_probe_token
        session_id = getattr(self, "_session_id", "")
        if not session_id or not token or not callable(releaser):
            return False
        try:
            released = bool(releaser(session_id, probe_token=token, now=now))
        except Exception as exc:  # health: allow BLE001 -- probe release is best-effort on cancel
            logger.debug("compression recovery probe release failed: %s", exc)
            return False
        if released:
            self._anti_thrash_recovery_deadline = now
            self._anti_thrash_probe_until = 0.0
            self._anti_thrash_probe_token = ""
            self._owns_anti_thrash_probe = False
        return released

    def _validate_owned_anti_thrash_probe(self, *, now: float) -> bool:
        validator = self._breaker_verb("validate_compression_recovery_probe")
        session_id = getattr(self, "_session_id", "")
        if session_id and callable(validator):
            try:
                if validator(session_id, probe_token=self._anti_thrash_probe_token, now=now):
                    self._ineffective_compression_count = min(self._ineffective_compression_count, 1)
                    self._fallback_compression_streak = min(self._fallback_compression_streak, 1)
                    return True
            except Exception as exc:  # health: allow BLE001 -- failed probe validation fails closed to blocked
                logger.warning("Compression recovery ownership validation failed for session=%s: %s", session_id, exc)
        self._owns_anti_thrash_probe = False
        self._load_anti_thrash_breaker_state()
        return False

    def _claim_anti_thrash_recovery_probe(self, *, now: float, recovery_seconds: Optional[float] = None) -> Optional[bool]:
        claimer = self._breaker_verb("claim_compression_recovery_probe")
        session_id = getattr(self, "_session_id", "")
        if not session_id or not callable(claimer):
            return None
        window = float(getattr(self, "_ANTI_THRASH_RECOVERY_SECONDS", 900.0) if recovery_seconds is None else recovery_seconds)
        try:
            state = claimer(session_id, now=now, recovery_seconds=window)
        except Exception as exc:  # health: allow BLE001 -- failed probe claim fails closed to blocked
            logger.warning("Compression recovery claim failed for session=%s: %s", session_id, exc)
            return False
        self._anti_thrash_recovery_deadline = max(0.0, float(state.get("recovery_at", 0) or 0))
        self._anti_thrash_probe_until = max(0.0, float(state.get("probe_until", 0) or 0))
        self._anti_thrash_probe_token = str(state.get("probe_token", "") or "")
        if state.get("claimed"):
            self._owns_anti_thrash_probe = True
            self._ineffective_compression_count = min(self._ineffective_compression_count, 1)
            self._fallback_compression_streak = min(self._fallback_compression_streak, 1)
            return True
        self._owns_anti_thrash_probe = False
        return False
