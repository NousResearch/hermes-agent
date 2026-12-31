"""SessionStore transcript I/O: SQLite append with a per-session retry queue, compression-reroute
following, FTS corruption recovery, rewrite/rewind/load. Mixin split out of ``gateway/session.py``;
bound onto ``SessionStore`` via the MRO."""

from __future__ import annotations

import contextlib
import json
import logging
import threading
import time
from gateway.session_routing_state import SessionStoreHost
from session_rules.api_content import extract_api_content_sidecar
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from gateway.session import SessionEntry

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.session")


class TranscriptReadError(RuntimeError):
    """Raised when persisted history cannot be read safely."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"transcript read failed for session {session_id}")


def _spool_dropped(session_id: str, message: dict[str, Any]):
    """Spool one evicted/undeliverable message to disk (same machinery as the shutdown flush, so it
    is replayed after DB recovery); path or None."""
    try:
        from gateway.shutdown_flush import spool_dropped_transcript_message
        return spool_dropped_transcript_message(session_id, message)
    except Exception:
        return None


# Message keys persisted only for assistant rows (None otherwise).
_ASSISTANT_ONLY_KEYS = (
    "reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items",
    "codex_message_items",
)
# Message keys bound straight to a TEXT column. A spooled message is JSON from disk, and a dict or list
# here makes sqlite refuse the whole row.
_BOUND_TEXT_KEYS = ("role", "tool_name", "tool_call_id", "reasoning", "reasoning_content", "platform_message_id")


def _bindable_text(value: Any) -> Any:
    """*value* when sqlite can bind it as is, else its JSON text (``str`` if that fails too). An int
    outside sqlite's signed 64-bit range raises OverflowError even for a TEXT column."""
    if value is None or isinstance(value, (str, float)) or (
            isinstance(value, int) and -2**63 <= value < 2**63):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


def transcript_append_kwargs(session_id: str, message: dict[str, Any], *, fallback_ts: Any = None) -> dict[str, Any]:
    """``SessionDB.append_message`` kwargs for one transcript row. The live writer and the restart
    replay of the transcript spool (gateway/shutdown_flush.py) both build rows here, so a replayed
    message lands as the row the live drain would have written. Fields are listed rather than
    splatted: a spooled message is arbitrary JSON from disk, and an unexpected key would raise and
    abort the replay. *fallback_ts* applies only to a message with no timestamp at all, because a
    truthiness test would rewrite epoch 0. Values bound straight to a TEXT column are made bindable
    (:func:`_bindable_text`), so one malformed field cannot make the row unwritable."""
    is_assistant = message.get("role") == "assistant"
    timestamp = message.get("timestamp")
    kwargs = {
        "session_id": session_id,
        "role": message.get("role", "unknown"),
        "content": message.get("content"),
        "tool_name": message.get("tool_name"),
        "tool_calls": message.get("tool_calls"),
        "tool_call_id": message.get("tool_call_id"),
        **{k: message.get(k) if is_assistant else None for k in _ASSISTANT_ONLY_KEYS},
        "platform_message_id": message.get("platform_message_id") or message.get("message_id"),
        "observed": bool(message.get("observed")),
        "timestamp": fallback_ts if timestamp is None else timestamp,
        # Exact bytes sent to the API (prompt-cache-stable replay); must survive every
        # persistence path or the next replay diverges.
        "api_content": extract_api_content_sidecar(message),
        # Presentation typing ("internal_notification" for self-injected async-delegation/background
        # notification turns, #82888). DB-only; stripped from provider-bound payloads.
        "display_kind": message.get("display_kind"),
        "display_metadata": message.get("display_metadata"),
    }
    for key in _BOUND_TEXT_KEYS:
        kwargs[key] = _bindable_text(kwargs[key])
    return kwargs


class SessionTranscriptMixin(SessionStoreHost):
    """SessionStore transcript I/O: SQLite append with a per-session retry queue,
    compression-reroute following, FTS corruption recovery, rewrite/rewind/load."""

    _MAX_PENDING_PER_SESSION = 200  # in-memory pending messages per session (DB broken)
    # Cooldown between FTS5 rebuild attempts (see _rebuild_fts_once); avoids permanently
    # disabling recovery after one failed attempt while still avoiding a rebuild storm against
    # a database that is corrupt on every write.
    _FTS_REBUILD_COOLDOWN_SECONDS = 300
    # Consecutive transcript-append failures for one session before escalating from WARNING to
    # ERROR (see _append_to_transcript_serialized); a session stalled past this many attempts is
    # no longer a transient blip and needs operator attention.
    _TRANSCRIPT_APPEND_FAILURE_ESCALATION_THRESHOLD = 3

    def _compression_tip_for_session_id(
        self, session_id: Optional[str], *, session_key: Optional[str] = None,
    ) -> Optional[str]:
        """Latest compression continuation for *session_id* (heals a mapping left pointing at a
        compressed parent by a restart or failed send)."""
        store = (
            self._persistence_for_key(session_key)
            if session_key else self._persistence_for_session_id(session_id)
        ) if session_id else None
        if store is None:
            return session_id
        try:
            return store.lineage.tip(session_id) or session_id
        except Exception:
            logger.debug("Compression-tip lookup failed for session %s", session_id, exc_info=True)
            return session_id

    def _heal_compression_tip_locked(
        self, entry: SessionEntry, original_session_id: Optional[str],
        canonical_session_id: Optional[str]) -> bool:
        """Rewrite *entry* to the compression continuation if stale. Lock held."""
        if not original_session_id or not canonical_session_id:
            return False
        if entry.session_id != original_session_id or canonical_session_id == original_session_id:
            return False
        logger.info(
            "SessionStore healed compressed session mapping: %s -> %s", entry.session_id,
            canonical_session_id)
        entry.session_id = canonical_session_id
        return True

    def advance_compression_session(
        self, session_key: str, expected_session_id: str, target_session_id: str,
    ) -> Optional[SessionEntry]:
        """CAS-advance one route along an already-verified compression lineage. Unlike
        ``switch_session`` this never ends/reopens SQLite rows (the compression transaction owns
        that). ``None`` means the route moved after the caller's snapshot (e.g. /new) — caller
        must fail closed."""
        if not session_key or not expected_session_id or not target_session_id:
            return None
        self._ensure_loaded()
        with self._lock:
            entry = self._entries.get(session_key)
            if entry is None:
                return None
            if entry.session_id == target_session_id:
                return entry
            if not self._heal_compression_tip_locked(entry, expected_session_id, target_session_id):
                return None  # route moved (session_id != expected) or nothing to heal
            save = self._routing_save_locked(session_key)  # bookkeeping: ``updated_at`` stays
        self._persist_routing_data(*save)
        return entry

    def _move_transcript_state(self, old: str, new: Optional[str]) -> None:
        """Profile *old* is now called *new* (None: deleted): its unsaved rows and their bookkeeping follow.
        Drain lock held, so no append is between looking up its owner and using it."""
        def follow(state: dict[str, Any]) -> None:
            for queue_id in list(state):
                profile, session_id = self._split_queue_id(queue_id)
                if profile == old:
                    value = state.pop(queue_id)
                    if new is not None:
                        state[self._profile_queue_id(session_id, new)] = value

        with self._transcript_retry_lock:
            follow(self._dirty_transcripts)
            follow(self._transcript_append_failures)
            follow(self._transcript_reroutes)
            spooled = dict.fromkeys(self._lazy("_spooled_drop_sessions", set))
            follow(spooled)
            self._spooled_drop_sessions = set(spooled)
        self._profile_home_cache.pop(old, None)

    def _get_transcript_drain_lock(self):
        """Return the lock that serializes pending-queue drain boundaries."""
        return self._lazy("_transcript_drain_lock", threading.RLock)

    def append_to_transcript(self, session_id: str, message: dict[str, Any], skip_db: bool = False) -> None:
        """Serialize transcript draining across queue migration boundaries. A session with no usable
        store is NOT skipped: the write is queued and counted like any other failed append, so a
        dead/unopenable state.db escalates and spools instead of dropping turns silently
        (#114266)."""
        if skip_db:
            return
        with self._get_transcript_drain_lock():
            owner_key = self._owner_key_for_session_id(session_id)
            self._append_to_transcript_serialized(self._follow_reroutes(session_id, owner_key), message, owner_key)

    def _follow_reroutes(self, session_id: str, owner_key: Optional[str] = None) -> str:
        """Follow the owning profile's compression reroute chain (cycle-guarded)."""
        reroutes = self._lazy("_transcript_reroutes", dict)
        owner_key = owner_key or self._owner_key_for_session_id(session_id)
        seen = set()
        while (queue_id := self._transcript_queue_id(session_id, owner_key)) in reroutes and queue_id not in seen:
            seen.add(queue_id)
            session_id = reroutes[queue_id]
        return session_id

    def _spool_for_owner(self, session_id: str, message: dict[str, Any], owner_key: Optional[str]):
        """``_spool_dropped`` into the owning profile's home; None (not spooled) when it has none."""
        try:
            with self._owner_home_scope(owner_key):
                return _spool_dropped(session_id, message)
        except Exception:
            logger.debug("No spool home for the transcript of %s", session_id, exc_info=True)
            return None

    def _enqueue_transcript_message(
        self, session_id: str, message: dict[str, Any], owner_key: Optional[str]) -> list:
        """Queue *message* (retry lock held); evicts + spools the oldest past the cap."""
        queue_id = self._transcript_queue_id(session_id, owner_key)
        pending = self._dirty_transcripts.setdefault(queue_id, [])
        pending.append(dict(message))
        # Cap pending messages per session to avoid unbounded memory growth when the DB is persistently
        # broken. Spool the evicted oldest message to the on-disk pending spool (same machinery
        # flush_pending_to_file uses at shutdown) so a runtime cap rotation does not silently discard it
        # (#78182); it is replayed on the next successful transcript flush. A profile with no home has
        # no spool to rotate into, so its rows all stay in memory until the home resolves.
        if len(pending) > self._MAX_PENDING_PER_SESSION and not self._home_unresolved(owner_key):
            spool_path = self._spool_for_owner(session_id, pending.pop(0), owner_key)
            if spool_path is not None:
                self._lazy("_spooled_drop_sessions", set).add(queue_id)
                logger.warning(
                    "Session DB transcript pending queue full for %s (cap=%d); spooled oldest "
                    "message to %s for replay after DB recovery", session_id,
                    self._MAX_PENDING_PER_SESSION, spool_path)
            else:
                logger.warning(
                    "Session DB transcript pending queue full for %s (cap=%d); dropping oldest "
                    "message to make room (on-disk spool unavailable)", session_id,
                    self._MAX_PENDING_PER_SESSION)
        return pending

    def _divert_transcript_after_db_replaced(
        self, session_id: str, queue_id: str, owner_key: Optional[str], exc: Exception
    ) -> None:
        """Stop SQLite writes on a replaced/quarantined handle and divert the backlog to the on-disk
        spool + JSONL fallback: retrying cannot succeed and the FTS rebuild must never run here."""
        logger.error(
            "Session DB refused further writes on this handle for %s (%s); stopping SQLite writes "
            "and diverting pending transcripts to the on-disk fallback: %s", session_id,
            type(exc).__name__, exc)
        with self._transcript_retry_lock:
            remaining = list(self._dirty_transcripts.get(queue_id, []))
            self._dirty_transcripts.pop(queue_id, None)
            self._transcript_append_failures.pop(queue_id, None)
        for dropped in remaining:
            if self._spool_for_owner(session_id, dropped, owner_key) is None:
                logger.warning("pending fallback failed for replaced state.db transcript on %s", session_id)
        try:
            from hermes_constants import get_hermes_home
            from session_rescue import divert_session_transcript_jsonl
            with self._owner_home_scope(owner_key):
                divert_session_transcript_jsonl(session_id, remaining, sessions_dir=get_hermes_home() / "sessions")
        except Exception:
            logger.warning(
                "JSONL divert failed for replaced state.db transcript on %s", session_id,
                exc_info=True)

    def _live_compression_child(self, session_id: str, owner_key: Optional[str]) -> str:
        """Transitive compression tip of *session_id* if it is a different, still-live row, else ""
        (a depth-1 lookup misses multi-hop lineages). Uses the PARENT's proven owner handle: the
        child's id is unpublished until its write succeeds, so a by-id lookup would hit the ambient
        store."""
        owner = self._persistence_for_key(owner_key)
        tip = owner.lineage.tip(session_id) if owner is not None else None
        if tip and tip != session_id:
            tip_row = owner.sessions.get(tip)
            if tip_row is not None and tip_row.ended_at is None:
                return str(tip)
        return ""

    def _migrate_transcript_queue_to_child(
        self, queue_id: str, child_id: str, child_queue_id: str, pending: list, msg
    ) -> list:
        """Move the retry queue + failure counter from parent to child and record the reroute (retry
        lock held); returns the child's pending list. Older parent backlog must precede messages
        already queued directly on the child; routing is published only AFTER the queue moved
        (caller), so new child writes cannot bypass older parent backlog."""
        if pending and pending[0] is msg:
            pending.pop(0)
        existing_child_pending = self._dirty_transcripts.get(child_queue_id, [])
        if pending:
            pending.extend(existing_child_pending)
            self._dirty_transcripts[child_queue_id] = pending
        elif existing_child_pending:
            pending = existing_child_pending
        self._dirty_transcripts.pop(queue_id, None)
        previous_failures = self._transcript_append_failures.pop(queue_id, 0)
        if previous_failures:
            self._transcript_append_failures[child_queue_id] = max(
                previous_failures, self._transcript_append_failures.get(child_queue_id, 0))
        self._transcript_reroutes[queue_id] = child_id
        return pending

    def _publish_transcript_reroute(
        self, session_id: str, child_id: str, owner_key: Optional[str] = None) -> None:
        """Repoint the owning profile's routes at the compression child and save (index authoritative
        again). Another profile's route on the same id keeps its own, uncompressed session."""
        self._ensure_loaded()
        queue_id = self._transcript_queue_id(session_id, owner_key)
        with self._lock:
            repointed = [key for key, entry in self._entries.items() if entry.session_id == session_id
                         and self._transcript_queue_id(session_id, key) == queue_id]
            for key in repointed:
                self._entries[key].session_id = child_id
            save = self._routing_save_locked(*repointed)
        self._persist_routing_data(*save)
        self._session_owner_hints.pop(child_id, None)

    def _append_to_transcript_serialized(
        self, session_id: str, message: dict[str, Any], owner_key: Optional[str]) -> None:
        """Append a message to a session's transcript (SQLite), draining the per-session retry
        queue.

        Args: skip_db: When True, skip the SQLite write. Used when the agent already persisted messages to
        SQLite via its own _flush_messages_to_session_db(), preventing the duplicate-write bug (#860).
        """
        with self._transcript_retry_lock:
            pending = self._enqueue_transcript_message(session_id, message, owner_key)
            msg = pending[0]
        queue_id = self._transcript_queue_id(session_id, owner_key)

        def _ack_head() -> bool:
            """Pop the acknowledged head (retry lock held). True if queue drained."""
            if pending and pending[0] is msg:
                pending.pop(0)
            if not pending:
                self._dirty_transcripts.pop(queue_id, None)
                self._transcript_append_failures.pop(queue_id, None)
                return True
            return False

        # DB write outside the retry lock so other sessions can append.
        while True:
            try:
                # Spooled backlog (cap eviction, a stalled session, a boot hold-back) is older than
                # ``msg``: replay it first. While any of it stays on disk ``msg`` stays queued, since
                # writing it now would give it a lower row id than that backlog for good. The replay's
                # own error is raised so the repair/divert handling below still classifies it.
                spool_exc = self._drain_spooled_drops(session_id, owner_key)
                if spool_exc is not None:
                    raise spool_exc
                self._append_transcript_message(session_id, msg, owner_key)
            except Exception as exc:
                from persistence.core.errors import CompressionClosed, StoreQuarantined, StoreReplaced
                if isinstance(exc, (StoreReplaced, StoreQuarantined)):
                    self._divert_transcript_after_db_replaced(session_id, queue_id, owner_key, exc)
                    return
                if isinstance(exc, CompressionClosed):
                    # Adopt only a different, still-live compression tip, else fail closed.
                    child_id = self._live_compression_child(session_id, owner_key)
                    if child_id:
                        # Record the child's owner BEFORE writing to it (the reroute is published
                        # only after the write succeeds — load-bearing for backlog order).
                        if owner_key:
                            self._session_owner_hints[child_id] = owner_key
                        try:
                            self._append_transcript_message(child_id, msg, owner_key)
                        except Exception as reroute_exc:
                            exc = reroute_exc
                        else:
                            child_queue_id = self._transcript_queue_id(child_id, owner_key)
                            with self._transcript_retry_lock:
                                pending = self._migrate_transcript_queue_to_child(
                                    queue_id, child_id, child_queue_id, pending, msg)
                                queue_id = child_queue_id
                            self._publish_transcript_reroute(session_id, child_id, owner_key)
                            if not pending:
                                return
                            msg = pending[0]
                            session_id = child_id
                            continue
                    else:
                        # Permanent routing invariant failure, not a transient outage: drop it so it
                        # cannot poison later writes.
                        with self._transcript_retry_lock:
                            _ack_head()
                        logger.error(
                            "Session DB transcript append rejected for compression-ended %s with "
                            "no unique live child; not retrying", session_id)
                        return
                if self._is_fts_corruption_error(exc) and self._rebuild_fts_once(owner_key):
                    continue  # repaired: drain the older spool again, then ``msg``; the cooldown bounds this
                with self._transcript_retry_lock:
                    failures = self._transcript_append_failures.get(queue_id, 0) + 1
                    self._transcript_append_failures[queue_id] = failures
                if failures >= self._TRANSCRIPT_APPEND_FAILURE_ESCALATION_THRESHOLD:
                    spooled = self._spool_stalled_backlog(session_id, queue_id, owner_key)
                    logger.error(
                        "Session DB transcript append failed for %s (failure_count=%d, "
                        "pending=%d, spooled_to_disk=%d); session is stalled and needs operator "
                        "attention: %s", session_id, failures, len(pending), spooled, exc)
                else:
                    logger.warning(
                        "Session DB transcript append failed for %s (failure_count=%d, pending=%d); "
                        "will retry: %s", session_id, failures, len(pending), exc)
                return
            else:
                with self._transcript_retry_lock:
                    queue_empty = _ack_head()
                    if not queue_empty:
                        msg = pending[0]
                if queue_empty:
                    return
                continue

    def _spool_stalled_backlog(self, session_id: str, queue_id: str, owner_key: Optional[str]) -> int:
        """Move a stalled session's in-memory backlog (oldest first) to the on-disk pending spool so
        a crash/restart during the outage no longer loses it (#114266): ``recover_pending_to_db``
        replays it at boot, ``_drain_spooled_drops`` before the next live write. Stops at the first
        spool failure so order holds; whatever stays in memory remains under the cap."""
        with self._transcript_retry_lock:
            pending = self._dirty_transcripts.get(queue_id, [])
            backlog = list(pending)
        spooled = 0
        for message in backlog:
            if self._spool_for_owner(session_id, message, owner_key) is None:
                break
            spooled += 1
        if spooled:
            with self._transcript_retry_lock:
                self._lazy("_spooled_drop_sessions", set).add(queue_id)
                del pending[:spooled]
                if not pending:
                    self._dirty_transcripts.pop(queue_id, None)
        return spooled

    def _drain_spooled_drops(self, session_id: str, owner_key: Optional[str]) -> Exception | None:
        """Replay cap-dropped spooled transcript messages after DB recovery; return the replay
        failure while some of them are still on disk, else None. Best-effort: replay failures keep
        the spool files for the next successful flush; nothing here may raise."""
        spooled_sessions = getattr(self, "_spooled_drop_sessions", None)
        queue_id = self._transcript_queue_id(session_id, owner_key)
        if not spooled_sessions or queue_id not in spooled_sessions:
            return None
        failures: list[Exception] = []

        def replay(message: dict[str, Any]) -> None:
            try:
                self._append_transcript_message(session_id, message, owner_key)
            except Exception as exc:
                failures.append(exc)
                raise

        try:
            from gateway.shutdown_flush import drain_transcript_spool
            # Inside an outage the append that follows logs/escalates the same failure; the
            # replay attempt is only the order-preserving probe, so its failure stays at DEBUG.
            with self._transcript_retry_lock:
                known_failing = bool(self._transcript_append_failures.get(queue_id))
            with self._owner_home_scope(owner_key):
                _replayed, remaining = drain_transcript_spool(
                    session_id, replay, db_known_failing=known_failing)
            if not remaining:
                with self._transcript_retry_lock:
                    spooled_sessions.discard(queue_id)
                return None
            return failures[-1] if failures else RuntimeError(
                f"older spooled transcript rows for {session_id} still pending")
        except Exception as exc:
            logger.warning("Failed to drain transcript spool for %s: %s", session_id, exc)
            return None

    def mark_spooled_drop_sessions(self, session_ids, profile: Optional[str] = None) -> None:
        """Have each session's next transcript write drain the on-disk spool first. Boot recovery marks
        the sessions it held back, so their next live row cannot land ahead of those files. *profile*
        is the one whose home holds the files (None: the launch home's default sessions)."""
        if not session_ids:
            return
        with self._transcript_retry_lock:
            self._lazy("_spooled_drop_sessions", set).update(
                self._profile_queue_id(session_id, profile) for session_id in session_ids)

    def _append_transcript_message(
        self, session_id: str, message: dict[str, Any], owner_key: Optional[str] = None) -> None:
        """Write one transcript row to *owner_key*'s store. Caller handles retry queuing."""
        store = self._persistence_for_key(owner_key) if owner_key else self._persistence_for_session_id(session_id)
        if store is None:
            # Named profile with no resolvable home yet: defer (caller queues) instead of writing
            # into the ambient store.
            raise RuntimeError(
                f"no owning session store for {session_id}; deferring transcript write")
        from persistence.conversation.messages import NewMessage
        fields = transcript_append_kwargs(session_id, message)
        del fields["session_id"]
        store.messages.append(session_id, NewMessage(**fields))

    @staticmethod
    def _is_fts_corruption_error(exc: Exception) -> bool:
        """True only when the failure is provably scoped to the FTS index. A bare SQLITE_CORRUPT
        can mean structural B-tree damage; only errors naming ``messages_fts`` or classified as FTS-scoped
        (``SearchIndexCorrupt``) may authorize the one-shot
        rebuild-and-retry; everything else takes the retry path.

        A generic ``database disk image is malformed`` (bare SQLITE_CORRUPT) can mean structural damage to
        canonical B-trees, not just the FTS shadow tables — treating it as FTS-only here made the store
        rebuild the index and retry transcript writes against a structurally corrupt database (#97940).
        """
        if "messages_fts" in str(exc).lower():
            return True
        from persistence.core.errors import SearchIndexCorrupt
        return isinstance(exc, SearchIndexCorrupt)

    def _rebuild_fts_once(self, owner_key: Optional[str] = None) -> bool:
        """Attempt FTS5 ``rebuild``, at most once per ``_FTS_REBUILD_COOLDOWN_SECONDS`` window;
        True if any index was rebuilt.

        A permanent one-shot flag meant a single rebuild failure (e.g. a transient WAL
        split-brain guard hit) permanently disabled recovery for the life of the process, even
        though later corruption on the same store could be fixable. Retrying on a cooldown lets
        the store try again after the underlying condition (e.g. a foreign holder) has likely
        cleared, without hammering a database that is corrupt on every write.
        """
        now = time.monotonic()
        last_attempt = self._fts_rebuild_last_attempt_at
        if last_attempt is not None and (now - last_attempt) < self._FTS_REBUILD_COOLDOWN_SECONDS:
            return False
        # The store whose append failed, not the one of whichever profile's scope is bound.
        store = self._persistence_for_key(owner_key) if owner_key else self._scoped_persistence()
        if store is None or not store.capabilities.full_text_search:
            return False
        self._fts_rebuild_last_attempt_at = now
        # WAL split-brain guard: the rebuild answers 0 while a foreign process holds state.db.
        try:
            rebuilt = store.search.rebuild_search_index()
        except Exception as exc:
            logger.warning("Session DB FTS rebuild failed: %s", exc)
            return False
        finally:  # from its end: the writer retries at once, and a long rebuild must not use the cooldown up
            self._fts_rebuild_last_attempt_at = time.monotonic()
        if rebuilt:
            logger.warning("Rebuilt %d Session DB FTS index(es) after append corruption", rebuilt)
        return rebuilt > 0

    def _clear_dirty_transcript(self, session_id: str, owner_key: Optional[str] = None) -> None:
        """Drop the owning profile's queued pending messages so a rewrite/rewind doesn't re-insert them."""
        queue_id = self._transcript_queue_id(session_id, owner_key or self._owner_key_for_session_id(session_id))
        with self._transcript_retry_lock:
            self._dirty_transcripts.pop(queue_id, None)
            self._transcript_append_failures.pop(queue_id, None)

    def has_platform_message_id(self, session_id: str, platform_message_id: str) -> bool:
        """Whether a message with this platform_message_id is persisted (False without a DB).

        Thin wrapper over ``messages.has_platform_message_id``. Returns False when no DB is available
        (in-memory sessions). Used by the gateway's transient-failure dedupe guard (#47237).
        """
        store = self._persistence_for_session_id(session_id)
        if not store:
            return False
        try:
            return store.messages.has_platform_message_id(session_id, platform_message_id)
        except Exception:
            logger.debug("has_platform_message_id lookup failed", exc_info=True)
            return False

    def tool_attempt_counts(self, session_id: str, message_uid: str) -> dict[str, int]:
        tip = self._compression_tip_for_session_id(self._follow_reroutes(session_id))
        store = self._persistence_for_session_id(tip) if tip else None
        if not tip or store is None:
            # No store to ask is "could not read", never "nothing recorded".
            raise TranscriptReadError(session_id)
        return store.messages.tool_attempt_counts(tip, message_uid)

    def shutdown_resume_has_unanswered_lifecycle_dispatch(
        self, session_id: str, turn_started_at: float,
    ) -> bool:
        """Recognize a positively recorded, unfinished direct gateway stop/restart at an interrupted turn's tail.

        This is a conservative recovery policy, not a shell security guard. Do not infer an execution
        from prompt text, historical calls, an unstarted request, or ambiguous shell/remote commands.
        Read a bounded active tail rather than materializing a potentially huge conversation at boot.
        """
        from persistence.conversation.messages import TranscriptRead
        from session_rules.turns import ordered_tool_call_uids

        tip = self._compression_tip_for_session_id(self._follow_reroutes(session_id))
        store = self._persistence_for_session_id(tip) if tip else None
        if store is None:
            return False
        try:
            rows = store.messages.read_transcript_page(
                tip, TranscriptRead(limit=32, latest=True, tool_preview_chars=1),
            ).rows
            # Observed group chatter is not a new addressed turn. A newer real message, result,
            # or assistant reply is a reason NOT to infer a dangling lifecycle operation here.
            tail = next((row for row in reversed(rows)
                         if not row.observed and row.role not in {"system", "session_meta"}), None)
            if (tail is None or tail.role != "assistant" or tail.timestamp < turn_started_at
                    or not tail.message_uid or not isinstance(tail.tool_calls, list)):
                return False
            uids = ordered_tool_call_uids(tail.tool_calls, json.loads(tail.tool_call_uids or "{}"))
            attempts = store.messages.tool_attempt_counts(tip, tail.message_uid)
            for call, uid in zip(tail.tool_calls, uids):
                if not uid or not attempts.get(uid):
                    continue
                fn = call.get("function") if isinstance(call, dict) else None
                if not isinstance(fn, dict) or fn.get("name") != "terminal":
                    continue
                args = fn.get("arguments")
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    continue
                if isinstance(args, dict) and args.get("command") in (
                    "hermes gateway stop", "hermes gateway restart",
                ):
                    return True
            return False
        except Exception:
            # Unknown is not proof of a stop. Keep normal interruption recovery and its existing
            # loop breaker when the record cannot be read.
            logger.warning("Could not inspect lifecycle dispatch for session %s", session_id, exc_info=True)
            return False

    def set_reply_footer(self, session_id: str, row_id: int, footer: str) -> bool:
        """Keep the runtime footer on the reply's stored row (display metadata, never replayed to the
        model). False when that row is not a live row of the session or the store refused."""
        store = self._persistence_for_session_id(session_id)
        if not store:
            return False
        try:
            return store.messages.merge_message_display_metadata(
                session_id, row_id, display_kind=None, display_metadata={"runtime_footer": footer})
        except Exception:
            logger.debug("Could not store the runtime footer of row %s", row_id, exc_info=True)
            return False

    def transcript_tail_role(self, session_id: str) -> Optional[str]:
        """Role of the newest live conversation row on the route ``load_transcript`` reads (``None``
        when empty, no DB, or the read fails — the boundary write would fail the same way)."""
        resolved_id = self._compression_tip_for_session_id(self._follow_reroutes(session_id))
        if not resolved_id:
            return None
        session_id = resolved_id
        store = self._persistence_for_session_id(session_id)
        if not store:
            return None
        try:
            return store.messages.latest_conversation_role(session_id)
        except Exception:
            logger.debug("transcript tail lookup failed for %s", session_id, exc_info=True)
            return None

    def rewrite_transcript(
        self, session_id: str, messages: list[dict[str, Any]], active_only: bool = False,
        reject_active_turn_lease: bool = False) -> bool:
        """Replace a session's transcript (/retry, /compress). DESTRUCTIVE by default:
        ``active_only=False`` DELETEs every row incl. soft-archived compaction history (pass
        ``active_only=True`` for sessions that may carry archived rows: the live rows it drops are marked
        removed, so an archived or parent copy of a retried message is not shown again). True when the write lands
        or there is no DB, False on failure — callers committing a destructive change on top
        (/compress repointing) must check it. ``reject_active_turn_lease`` is for user-initiated
        rewrites that do not own the cross-process turn lease."""
        store = self._persistence_for_session_id(session_id)
        if not store:
            return True
        from persistence.conversation.messages import NewMessage, ReplaceMode
        with self._get_transcript_drain_lock():
            try:
                # Even when the current agent doesn't "own" persistence, the session on disk may already
                # carry compaction-archived rows — e.g. after a model switch or a /restore, both of which
                # mint a fresh agent with _session_db_created=False (so the check above is False) yet leave
                # the durable archived transcript in place. A full-history replace would DELETE those
                # archived rows just like the owned-agent case. Guard against it by replacing ONLY the live
                # (active=1) set unconditionally: on a fresh create/fork every row is active=1, so
                # active-only replace is behaviorally identical to the full replace — and when archived rows
                # DO exist they survive. An existence probe here (has_archived_messages) would fail OPEN
                # into the destructive replace on any DB error and can race a concurrent archive_and_compact
                # — the same probe failure mode #80216's /retry fix (gateway/slash_commands.py) deliberately
                # avoids.
                from session_rules.recovery import without_projected_orphans
                durable = without_projected_orphans(messages)
                replaced = store.messages.replace_transcript(
                    session_id, [NewMessage.from_live(message) for message in durable],
                    ReplaceMode.ARCHIVE_DROPPED if active_only else ReplaceMode.DESTRUCTIVE,
                    reject_active_turn_lease=reject_active_turn_lease)
            except Exception as e:
                logger.debug("Failed to rewrite transcript in DB: %s", e)
                return False
            # Each written row's identity goes back onto its message dict, as a stored insert stamps it.
            for message, row in zip(durable, replaced.rows):
                message["message_uid"] = row.message_uid
                if row.tool_call_uids:
                    message["_tool_call_uids"] = dict(row.tool_call_uids)
                if row.tool_call_uid:
                    message["_tool_call_uid"] = row.tool_call_uid
                message["timestamp"], message["_row_id"] = row.timestamp, int(row.id)
                if row.db_row_snapshot is not None:
                    message["_db_row_snapshot"] = row.db_row_snapshot
            self._clear_dirty_transcript(session_id)
            return True

    def is_published_compression_child(self, parent_session_id: str, child_session_id: str) -> bool:
        """True when *child_session_id* is an atomically-published compression continuation of
        *parent_session_id*: ``publish_compression_child()`` wrote the handoff (plus any cloned
        foreign-tail rows) in the SAME transaction that ended the parent with
        ``end_reason='compression'``, so the child transcript is already durable on disk.

        Rewriting such a child is redundant AND destructive: the in-memory handoff lacks the rows
        cloned during publication, and a failed rewrite reports a false "failed to persist
        compressed transcript" over a committed compression. Fails open (False) on any DB error so
        callers fall back to the rewrite."""
        if not parent_session_id or not child_session_id:
            return False
        # The child id is not routed yet; the parent is, and it was ended in the same publish transaction.
        store = self._persistence_for_session_id(parent_session_id)
        if store is None:
            return False
        try:
            child = store.sessions.get(child_session_id)
            if not child or child.parent_session_id != parent_session_id:
                return False
            if not store.lineage.is_compression_child(child):
                return False
            return store.messages.active_watermark(child_session_id).last_active is not None
        except Exception:
            logger.debug("published-compression-child probe failed for %s", child_session_id, exc_info=True)
            return False

    def persist_rotated_compression_child(
            self, parent_session_id: str, child_session_id: str, messages: list[dict[str, Any]]) -> bool:
        """Make a rotated compression child durable before the live entry is repointed: a published
        child already is, anything else gets *messages* written by the destructive rewrite."""
        return (self.is_published_compression_child(parent_session_id, child_session_id)
                or self.rewrite_transcript(child_session_id, messages))

    def has_input_owner(self, session_id: str, owner: str) -> bool:
        """Find this accepted input on the canonical live continuation and its ancestors.

        Content and unrelated writers cannot establish ownership. Query only existence;
        compaction archives can contain many megabytes that replay never needs to load.
        """
        try:
            current = self._follow_reroutes(session_id)
            store = self._persistence_for_session_id(current)
            current = store.lineage.tip(current) or current
            seen = set()
            while current and current not in seen:
                seen.add(current)
                if store.messages.has_gateway_input_owner(current, owner):
                    return True
                row = store.sessions.get(current)
                if not row or not store.lineage.is_compression_child(row):
                    break
                current = row.parent_session_id
            return False
        except Exception as e:
            raise TranscriptReadError(session_id) from e

    def live_input_row(self, session_id: str, owner: str) -> Optional[tuple[str, int]]:
        """``(live session id, row id)`` of this accepted input's ACTIVE user row on the canonical
        live continuation (a compression child the entry has not caught up with included), or
        ``None`` when no active row carries it. Refusal cleanup targets this exact row: the newest
        user turn may be an earlier exchange (an internal notification's row is not one) or a
        mid-turn correction."""
        current = self._follow_reroutes(session_id)
        store = self._persistence_for_session_id(current)
        if not store:
            return None
        current = store.lineage.tip(current) or current
        row_id = store.messages.gateway_input_owner_row(current, owner)
        return None if row_id is None else (current, row_id)

    def load_transcript(self, session_id: str, *, repair_alternation: bool = True) -> list[dict[str, Any]]:
        """Load all messages from a session's transcript (state.db is canonical). Reads follow the
        same routing writes use — the in-memory reroute map, then the durable compression tip —
        otherwise the transcript "vanishes" while every message sits under the child.

        ``repair_alternation`` (default) heals a durable user;user wedge once for live replay. The restart
        resume note passes False: that repair prunes the unanswered tool calls the note has to name."""
        if not self._persistence_for_session_id(session_id):
            return []
        session_id = self._follow_reroutes(session_id)
        with contextlib.suppress(Exception):
            # Durable successor survives restart; the reroute map doesn't.
            store = self._persistence_for_session_id(session_id)
            session_id = store.lineage.tip(session_id) or session_id
        try:
            from persistence.conversation.messages import ConversationRequest
            store = self._persistence_for_session_id(session_id)
            return [m.as_openai_message() for m in store.messages.read_conversation(
                session_id, ConversationRequest(repair_alternation=repair_alternation))]
        except Exception as e:
            # Empty history is valid data; a failed canonical read is not — live-replay callers
            # must fail closed, not start from [].
            logger.error(
                "Transcript read failed for session %s; refusing to treat the conversation as "
                "empty: %s", session_id, e, exc_info=True)
            raise TranscriptReadError(session_id) from e

    def retain_refused_turn_for_display(
        self, session_id: str, *, notice: str, boundary_row_id: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Take the newest (safety-refused) user turn out of the MODEL context — exactly as
        :meth:`rewind_session` does — while KEEPING the user's message visible in the chat as a
        greyed refused notice (``messages.retain_refused_turn_for_display``). The owner (gateway /
        Bot Chat) calls this after the turn lease releases. ``boundary_row_id`` is the refused run's
        original durable boundary (captured by the refusal handler); without it the target is guessed
        from the newest user turn. Returns ``{\"retained\": True}`` on success, or ``None`` (no DB / no
        rewindable turn / persistence failure); best-effort, so a refusal never crashes turn teardown.
        """
        store = self._persistence_for_session_id(session_id)
        if not store:
            return None
        with self._get_transcript_drain_lock():
            try:
                retained = store.messages.retain_refused_turn_for_display(
                    session_id, notice=notice, boundary_row_id=boundary_row_id)
            except Exception as e:  # health: allow BLE001 -- best-effort; a refusal must never crash teardown
                logger.debug("retain_refused_turn_for_display: failed: %s", e)
                return None
            if not retained:
                return None
            self._clear_dirty_transcript(session_id)
            return {"retained": True}

    def rewind_session(
        self, session_id: str, n: int = 1, *, require_retryable_composite: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Back up ``n`` user turns via soft-delete (``active=0``), mirroring CLI ``/undo [N]``.
        Returns ``{"rewound_count", "turns_undone", "target_text", "undo_since"}`` or ``None`` (no DB / no rewindable
        turn / persistence failure); ``n`` clamps to the oldest user turn. ``require_retryable_composite``
        is the gateway ``/retry`` guard: the selected turn must be a composite carrier whose live payload
        is losslessly replayable as text — that replay-policy ``ValueError`` propagates so /retry can
        explain why the carrier is unsafe."""
        store = self._persistence_for_session_id(session_id)
        if not store:
            return None
        from persistence.conversation.messages import RewindTargetUnavailable
        with self._get_transcript_drain_lock():
            try:
                outcome = store.messages.rewind_user_turn(
                    session_id, -max(n, 1), require_retryable=require_retryable_composite,
                    require_composite=require_retryable_composite)
            except RewindTargetUnavailable as e:
                logger.debug("rewind_session: %s", e)
                return None
            except ValueError:
                raise
            except Exception as e:
                logger.debug("rewind_session: rewind failed: %s", e)
                return None
            self._clear_dirty_transcript(session_id)
            # The removed turn may hold the result an "unchanged" stub points at.
            from agent.tool_guardrails import _reset_read_dedup_caches
            _reset_read_dedup_caches(session_id, session_id=session_id)
            from agent.checkpoints.undo_hint import undo_span_start
            return {"rewound_count": outcome.rewound_count, "turns_undone": outcome.turns_undone,
                    "target_text": outcome.live_text,
                    "undo_since": undo_span_start(outcome.live_view.get("timestamp"), outcome.prefix)}
