"""SessionStore explicit suspension, crash-recovery markers, pruning and shared clock/id helpers."""

from __future__ import annotations

import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone, UTC
from typing import TYPE_CHECKING, Any, Optional

from gateway.session_persistence import _apply_to_held_row, _held_row_entry
from gateway.session_routing_state import SessionStoreHost
from persistence.conversation.sessions import END_REASON_COMPRESSION, parse_model_config
from session_rules.session_ids import new_session_id

if TYPE_CHECKING:
    from gateway.session import SessionEntry, SessionSource

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.session")


def _now() -> datetime:
    """Return the current local time."""
    return datetime.now()


def _new_session_id(now: datetime) -> str:
    return new_session_id(now, hex_len=8)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None


def _parse_iso(value) -> Optional[datetime]:
    """``datetime.fromisoformat`` that returns None for empty/malformed input."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


# Auto-continue freshness window (1 hour) after the ``resume_pending`` mark; ``gateway/run.py``
# bridges config.yaml ``agent.gateway_auto_continue_freshness`` into the env var at startup.
_AUTO_CONTINUE_FRESHNESS_SECS_DEFAULT = 60 * 60


# Set on a delegate subagent's row a user explicitly switched a chat onto (``/resume <child> --all``,
# handoff). ``_delegate_from`` stays: it is lineage (compression continuations, the running worker's
# publish check), not a routing flag; this marker alone tells the route guard the user chose the row.
CHAT_ADOPTED_MARKER = "_chat_adopted"


def is_delegate_child_row(row: dict) -> bool:
    """A subagent's row no chat owns: never a chat's route or topic-binding target, and an explicit switch
    onto one adopts it. Marked by ``_delegate_from``, or created by a subagent (``created_source`` survives
    the peer stamp that relabels ``source``). A ``chat_owned`` row stays routable (peer recovery's
    ``_DELEGATE_CHILD_EXCLUSION_SQL`` applies the same rule, except to a ``false`` / ``null`` marker)."""
    config = parse_model_config(row.get("model_config"))
    return (bool(config.get("_delegate_from")) or row.get("created_source") == "subagent") and not chat_owned(config)


def chat_owned(config: dict) -> bool:
    """A /new continuation, or a row the user switched a chat onto: the chat's own conversation."""
    return "_reset_from" in config or bool(config.get(CHAT_ADOPTED_MARKER))


def auto_continue_freshness_window() -> float:
    """Resume-scheduler freshness window; stale automation never discards the transcript."""
    raw = os.environ.get("HERMES_AUTO_CONTINUE_FRESHNESS")
    try:
        return float(raw) if raw else float(_AUTO_CONTINUE_FRESHNESS_SECS_DEFAULT)
    except (TypeError, ValueError):
        return float(_AUTO_CONTINUE_FRESHNESS_SECS_DEFAULT)


_MAX_LINEAGE_HOPS = 32


class SessionLifecycleMixin(SessionStoreHost):
    """SessionStore explicit boundaries and crash-recovery markers."""

    def _is_session_ended_in_db(self, session_id: str, session_key: Optional[str] = None) -> bool:
        """True iff state.db says the session is gone: ended (non-null end_reason), hard-deleted
        (no row in a readable owning DB), or a delegate subagent's row (never a chat's route). No DB or a DB error -> False (same failure mode as
        ``_prune_stale_sessions_locked``). Lets routing self-heal a session finalized or deleted
        while the gateway stays alive. Store resolved from the owning profile.

        Used by ``get_or_create_session`` to self-heal at routing time: ``_prune_stale_sessions_locked``
        only runs at startup, so a session ended in the DB while the gateway stays alive (any path that
        finalizes the row without clearing sessions.json) would otherwise be reused as a live routing key
        and silently swallow every subsequent message until the next restart (#54878 — the live-gateway
        variant of #52804/FM9). A hard delete is the same shape one step further: the row is GONE, not
        merely ended, and reusing the route makes run_agent's INSERT OR IGNORE resurrect the deleted
        session with its old id (#42422) — so a missing row is treated exactly like an ended one. DB
        errors are non-fatal — never block routing on a failed lookup.
        The store is resolved from the row's owning profile rather than the ambient scope: an unscoped
        background writer keeps its own copy of the same session, and comparing against that copy reports a
        live session as ended (#66887).

        Pass *session_key* when the owning key is known but the id may have left the routing index:
        after the self-heal re-homes the key, the id has no owner and would resolve to the launch
        store, which never holds a routed profile's rows (#118862).
        """
        with self._lock:
            if session_id in self._rows_pending:
                # A route transition published this id and has not inserted/reopened its row yet
                # (a /new racing a turn that resolves the route as it finishes): healing it here
                # would hand the route back to the conversation the user just left.
                return False
        answered, row = self._owned_row(session_id, session_key)
        if not answered:
            return False
        # A delegate subagent's row is never a chat's conversation: a route left naming one (written while
        # the subagent captured the thread, #138210) is stale, so recovery hands the chat back to its owner.
        return row is None or row.end_reason is not None or is_delegate_child_row(row.as_session_row())

    def _is_live_compression_descendant(self, routed_session_id: str, live_session_id: str,
                                        session_key: Optional[str] = None) -> bool:
        """True iff the live agent is mid-rotation from, or already on, a genuine compression
        descendant of the routed session (#172021). The routed row must have ended with
        ``compression`` and every hop must be a canonical compression edge (not a delegate, reset
        or branch child; same ``session_key`` when both rows carry one). Two shapes pass:

        * ``live != routed``: *live* is an unended row reached from *routed* by such edges.
        * ``live == routed``: the publish window of ``publish_compression_child`` — the parent is
          already ended and the unended child already inserted (one transaction) but the agent has
          not yet swapped ``session_id``. Only while the parent's compression lease is still held
          and a genuine unended direct child exists; a stale agent left on an old compressed row
          matches neither and stays reapable.

        Any missing row, DB error, other end reason, cycle or chain over ``_MAX_LINEAGE_HOPS`` -> False."""
        if not routed_session_id or not live_session_id:
            return False
        try:
            answered, routed = self._owned_row(routed_session_id, session_key)
            if not answered or routed is None or routed.end_reason != END_REASON_COMPRESSION:
                return False
            answered, live = self._owned_row(live_session_id, session_key)
            if not answered or live is None:
                return False
            if live.end_reason is not None and not (
                    live.end_reason == END_REASON_COMPRESSION and self._compression_publish_in_window(live, session_key)):
                return False
            if routed_session_id == live_session_id:
                return True
            seen = {live_session_id}
            current = live
            for _ in range(_MAX_LINEAGE_HOPS):
                parent_id = current.parent_session_id
                if not parent_id or parent_id in seen:
                    return False
                if not self._is_compression_edge(current, session_key):
                    return False
                if parent_id == routed_session_id:
                    return True
                seen.add(parent_id)
                answered, current = self._owned_row(parent_id, session_key)
                if not answered or current is None or current.end_reason != END_REASON_COMPRESSION:
                    return False
        except Exception:
            logger.debug("compression lineage check failed", exc_info=True)
        return False

    def _is_compression_edge(self, child, session_key: Optional[str]) -> bool:
        """*child* is a genuine compression continuation: not delegate/reset/branch (markers or
        ``created_source``), and its ``session_key`` agrees with the route's when both are set."""
        if is_delegate_child_row(child.as_session_row()):
            return False
        config = parse_model_config(getattr(child, "model_config", None))
        if any(marker in config for marker in ("_reset_from", "_branched_from", "_delegate_from")):
            return False
        child_key = getattr(child, "session_key", None)
        return not (session_key and child_key and child_key != session_key)

    def _compression_publish_in_window(self, routed, session_key: Optional[str]) -> bool:
        """The routed (compression-ended) row's compression lease is still held and it has an
        unended genuine compression child: the agent is between the atomic publish and its
        ``session_id`` swap."""
        store = self._persistence_for_key(session_key) if session_key else self._persistence_for_session_id(routed.session_id)
        if not store:
            return False
        holder = store.coordination.get_compression_lock_holder(session_id=routed.session_id)
        if not (isinstance(holder, str) and holder):
            return False
        tip_chain = store.lineage.chain(routed.session_id)
        if len(tip_chain) < 2:
            return False
        child = store.sessions.get(tip_chain[1])
        return (child is not None and child.end_reason is None and child.parent_session_id == routed.session_id
                and self._is_compression_edge(child, session_key) and store.lineage.is_compression_child(child))

    def _is_delegate_child_in_db(self, session_id: str, session_key: Optional[str] = None) -> bool:
        """True when *session_id*'s row exists and is a subagent's row no chat owns (``is_delegate_child_row``).
        No DB, a DB error or a missing row -> False."""
        answered, row = self._owned_row(session_id, session_key)
        return answered and row is not None and is_delegate_child_row(row.as_session_row())

    def _owned_row(self, session_id: str, session_key: Optional[str]):
        """``(True, row)`` once the owning profile's store answered (``row`` None = hard-deleted), else
        ``(False, None)`` (no store, no id, or a DB error)."""
        store = self._persistence_for_key(session_key) if session_key else self._persistence_for_session_id(session_id)
        if not store or not session_id:
            return False, None
        try:
            return True, store.sessions.get(session_id)
        except Exception:  # never block routing on a failed lookup
            logger.debug("Route row lookup failed for %s", session_id, exc_info=True)
            return False, None

    def _local_receipt_target(self, entry: Optional[SessionEntry]) -> Optional[str]:
        """The physical target the authority's receipt names for *entry*'s local route, else None
        (not a local route, no receipt, or the receipt belongs to another route).

        Such a route moves only through the authority (compression and reset advance the receipt
        and the route in one transaction), and its first admitted turn reopens a stamped row
        (``reopen_local_session``). A row stamped ended (a viewer's ``ws_orphan_reap``) is
        therefore never a stale route: dropping it minted a replacement id the authority refuses
        (``admission_conflict``) and stranded the conversation (#140642)."""
        origin = getattr(entry, "origin", None)
        if origin is None or getattr(origin, "platform", None) is None or origin.platform.value != "local":
            return None
        store = self._persistence_for_key(entry.session_key)
        if store is None:
            return None
        from persistence.core.errors import STORE_FAILURES, AuthorityRefusal
        try:
            receipt = store.bindings.receipt(str(origin.chat_id))
            if receipt.route != entry.session_key:
                return None
            return str(receipt.entry["session_id"]) or None
        except (AuthorityRefusal, *STORE_FAILURES, KeyError, TypeError, AttributeError):
            return None

    def _api_bound(self, entry: Optional[SessionEntry]) -> bool:
        """*entry*'s API route is the one its binding receipt names (``bind_api_session``). Like a
        local receipt route it moves only through the authority, and its next admitted turn reopens a
        stamped row (``reopen_api_session``): replacing it forked the caller's conversation onto a
        minted id every later run on it refused (``admission_conflict``)."""
        origin = getattr(entry, "origin", None)
        if origin is None or getattr(origin, "platform", None) is None or origin.platform.value != "api_server":
            return False
        store = self._persistence_for_key(entry.session_key)
        if store is None:
            return False
        from persistence.core.errors import STORE_FAILURES
        try:
            binding = store.bindings.api_binding(str(origin.chat_id))
            return binding is not None and binding.entry["session_key"] == entry.session_key
        except (*STORE_FAILURES, ValueError, KeyError, TypeError):
            return False

    def _route_reset_reason(self, entry: SessionEntry) -> Optional[str]:
        """Only explicit suspension replaces a routed conversation; time never does."""
        return "suspended" if entry.suspended else None

    def _update_entry(self, session_key: str, mutate) -> bool:
        """Apply ``mutate(entry)`` under ``_lock`` and full-save outside ``_lock``; False when the
        entry is missing or *mutate* returned False (nothing to persist)."""
        self._ensure_loaded()
        with self._lock:
            entry = self._entries.get(session_key)
            if entry is None or mutate(entry) is False:
                return False
            save = None if self._state.awaits_db_reconcile else self._routing_save_locked()
        if save is None:
            # Reconcile a recovered state.db off-lock first, so the full write keeps DB-only routes.
            self._ensure_loaded()
            with self._lock:
                save = self._routing_save_locked()
        self._persist_routing_data(*save)
        return True

    def _update_entry_metadata(self, session_key: str, mutate) -> bool:
        """``_update_entry`` that saves only the key's current row after releasing ``_lock``, as
        ``update_session`` does; that row save leaves the sessions.json mirror as it was, while its
        full-rewrite fallback (no state.db, failed upsert) can refresh it. A failed save raises. If a
        reset replaced the entry before the save, the replacement's row is saved; if the key is
        gone, nothing is."""
        self._ensure_loaded()
        with self._lock:
            entry = self._entries.get(session_key)
            if entry is None or mutate(entry) is False:
                return False
        self._save_entry(session_key)
        return True

    def _update_all_entries_locked(self, mutate) -> int:
        """Apply ``mutate(entry) -> bool`` to every entry under ``_lock``; save once, after
        releasing it, if any returned True. Returns the count that did."""
        self._ensure_loaded()
        with self._lock:
            changed = sum(1 for entry in self._entries.values() if mutate(entry))
            held = self._unparsed_routes
            for key, data in list(held.items()):  # a held row gets the verdict now, on disk too
                updated = _apply_to_held_row(data, mutate)
                if updated is not None:
                    held[key], changed = updated, changed + 1
            save = self._routing_save_locked() if changed else None
        if save is not None:
            self._persist_routing_data(*save)
            self._ensure_loaded()  # a fallback-only load reconciles now: state.db takes the verdict too
        return changed

    def suspend_session(self, session_key: str) -> bool:
        """Mark a session suspended so it auto-resets on next access (/stop). True if it existed.

        Used by ``/stop`` to prevent stuck sessions from being resumed after a gateway restart (#7536).
        """
        return self._update_entry(session_key, lambda e: setattr(e, "suspended", True))

    def _persist_turn_marker(
        self, session_key: str, token: Optional[str], started_at: Optional[datetime],
        *, expected_token: Optional[str] = None,
    ) -> bool:
        """Persist the active-turn pair outside ``_lock`` BEFORE publishing it in memory."""
        def _prepare(entry: SessionEntry):
            if expected_token is not None and entry.active_turn_token != expected_token:
                return ("abort", None, None)
            candidate = entry.to_dict()
            candidate["active_turn_token"] = token
            candidate["active_turn_started_at"] = _iso(started_at)
            touched = _now() if started_at is not None else None
            if touched is not None:
                # Keeps the legacy 120s startup heuristic working for an older binary during a
                # rolling downgrade/upgrade window.
                candidate["updated_at"] = touched.isoformat()
            return ("write", candidate, touched)

        def _publish(current: SessionEntry, touched: Optional[datetime]) -> bool:
            if expected_token is not None and current.active_turn_token != expected_token:
                return False
            current.active_turn_token = token
            current.active_turn_started_at = started_at
            if touched is not None:
                current.updated_at = touched
            return True

        return self._persist_entry_candidate(session_key, _prepare, _publish)

    def mark_turn_active(self, session_key: str) -> Optional[str]:
        """Persist exact ownership of the running agent turn; returns the opaque token for
        :meth:`clear_turn_active`. Re-marking replaces the previous token so a stale asynchronous
        unwind cannot clear a newer turn."""
        token = uuid.uuid4().hex
        # Aware UTC, unlike the local wall clock elsewhere: the next process compares it with
        # epoch transcript timestamps and may run in another zone (DST, container vs unit TZ).
        return token if self._persist_turn_marker(session_key, token, datetime.now(UTC)) else None

    def clear_turn_active(self, session_key: str, token: str) -> bool:
        """Compare-and-swap clear an active-turn marker; ``False`` when the entry disappeared or a
        newer turn owns it."""
        return self._persist_turn_marker(session_key, None, None, expected_token=token)

    def recover_interrupted_turns(self, max_age_seconds: int = 60 * 60) -> int:
        """Promote crash-left turn markers into ``resume_pending`` (unclean startup only).
        Old/invalid markers are cleared without resuming; suspended sessions are never re-armed.
        Returns the number of newly promoted sessions."""
        now, epoch_now = _now(), time.time()
        promoted = 0

        def _promote(entry: SessionEntry) -> bool:
            nonlocal promoted
            if not entry.active_turn_token:
                return False
            started_at = entry.active_turn_started_at
            # Epoch arithmetic: a pre-upgrade naive marker reads as local time, an aware one exactly.
            marker_is_stale = started_at is None or (
                max_age_seconds > 0 and epoch_now - started_at.timestamp() > max_age_seconds
            )
            if not marker_is_stale and not entry.suspended:
                if entry.resume_pending:
                    # A drain-timeout marker is more specific; keep it.
                    if entry.last_resume_marked_at is None:
                        entry.last_resume_marked_at = now
                else:
                    entry.resume_pending = True
                    entry.resume_reason = "restart_interrupted"
                    entry.last_resume_marked_at = now  # freshness starts at discovery
                    promoted += 1
            entry.active_turn_token = None
            entry.active_turn_started_at = None
            return True

        self._update_all_entries_locked(_promote)
        return promoted

    def discard_active_turn_markers(self) -> int:
        """Clear orphan turn markers after a verified clean shutdown."""
        def _discard(entry: SessionEntry) -> bool:
            if not entry.active_turn_token and entry.active_turn_started_at is None:
                return False
            entry.active_turn_token = None
            entry.active_turn_started_at = None
            return True
        return self._update_all_entries_locked(_discard)

    def mark_resume_pending(self, session_key: str, reason: str = "restart_timeout") -> bool:
        """Mark a session resumable after a restart interruption (keeps the session_id/transcript,
        unlike ``suspend_session``). True if marked."""
        def _apply(entry: SessionEntry):
            if entry.suspended:  # never override an explicit ``suspended`` (hard forced-wipe)
                return False
            entry.resume_pending = True
            entry.resume_reason = reason
            entry.last_resume_marked_at = _now()
        return self._update_entry(session_key, _apply)

    def clear_resume_pending(self, session_key: str) -> bool:
        """Clear the resume-pending flag after a successful resumed turn; True if cleared."""
        def _prepare(entry: SessionEntry):
            if not entry.resume_pending:
                return ("abort", None, None)
            # Save first (off-lock via _persist_entry_candidate). Clearing in memory before a save
            # that fails would let a retry see the flag as cleared and send, while the next boot
            # loads it as still set.
            candidate = entry.to_dict()
            candidate.update(resume_pending=False, resume_reason=None, last_resume_marked_at=None)
            return ("write", candidate, None)

        def _publish(current: SessionEntry, _state: Any) -> bool:
            if not current.resume_pending:
                return False
            current.resume_pending = False
            current.resume_reason = None
            current.last_resume_marked_at = None
            return True

        return self._persist_entry_candidate(session_key, _prepare, _publish)

    def prune_old_entries(self, max_age_days: int) -> int:
        """Drop routing entries idle (by ``updated_at``) for more than max_age_days; suspended
        entries and entries with active background processes are kept. Only the key -> session_id
        mapping is dropped (the transcript stays). ``max_age_days <= 0`` disables. Returns count."""
        if max_age_days is None or max_age_days <= 0:
            return 0
        cutoff = _now() - timedelta(days=max_age_days)
        def _idle(key: str, entry: SessionEntry) -> bool:
            # The callback is keyed by session_key, NOT session_id.
            return (not entry.suspended and entry.updated_at < cutoff
                    and not self._has_active_processes_safe(key, context="prune"))

        self._ensure_loaded()
        with self._lock:
            held = self._unparsed_routes
            removed_keys = [key for key, entry in list(self._entries.items()) if _idle(entry.session_key, entry)]
            # A held route (platform not registered yet) expires on the same clock, or it outlives every peer.
            removed_keys += [key for key, data in held.items()
                             if key not in self._entries and _idle(key, _held_row_entry(data))]
            self._state.drop_routes_locked(removed_keys)
            save = self._routing_save_locked() if removed_keys else None
        if save is not None:
            self._persist_routing_data(*save)
            self._ensure_loaded()  # a fallback-only load reconciles now: state.db drops the routes too
        if removed_keys:
            logger.info("SessionStore pruned %d entries older than %d days",
                        len(removed_keys), max_age_days)
        return len(removed_keys)
