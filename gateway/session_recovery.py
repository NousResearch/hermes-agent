"""SessionStore durable-row recovery: session-key generation, legacy Slack key migration, rebuilding
a routing entry from state.db, and the SQLite side of routing transitions (promote/reopen/create/
peer). Mixin split out of ``gateway/session.py``; bound onto ``SessionStore`` via the MRO."""

from __future__ import annotations

import logging
import json
import math
import threading
from dataclasses import replace
from datetime import datetime
from gateway.config import Platform
from gateway.session_lifecycle import CHAT_ADOPTED_MARKER, is_delegate_child_row
from gateway.session_persistence import OWNER_HAND_BACK_RESET
from gateway.session_routing_state import SessionStoreHost
from gateway.telegram_identity import conversation_key
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from gateway.session import SessionEntry, SessionSource

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.session")


def _origin_json(source) -> Optional[str]:
    """``source.to_dict()`` as JSON, or None when absent/unserializable. A guessed shared flag is
    left out: a route rebuilt from the row would take it for a fact."""
    if source is None:
        return None
    try:
        fields = source.to_dict()
        if source.shared_session_assumed:
            fields.pop("shared_session", None)
        return json.dumps(fields)
    except Exception:
        return None


class SessionRecoveryMixin(SessionStoreHost):
    """SessionStore durable-row recovery and the SQLite side of routing transitions."""

    def _refresh_telegram_origin(self, session_key, entry, source) -> bool:
        """Refresh online forum labels on reused routes, without touching keys or titles.

        Only Telegram group topics need this online-learning refresh. Other transports and
        DM topic-mode retain their existing origin semantics.
        """
        if source.platform != Platform.TELEGRAM or source.chat_type != "group" or not source.thread_id:
            return False
        from gateway.session_identity import replace_source
        with self._lock:
            old = entry.origin
            if old is None or self._entries.get(session_key) is not entry:
                return False
            labels = {attr: getattr(source, attr) for attr in ("chat_name", "chat_topic")
                      if getattr(source, attr) and getattr(source, attr) != getattr(old, attr)}
            if not labels:
                return False
            if source.chat_name and entry.display_name in (None, old.chat_name, old.chat_id):
                entry.display_name = source.chat_name
            entry.origin = replace_source(old, **labels)
            session_id, origin, name, transport = entry.session_id, entry.origin, entry.display_name, entry.transport_profile
        self._record_gateway_session_peer(
            session_id, session_key, origin, display_name=name, transport_profile=transport)
        return True


    def _poisoned_route_owner(self, session_key: str, session_id: str) -> Optional[str]:
        """The chat session a delegate child took *session_key*'s route from, or None. Read-only.

        Before #136225 a child's completion re-pinned the chat route onto the child with
        ``switch_session``, which ended the chat's own session ``session_switch``. The route self-heal
        now moves the chat off the child (``_is_session_ended_in_db``), but peer recovery refuses that
        ended row and the user got a fresh conversation. The owner is proven only when: the child's
        ``_delegate_from`` chain reaches a non-delegate row on this same route key; that row is live or
        ended ``session_switch`` after the child started (the takeover's own stamp, not an earlier
        boundary); and the route sat on no other chat row of the key after it: none is live, started
        after it, or ended after it (a /new, or a /resume to another conversation, makes that one the
        chat's, so the chat gets a fresh session as before). Every read raises on a store failure, which
        the callers take before touching the route, so the next message retries the proof rather than
        forking the chat. The adopting caller reopens the owner; the child's row is never touched.
        """
        from gateway.run_notifications_ownership import _MAX_DELEGATE_PROVENANCE_HOPS
        from persistence.conversation.sessions import SessionQuery, SessionWindow
        store = self._persistence_for_key(session_key)
        if store is None:
            return None
        child = store.sessions.get(session_id)
        if child is None or not is_delegate_child_row(child.as_session_row()):
            return None
        chain, row = {session_id}, child
        while row is not None and is_delegate_child_row(row.as_session_row()):
            parent = row.model_config.get("_delegate_from")
            if not isinstance(parent, str) or parent in chain or len(chain) > _MAX_DELEGATE_PROVENANCE_HOPS:
                return None
            chain.add(parent)
            row = store.sessions.get(parent)
        if row is None or row.session_key != session_key or row.started_at > child.started_at:
            return None
        if row.ended_at is not None and (row.end_reason != "session_switch" or row.ended_at < child.started_at):
            return None
        on_key = store.sessions.list_sessions(
            SessionQuery(session_key=session_key, include_children=True, project_compression_tips=False,
                         include_archived=True, include_hidden=True),
            SessionWindow(limit=None), compact_rows=True)
        owner_end = row.ended_at
        for other in (entry.session for entry in on_key):
            if (other.session_id in chain or other.session_key != session_key
                    or is_delegate_child_row(other.as_session_row())):
                continue
            if (other.ended_at is None or other.started_at > row.started_at
                    or (owner_end is not None and other.ended_at > owner_end)):
                return None
        return row.session_id

    @staticmethod
    def _owner_route_entry(entry, owner: str):
        """*entry*, a route a delegate child took over, handed back to its chat session *owner*: the
        route's own settings (model override, /yolo, name, origin) and none of the child's turn state.
        The child's crash-left active-turn marker would resume the chat at startup, and a /stop
        suspension taken while the route named the child would end the chat's reopened row."""
        return replace(entry, session_id=owner, **OWNER_HAND_BACK_RESET)

    def _resolve_profile_for_key(self, source: Optional[SessionSource] = None) -> Optional[str]:
        """Profile namespace for session keys: None when multiplexing is off (legacy
        ``agent:main``), else the pinned identity's runtime profile, ``source.profile`` or the
        active profile."""
        if not getattr(self.config, "multiplex_profiles", False):
            return None
        from gateway.session_identity import identity_of
        identity = identity_of(source)
        if identity is not None:
            return identity.session_key_profile
        if source is not None and source.profile:
            return source.profile
        try:
            from hermes_cli.profiles import get_active_profile_name
            return get_active_profile_name() or "default"
        except Exception:
            return None

    @staticmethod
    def _profile_from_session_key(session_key: Optional[str]) -> Optional[str]:
        """Extract the profile namespace encoded in a gateway session key."""
        from session_keys import profile_from_session_key
        return profile_from_session_key(session_key)

    @staticmethod
    def _active_profile_name() -> str:
        try:
            from hermes_cli.profiles import get_active_profile_name
            return get_active_profile_name() or "default"
        except Exception:
            return "default"

    def _recovered_row_allowed_for_active_profile(
        self, *, requested_session_key: str, recovered: dict[str, Any]
    ) -> bool:
        """Prevent a gateway from reviving another profile's row. Single-profile: the row's
        namespace must match the ACTIVE profile. Multiplexed: it must match the requested key's
        namespace (the active profile is meaningless there). Keyless rows stay adoptable.

        Multiplexed: several profiles serve traffic at once, so the active profile is meaningless — the
        requested key carries the profile the turn was routed to, and the recovered row must sit in the same
        ``agent:<ns>:`` namespace (#74285). Rows with no key namespace stay adoptable in both modes
        (legacy/keyless data owned by this store).
        """
        recovered_key = str(recovered.get("session_key") or "")
        if not recovered_key or recovered_key == requested_session_key:
            return True
        recovered_profile = self._profile_from_session_key(recovered_key)
        if recovered_profile is None:
            return True
        if getattr(self.config, "multiplex_profiles", False):
            requested_profile = self._profile_from_session_key(requested_session_key)
            return requested_profile is None or recovered_profile == requested_profile
        return recovered_profile == self._active_profile_name()

    def _generate_session_key(self, source: SessionSource, key_source: Optional[SessionSource] = None) -> str:
        """Session key for *source* (profile from *source*; key from *key_source* if given)."""
        from gateway.session import build_session_key
        from gateway.session_dm_threads import dm_thread_key_source, session_db_for_source, telegram_extra_for
        keyed = key_source if key_source is not None else source
        profile = self._resolve_profile_for_key(source)
        routed = dm_thread_key_source(keyed, telegram_extra_for(keyed, self.config), lambda: session_db_for_source(self, keyed))
        return conversation_key(routed, getattr(self, "_entries", ()), lambda src: build_session_key(
            src, group_sessions_per_user=getattr(self.config, "group_sessions_per_user", True),
            thread_sessions_per_user=getattr(self.config, "thread_sessions_per_user", False), profile=profile))

    def _legacy_slack_session_key(self, source: SessionSource) -> Optional[str]:
        """Pre-workspace Slack key for an explicitly scoped source. Deliberately Slack-only: an
        unscoped Slack session may be claimed by only one workspace (old key cannot tell teams)."""
        if source.platform != Platform.SLACK or not source.scope_id:
            return None
        return self._generate_session_key(source, replace(source, scope_id=None, guild_id=None))

    def _claim_legacy_slack_key(self, legacy_key: Optional[str], *, names_workspace: bool = False) -> bool:
        """Atomically reserve one ambiguous legacy Slack key for migration. After a lookup that recovered
        no row, only one that names its workspace (*names_workspace*) can still be claimed: a later row
        without one was not left from before the upgrade, and any workspace could take it."""
        if not legacy_key:
            return False
        with self._lazy("_legacy_slack_claim_lock", threading.Lock):
            claimed = self._lazy("_claimed_legacy_slack_keys", set)
            if legacy_key in claimed or (
                    not names_workspace and legacy_key in self._lazy("_missed_legacy_slack_keys", set)):
                return False
            claimed.add(legacy_key)
            return True

    def _note_missed_legacy_slack_key(self, legacy_key: str) -> None:
        with self._lazy("_legacy_slack_claim_lock", threading.Lock):
            self._lazy("_missed_legacy_slack_keys", set).add(legacy_key)

    @staticmethod
    def _recorded_workspace(recovered: dict[str, Any]) -> Optional[str]:
        """The Slack workspace a durable row's origin names; None when it names none or cannot be read."""
        try:
            origin = json.loads(recovered.get("origin_json") or "")
        except (TypeError, ValueError):
            return None
        return origin.get("scope_id", origin.get("guild_id")) if isinstance(origin, dict) else None

    @classmethod
    def _recovered_row_matches_source_scope(
        cls, recovered: dict[str, Any], source: SessionSource
    ) -> bool:
        """Reject recovered rows whose origin belongs to another workspace: a workspace-scoped Slack
        lookup adopts a row only if its origin_json names the same scope_id; rows without a
        parseable origin are rejected (an unattributable transcript is exactly the ambiguity).
        A DM row that records no workspace stays adoptable, as in ``_adopt_legacy_slack_entry``."""
        if source.platform != Platform.SLACK or not source.scope_id:
            return True
        origin_scope = cls._recorded_workspace(recovered)
        if origin_scope is None:
            return source.chat_type == "dm"
        return origin_scope == source.scope_id

    def _create_entry_from_recovered_row(
        self, *, row: dict[str, Any], session_key: str, source: SessionSource, now: datetime,
    ) -> SessionEntry:
        from gateway.session import SessionEntry

        def _ts(value, default: datetime) -> datetime:
            try:
                return datetime.fromtimestamp(float(value))
            except (TypeError, ValueError, OSError):
                return default

        # An invalid durable timestamp must look old, never freshly active.
        created_at = _ts(row.get("started_at"), datetime.fromtimestamp(0))
        # The finder already returns durable recency; no extra round-trip.
        last_activity = row.get("last_activity_at")
        updated_at = _ts(last_activity, created_at) if last_activity is not None else created_at
        had_activity = row.get("_has_messages")
        if had_activity is None:
            had_activity = bool(row.get("message_count") or 0) or last_activity is not None
        from gateway.session_identity import transport_profile_of
        return SessionEntry(
            session_key=session_key, session_id=str(row["id"]), created_at=created_at,
            updated_at=updated_at, origin=source, display_name=source.chat_name,
            platform=source.platform, chat_type=source.chat_type,
            reset_had_activity=bool(had_activity), transport_profile=transport_profile_of(source))

    def _find_gateway_session_row(
        self, *, session_key: str, source: SessionSource, allow_peer_fallback: bool,
        raise_on_lookup_error: bool = False) -> Optional[dict[str, Any]]:
        """Query one durable gateway session row. Scoped Slack lookups disable SessionDB's
        platform/chat/user fallback: that tuple has no workspace id and could revive another team's
        session; the caller performs one explicit exact lookup of the old unscoped key instead."""
        return self._peer_row(
            self._persistence_for_key(session_key), source=source.platform.value, session_key=session_key,
            user_id=source.user_id,
            chat_id=source.chat_id if allow_peer_fallback else None,
            chat_type=source.chat_type if allow_peer_fallback else None,
            thread_id=source.thread_id, raise_on_lookup_error=raise_on_lookup_error)

    @staticmethod
    def _peer_row(store, *, source: str, session_key: str, raise_on_lookup_error: bool = False,
                  **peer: Any) -> Optional[dict[str, Any]]:
        """``store.routing.latest_session_for_peer`` guarded for a missing store and a failing lookup
        (debug-logged -> None unless *raise_on_lookup_error*), as the row columns recovery reads. Extra
        keyword arguments (user_id/chat_id/chat_type/thread_id) pass through to the finder."""
        if store is None:
            return None
        try:
            found = store.routing.latest_session_for_peer(source=source, session_key=session_key, **peer)
        except Exception as exc:
            logger.debug("Gateway session DB recovery failed for %s: %s", session_key, exc)
            if raise_on_lookup_error:
                raise
            return None
        if found is None:
            return None
        row = found.session
        return {"id": row.session_id, "session_key": row.session_key, "started_at": row.started_at,
                "last_activity_at": row.last_activity_at, "message_count": row.message_count,
                "_has_messages": found.has_messages,
                "origin_json": None if row.origin is None else json.dumps(dict(row.origin))}

    def resolve_session_id_for_key(
        self, session_key: str, *, not_after: Optional[float] = None,
    ) -> Optional[tuple[str, Any]]:
        """Resolve a gateway session key to ``(session_id, store)`` for shutdown-flush recovery.

        The routing map (``peek_session_id``) is authoritative: it names the session the message
        was actually routed to at shutdown. When ``sessions.json`` was pruned, fall back to the
        durable row under the exact key (the peer finder keeps the reset fence: rows ended only by
        recoverable reasons match; explicit boundaries do not). A row started after the flush
        (``started_at > not_after``) cannot be the origin and is never adopted. Never mints a
        session; None means the caller must preserve the flush file. ``store`` is the storage handle on
        the store owning the key, so the append lands in the right profile partition. When that store cannot be
        resolved (``_persistence_for_key`` fails closed for a profile without a reachable home) the answer
        is None even if the routing map knows the id: appending to the ambient root store would
        split one session identity across two physical stores (#66887/#102157).
        """
        if not session_key:
            return None
        store = self._persistence_for_key(session_key)
        if store is None:
            return None
        session_id = self.peek_session_id(session_key)
        if session_id:
            return session_id, store
        parts = str(session_key).split(":")
        platform = parts[2] if len(parts) >= 3 and parts[0] == "agent" else None
        if not platform:
            return None
        # No scope/profile fences here, unlike _query_recoverable_row: with no chat tuple the finder
        # runs only the `s.session_key = ?` branch in the store _persistence_for_key picked for this key, so a
        # hit carries this very key — same profile namespace and (for scoped Slack) same scope_id slot.
        # A failed read raises: None is a confirmed miss, and the flush recovery then tries another key.
        row = self._peer_row(store, source=platform, session_key=session_key, raise_on_lookup_error=True)
        if not isinstance(row, dict) or not row.get("id"):
            return None
        started_at = row.get("started_at")
        # ``ts`` is ``int(time.time())`` while ``started_at`` is a REAL, so compare whole seconds:
        # a row minted in the same second as the flush is still a valid origin.
        if not_after is not None and started_at is not None and math.floor(float(started_at)) > int(not_after):
            return None
        return str(row["id"]), store

    def _recover_session_from_db(
        self, *, session_key: str, source: SessionSource, now: datetime,
        raise_on_lookup_error: bool = False) -> Optional[SessionEntry]:
        """Rebuild a missing session-key mapping from a recoverable durable row."""
        entry, migrated_legacy = self._query_recoverable_row(
            # The legacy (pre-workspace) Slack key fallback happens INSIDE _query_recoverable_session
            # (#20583/#66398 design): it performs the exact-key legacy lookup, claims the key once per
            # process, and rewrites the peer row to the scoped key on success.
            session_key=session_key, source=source, now=now,
            raise_on_lookup_error=raise_on_lookup_error)
        if entry is None:
            return None
        self._reopen_session_row(session_key, entry.session_id)
        if migrated_legacy:
            self._record_gateway_session_peer(
                entry.session_id, session_key, source, display_name=entry.display_name)
        return entry

    def _query_recoverable_session(self, *, session_key, source, now):
        """DB-only half of _recover_session_from_db (no lock needed): a SessionEntry or None; the
        caller assigns _entries[key] under lock. The row is NOT reopened here: the caller evaluates
        reset policy first (an agent_close/ws_orphan row may need promotion to a real reset)."""
        entry, migrated_legacy = self._query_recoverable_row(
            session_key=session_key, source=source, now=now)
        if entry is not None and migrated_legacy:
            self._record_gateway_session_peer(
                entry.session_id, session_key, source, display_name=entry.display_name)
        return entry

    def _query_recoverable_row(
        self, *, session_key, source, now, raise_on_lookup_error=False,
    ) -> tuple[Optional[SessionEntry], bool]:
        """Find and gate a recoverable row -> (entry or None, migrated_legacy). The legacy
        (pre-workspace) Slack key fallback lives here: exact-key lookup, claimed once per process
        when a row passes the gates; ``migrated_legacy`` tells the caller to rewrite the peer row to
        the scoped key."""
        legacy_key = self._legacy_slack_session_key(source)
        recovered = self._find_gateway_session_row(
            session_key=session_key, source=source, allow_peer_fallback=legacy_key is None,
            raise_on_lookup_error=raise_on_lookup_error)
        migrated_legacy = False
        if not recovered and legacy_key:
            recovered = self._find_gateway_session_row(
                session_key=legacy_key, source=source, allow_peer_fallback=False,
                raise_on_lookup_error=raise_on_lookup_error)
            migrated_legacy = bool(recovered)
            if not recovered:
                self._note_missed_legacy_slack_key(legacy_key)
        if not isinstance(recovered, dict):
            return None, False
        if not self._recovered_row_matches_source_scope(recovered, source):
            if migrated_legacy and legacy_key:
                self._note_missed_legacy_slack_key(legacy_key)
            return None, False
        if not self._recovered_row_allowed_for_active_profile(
            requested_session_key=session_key, recovered=recovered):
            if migrated_legacy and legacy_key:
                self._note_missed_legacy_slack_key(legacy_key)
            logger.warning(
                "Gateway session DB recovery ignored %s for %s because the row belongs to a "
                "different profile", recovered.get("session_key"), session_key)
            return None, False
        # Claimed only now: a refused row must stay available to the workspace that owns it.
        if migrated_legacy and not self._claim_legacy_slack_key(
                legacy_key, names_workspace=self._recorded_workspace(recovered) is not None):
            return None, False
        entry = self._create_entry_from_recovered_row(
            row=recovered, session_key=session_key, source=source, now=now)
        return entry, migrated_legacy

    def _promote_session_reset(self, session_key: str, session_id: str, reason: str, *, log) -> None:
        """End *session_id* with *reason* via ``sessions.promote_to_reset``. Promote, not plain end: a row
        already ended with a recoverable accidental reason (agent_close / ws_orphan_reap) must be upgraded to the
        explicit boundary, or stale-route recovery resurrects it over the reset. ``log(exc)`` reports failures."""
        try:
            store = self._persistence_for_key(session_key)
            store.sessions.promote_to_reset(session_id, reason)
            from gateway.session_bot import release_superseded_bot_chat
            release_superseded_bot_chat(store, self, session_key, session_id)
            # Stop the departed conversation's schedule in its owning profile, even when
            # the in-memory watch still holds a pre-reset session id.
            heartbeat_key = f"heartbeat:{session_id}"
            if store.state_meta.get(heartbeat_key):
                store.state_meta.set(heartbeat_key, "")
        except Exception as exc:
            log(exc)

    def _reopen_session_row(self, session_key: str, session_id: str, *, log_prefix: str = "") -> None:
        """Best-effort ``sessions.reopen``; failures are debug-logged only."""
        try:
            self._persistence_for_key(session_key).sessions.reopen(session_id)
        except Exception as exc:
            if log_prefix:
                logger.debug("%s: %s", log_prefix, exc)
            else:
                logger.debug("Gateway session DB reopen failed for %s: %s", session_key, exc)

    def _adopt_delegate_row(self, session_key: str, session_id: str) -> bool:
        """An explicit repoint (``/resume <child> --all``, handoff) makes a delegate subagent's row the
        chat's conversation: mark it adopted so the route guard (``is_delegate_child_row``, #138210) does
        not read the session the user chose as a stale capture and move the chat off it. ``_delegate_from``
        is kept: compression lineage and the still-running worker's publish check both read it."""
        store = self._persistence_for_key(session_key)
        record = store.sessions.get(session_id)
        if not (record and is_delegate_child_row(record.as_session_row())):
            return False
        store.sessions.patch_model_config(session_id, {CHAT_ADOPTED_MARKER: True})
        return True

    def _record_gateway_session_peer(
        self, session_id: str, session_key: str, source: Optional[SessionSource],
        display_name: Optional[str] = None, include_compression_ancestors: bool = False,
        transport_profile: Optional[str] = None) -> None:
        """Persist the routing peer for an existing gateway session row. ``transport_profile`` is the
        entry's persisted receiving-bot profile; when the caller has no entry it is read off the
        source's pinned identity (None = unknown, the column keeps whatever an earlier writer set)."""
        store = self._persistence_for_key(session_key)
        if store is None or not source:
            return
        from gateway.session_api import api_storage_source
        from gateway.session_a2a import storage_source
        from gateway.session_identity import transport_profile_of
        from gateway.session_route_recovery import _messaging_platform
        peer = dict(
            source=storage_source(store, source, session_id, api_storage_source(store, session_id, source.platform.value)), user_id=source.user_id, session_key=session_key,
            chat_id=source.chat_id, chat_type=source.chat_type, thread_id=source.thread_id)
        try:
            store.routing.record_session_peer(
                session_id, **peer, display_name=display_name or source.chat_name,
                origin_json=_origin_json(source),
                include_compression_ancestors=include_compression_ancestors,
                messaging_lane=_messaging_platform(peer["source"]) is not None,
                transport_profile=transport_profile or transport_profile_of(source))
        except Exception as exc:
            logger.debug("Gateway session peer record failed for %s: %s", session_key, exc)

    def _adopt_legacy_slack_entry(self, source: SessionSource, session_key: str) -> None:
        """One-time migration of pre-workspace-scope Slack keys: MOVE (not copy) the legacy entry so
        a second workspace with identical Slack ids cannot attach to the same transcript. Adopt when
        the legacy origin names the same workspace; a scope-less DM is claimed once by the first
        workspace; a scope-less channel/group is refused (channel ids collide across workspaces)."""
        legacy_key = self._legacy_slack_session_key(source)
        if not legacy_key:
            return
        migrated: Optional[SessionEntry] = None
        save = None
        self._ensure_loaded()
        with self._lock:
            legacy_entry = self._entries.get(legacy_key)
            if session_key not in self._entries and legacy_entry is not None:
                origin_scope = getattr(legacy_entry.origin, "scope_id", None)
                if origin_scope is not None:
                    adopt = origin_scope == source.scope_id
                else:
                    adopt = source.chat_type == "dm"
                if adopt and self._claim_legacy_slack_key(legacy_key, names_workspace=origin_scope is not None):
                    migrated = legacy_entry
                    # Drops the legacy key's revision too: a fast save still running for it is superseded.
                    self._state.drop_routes_locked([legacy_key])
                    migrated.session_key = session_key
                    migrated.origin = source
                    migrated.platform = source.platform
                    migrated.chat_type = source.chat_type
                    self._entries[session_key] = migrated
                    save = self._routing_save_locked(session_key)
        if migrated is not None and save is not None:
            self._persist_routing_data(*save)
            self._record_gateway_session_peer(
                migrated.session_id, session_key, source, display_name=migrated.display_name)

    def _finish_route_transition(
        self, session_key: str, *, end_session_id: Optional[str], end_reason: str,
        create_kwargs: Optional[dict[str, Any]], origin: Optional[SessionSource],
        display_name: Optional[str], during: str = "") -> None:
        """SQLite side of a routing transition, outside ``_lock``: promote the predecessor row to an
        explicit reset boundary (with the specific reason so state.db is auditable, e.g.
        ``suspended`` vs plain ``session_reset``), then INSERT the new row + routing
        peer. Both best-effort: failures are warned and self-healed by the next peer refresh."""
        if end_session_id:
            from hermes_cli.observability.relay_shared_metrics import close_session_run

            close_session_run(end_session_id)
        if self._persistence_for_key(session_key) and end_session_id:
            self._promote_session_reset(
                session_key, end_session_id, end_reason,
                log=lambda e: logger.warning(
                    "Failed to end predecessor session row %s for %s%s: %s — the old row remains "
                    "open and may win restart recovery until the next successful peer refresh",
                    end_session_id, session_key, during, e),
            )
        if self._persistence_for_key(session_key) and create_kwargs:
            self._create_session_row(
                session_key, create_kwargs, origin, display_name,
                log=lambda e: logger.warning(
                    "Failed to create session row %s for %s%s: %s — deferring to the "
                    "self-healing peer refresh on the next turn",
                    create_kwargs.get("session_id"), session_key, during, e),
            )

    def _announce_route(self, session_key: str, entry) -> None:
        """*session_key* now names *entry*'s conversation: tell the owner (``route_named``), so a
        live conversation still on that route leaves it before anything else can run there."""
        listener = getattr(self, "route_named", None)
        if listener is not None and entry is not None:
            listener(session_key, entry.session_id, entry.origin)

    def _row_settled(self, session_id: str) -> None:
        """The route transition that published *session_id* returned (its state.db half done or
        failed): from here a missing or ended row is real again (see ``_is_session_ended_in_db``)."""
        with self._lock:
            self._rows_pending.discard(session_id)

    @staticmethod
    def _session_create_kwargs(
        *, session_id, session_key, origin, source_value, display_name, parent_session_id,
    ) -> dict[str, Any]:
        """The new row's columns (``_create_session_row`` writes them). Identity (origin_json) and lineage
        (parent/_reset_from) land atomically in the INSERT so a crash right after cannot strand the
        row unroutable."""
        from gateway.session_identity import transport_profile_of
        return {
            "session_id": session_id,
            "source": source_value,
            "user_id": origin.user_id if origin else None,
            "session_key": session_key,
            "chat_id": origin.chat_id if origin else None,
            "chat_type": origin.chat_type if origin else None,
            "thread_id": origin.thread_id if origin else None,
            "profile_name": origin.profile if origin else None,
            "transport_profile": transport_profile_of(origin),
            "origin_json": _origin_json(origin),
            "display_name": display_name,
            "parent_session_id": parent_session_id,
            "model_config": {"_reset_from": parent_session_id} if parent_session_id else None,
        }

    def _create_session_row(self, session_key, db_create_kwargs, origin, display_name, *, log) -> None:
        """INSERT a session row and record its routing peer; ``log(exc)`` on failure. A failed
        create is a routing hazard (visible warning), but the row is self-healed with full identity
        by the next per-turn peer refresh."""
        try:
            from persistence.conversation.sessions import NewSession
            spec = dict(db_create_kwargs)
            origin_json = spec.pop("origin_json")
            self._persistence_for_key(session_key).sessions.create(
                NewSession(**spec, origin=None if origin_json is None else json.loads(origin_json)))
            self._record_gateway_session_peer(
                db_create_kwargs["session_id"], session_key, origin, display_name=display_name)
        except Exception as e:
            log(e)
