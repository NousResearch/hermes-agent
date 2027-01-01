"""ProfileRepairAdmin on one SQLite state.db.

Every ``state.db`` belongs to exactly one profile (``<root>/state.db`` is ``default``,
``<root>/profiles/<name>/state.db`` is ``name``) and every gateway session key encodes the profile
that owns the conversation (``agent:main:...`` for the default, ``agent:<name>:...`` for a named one).
The finders name each row whose identity disagrees with itself or with this store; the fixers settle it.

Moving a session between two stores is two single-store transactions, copy into the target, then
delete from the source, because a crash between them leaves a *duplicate*, which the next run
settles idempotently (:meth:`import_moved_session` reports ``present``; the delete only proceeds when
the target holds at least as many messages). The reverse order would lose the row.

A read-only handle never creates a file: when its ``state.db`` does not exist every read answers
empty (no rows, no messages, no payload) without opening anything.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Literal, Mapping, Optional

from persistence.sqlite._state.common import _id_chunks, _placeholders as _session_ids_placeholders
from persistence import SessionId, SessionLedgered
from persistence.conversation.sessions import MAX_TITLE_LENGTH
from persistence.core.keys import session_key_profile
from session_retention import emit_session_deleted
from session_rules.route_entries import _session_key_namespace

from .._holder import StoreHolder
from ..conversation._store.core import _delete_unreferenced_system_prompts
from ..conversation._store.local import API_BINDING_PREFIX, POLICY_PREFIX
from ..gateway._local_lineage import _receipt
from ._base import AdminFile

__all__ = ["SQLiteProfileRepairAdmin"]

# Every profile's pre-multiplex standalone gateway minted keys in the default namespace, whatever
# profile it served. A rekey moves exactly this prefix to the profile's current namespace.
_LEGACY_MAIN_PREFIX = "agent:main:"


def _rekey_origin_json(origin_json: Optional[str], profile: str) -> Optional[str]:
    """Stamp *profile* onto a stored ``origin_json`` copy, leaving unreadable JSON untouched."""
    payload = _receipt(origin_json)
    if payload is None or payload.get("profile") == profile:
        return origin_json
    payload["profile"] = profile
    return json.dumps(payload)


def _rekey_routing_entry(entry_json: Optional[str], new_ns: str, profile: str) -> Optional[str]:
    """Rewrite the route and origin profile inside one ``gateway_routing.entry_json`` copy."""
    payload = _receipt(entry_json)
    if payload is None:
        return entry_json
    changed = False
    session_key = payload.get("session_key")
    if isinstance(session_key, str) and session_key.startswith(_LEGACY_MAIN_PREFIX):
        payload["session_key"] = new_ns + session_key[len(_LEGACY_MAIN_PREFIX):]
        changed = True
    origin = payload.get("origin")
    if isinstance(origin, dict) and origin.get("profile") != profile:
        origin["profile"] = profile
        changed = True
    return json.dumps(payload) if changed else entry_json


def _rekey_routing_rows(conn, legacy_routes: Iterable[str], new_ns: str, profile: str) -> int:
    """Move every routing row for *legacy_routes* to the profile namespace, in every scope.

    A row already present under the target key is authoritative: the legacy duplicate is dropped
    instead of overwriting (matching ``RepairPlan``'s "existing row wins" rule for routing moves).
    """
    moved = 0
    for legacy_route in sorted(legacy_routes):
        if not legacy_route.startswith(_LEGACY_MAIN_PREFIX):
            continue
        new_route = new_ns + legacy_route[len(_LEGACY_MAIN_PREFIX):]
        rows = conn.execute(
            "SELECT rowid, scope, entry_json FROM gateway_routing WHERE session_key = ?",
            (legacy_route,)).fetchall()
        for rowid, scope, entry_json in rows:
            if conn.execute(
                    "SELECT 1 FROM gateway_routing WHERE scope = ? AND session_key = ? AND rowid <> ?",
                    (scope, new_route, rowid)).fetchone():
                conn.execute("DELETE FROM gateway_routing WHERE rowid = ?", (rowid,))
            else:
                conn.execute(
                    "UPDATE gateway_routing SET session_key = ?, entry_json = ? WHERE rowid = ?",
                    (new_route, _rekey_routing_entry(entry_json, new_ns, profile), rowid))
            moved += 1
    return moved


def _rekey_meta_receipts(
    conn, meta_keys: list[str], new_ns: str, profile: str, legacy_routes: set[str],
) -> None:
    """Rewrite legacy ``agent:main:`` routes inside ``state_meta`` session receipts."""
    meta_rows = conn.execute(
        f"SELECT key, value FROM state_meta WHERE key IN ({_session_ids_placeholders(meta_keys)})",
        meta_keys).fetchall()
    for key, value in meta_rows:
        receipt = _receipt(value)
        if receipt is None:
            continue
        mutated = False
        route = receipt.get("route")
        if isinstance(route, str) and route.startswith(_LEGACY_MAIN_PREFIX):
            legacy_routes.add(route)
            receipt["route"] = new_ns + route[len(_LEGACY_MAIN_PREFIX):]
            mutated = True
        entry = receipt.get("entry")
        if isinstance(entry, dict):
            entry_key = entry.get("session_key")
            if isinstance(entry_key, str) and entry_key.startswith(_LEGACY_MAIN_PREFIX):
                legacy_routes.add(entry_key)
                entry["session_key"] = new_ns + entry_key[len(_LEGACY_MAIN_PREFIX):]
                mutated = True
            origin = entry.get("origin")
            if isinstance(origin, dict) and origin.get("profile") != profile:
                origin["profile"] = profile
                mutated = True
        if mutated:
            conn.execute("UPDATE state_meta SET value = ? WHERE key = ?",
                         (json.dumps(receipt), key))


def _stored_profile(value: Any) -> Optional[str]:
    """``sessions.profile_name`` as a comparable label; NULL/blank is "unowned", not a crossing."""
    name = str(value or "").strip()
    return name or None


def _table_columns(conn, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info('{table}')")]


# Columns a moved message must NOT carry over verbatim: ``id`` is reassigned by the target's
# AUTOINCREMENT and ``display_order`` points at a message id of the SOURCE store; left NULL, the
# ``messages_display_order_insert`` trigger recomputes it from ``display_identity`` (a content hash,
# store-independent) or the new id.
_MESSAGE_MOVE_SKIP = frozenset({"id", "display_order"})


def _ledgered_session_ids(holder: StoreHolder) -> set[str]:
    """Sessions the gateway's durable ledger references (``session_admissions`` /
    ``worker_executions``, both ``ON DELETE RESTRICT``). A move copies only the transcript, so
    such a row could never leave the source: report it instead of copying it. A store whose
    schema predates the ledger has none."""
    def _read(conn):
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('session_admissions', 'worker_executions')")}
        ids: set[str] = set()
        if "session_admissions" in tables:
            ids.update(r[0] for r in conn.execute("SELECT DISTINCT target_session_id FROM session_admissions"))
        if "worker_executions" in tables:
            ids.update(r[0] for r in conn.execute("SELECT DISTINCT session_id FROM worker_executions"))
        return ids
    return holder._read_retrying_ioerr(_read)


def _insert_row(conn, table: str, values: dict[str, Any], *, skip: frozenset) -> None:
    columns = [c for c in _table_columns(conn, table) if c in values and c not in skip]
    conn.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
        [values[c] for c in columns])


class SQLiteProfileRepairAdmin(AdminFile):
    """Per-store crossed-profile identity: find, relabel, sever, move, and settle routing/topic rows."""

    def _absent(self) -> bool:
        """A read-only handle on a file that does not exist: reads answer empty, nothing is opened."""
        return self.read_only and not self.db_path.exists()

    # finders

    def find_crossed_profile_sessions(self, owner: str) -> dict[str, list[dict[str, Any]]]:
        """Keyed session rows whose identity disagrees with itself or with this store.

        ``mislabelled``: ``profile_name`` names a profile other than the one in the row's own key
        (the key is what routing, the agent cache and ``_db_for_key`` consult; the label is stamped
        after the fact). ``foreign``: the key's profile is not *owner*, so the row sits in a store that
        the routed profile never reads. ``crossed_parents``: child and parent are both keyed and name
        different profiles, so the NULL-fill inheritance fence would have been the only thing standing
        between them. A row can appear in more than one list.
        """
        found: dict[str, list[dict[str, Any]]] = {"mislabelled": [], "foreign": [], "crossed_parents": []}
        if self._absent():
            return found
        with self._reader() as holder:
            rows = holder._read_all(
                "SELECT s.id, s.session_key, s.profile_name, s.parent_session_id, s.message_count, "
                "       p.session_key AS parent_session_key "
                "FROM sessions s LEFT JOIN sessions p ON p.id = s.parent_session_id "
                "WHERE s.session_key LIKE 'agent:%' ORDER BY s.started_at, s.id")
            ledgered = _ledgered_session_ids(holder)
        for row in rows:
            key_profile = session_key_profile(row["session_key"])
            if key_profile is None:
                continue
            label = _stored_profile(row["profile_name"])
            if label is not None and label != key_profile:
                found["mislabelled"].append({
                    "id": row["id"], "session_key": row["session_key"],
                    "profile_name": label, "key_profile": key_profile})
            if key_profile != owner:
                found["foreign"].append({
                    "id": row["id"], "session_key": row["session_key"], "key_profile": key_profile,
                    "message_count": int(row["message_count"] or 0),
                    "parent_session_id": row["parent_session_id"], "ledgered": row["id"] in ledgered})
            parent_profile = session_key_profile(row["parent_session_key"])
            if parent_profile is not None and parent_profile != key_profile:
                found["crossed_parents"].append({
                    "id": row["id"], "key_profile": key_profile,
                    "parent_session_id": row["parent_session_id"], "parent_profile": parent_profile})
        return found

    def list_gateway_routing_rows(self) -> list[dict[str, Any]]:
        if self._absent():
            return []
        with self._reader() as holder:
            return [dict(row) for row in holder._read_all(
                "SELECT scope, session_key, entry_json, updated_at FROM gateway_routing "
                "ORDER BY scope, session_key")]

    def gateway_routing_row(self, scope: str, keys: Iterable[str]) -> Optional[dict[str, Any]]:
        """The first of *keys* (in order) holding a ``gateway_routing`` row under *scope*."""
        if self._absent():
            return None
        with self._reader() as holder:
            for key in keys:
                rows = holder._read_all(
                    "SELECT scope, session_key, entry_json, updated_at FROM gateway_routing "
                    "WHERE scope = ? AND session_key = ?", (scope, key))
                if rows:
                    return dict(rows[0])
        return None

    def find_profile_less_telegram_topic_rows(self) -> list[dict[str, Any]]:
        """``telegram_dm_topic_bindings`` rows labelled ``default`` whose ``session_key`` names a named
        profile: written by a multiplexer that had not yet learned to stamp the routed profile.
        Stores whose topic tables predate ``profile_name`` have nothing to relabel."""
        if self._absent():
            return []

        def _read(conn):
            existing = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name = 'telegram_dm_topic_bindings'")}
            if not existing or "profile_name" not in _table_columns(conn, "telegram_dm_topic_bindings"):
                return []
            return [dict(row) for row in conn.execute(
                "SELECT chat_id, thread_id, session_key FROM telegram_dm_topic_bindings "
                "WHERE profile_name = 'default' ORDER BY chat_id, thread_id")]
        out = []
        with self._reader() as holder:
            rows = holder._read_retrying_ioerr(_read)
        for row in rows:
            key_profile = session_key_profile(row["session_key"])
            if key_profile not in (None, "default"):
                out.append({**row, "key_profile": key_profile})
        return out

    def count_messages_all(self, session_id: str) -> int:
        if self._absent():
            return 0
        with self._reader() as holder:
            row = holder._read_one("SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,))
        return int(row[0]) if row else 0

    # in-store fixers

    def relabel_sessions_to_key_profile(self, ids: Iterable[str]) -> int:
        """Set ``profile_name`` to the profile in each row's own key. Re-derives the target inside the
        transaction (never trusts a stale report)."""
        wanted = list(ids)
        if not wanted:
            return 0

        def _do(conn) -> int:
            changed = 0
            for chunk in _id_chunks(wanted):
                rows = conn.execute(
                    f"SELECT id, session_key FROM sessions WHERE id IN ({_session_ids_placeholders(chunk)})",
                    chunk).fetchall()
                for session_id, session_key in rows:
                    target = session_key_profile(session_key)
                    if target is None:
                        continue
                    changed += conn.execute(
                        "UPDATE sessions SET profile_name = ? WHERE id = ? AND profile_name IS NOT ?",
                        (target, session_id, target)).rowcount
            return changed
        with self._writer("relabel_sessions_to_key_profile") as holder:
            return holder._execute_write(_do)

    def sever_crossed_parents(self, ids: Iterable[str]) -> int:
        """Detach children from a parent keyed under another profile. Only ``parent_session_id`` is
        cleared (``profile_name`` stays the row's own, relabelled separately when it is wrong), and
        only while the crossing still holds."""
        wanted = list(ids)
        if not wanted:
            return 0

        def _do(conn) -> int:
            severed = 0
            for chunk in _id_chunks(wanted):
                rows = conn.execute(
                    "SELECT s.id, s.session_key, p.session_key FROM sessions s "
                    "JOIN sessions p ON p.id = s.parent_session_id "
                    f"WHERE s.id IN ({_session_ids_placeholders(chunk)})", chunk).fetchall()
                for session_id, key, parent_key in rows:
                    mine, theirs = session_key_profile(key), session_key_profile(parent_key)
                    if mine is not None and theirs is not None and mine != theirs:
                        severed += conn.execute(
                            "UPDATE sessions SET parent_session_id = NULL WHERE id = ?", (session_id,)).rowcount
            return severed
        with self._writer("sever_crossed_parents") as holder:
            return holder._execute_write(_do)

    # cross-store move

    def export_session_for_move(self, session_id: str) -> dict[str, Any] | None:
        """Everything the target store needs to hold *session_id* as its own: the row (every column),
        the resolved system prompt, EVERY message row (inactive and compacted generations included;
        a move is not an export) and its usage rows. ``SessionLedgered`` when the gateway's ledger
        references the session."""
        if self._absent():
            return None

        def _read(conn):
            session = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if session is None:
                return None
            def _stored(prompt_hash):
                row = conn.execute("SELECT prompt FROM system_prompts WHERE hash = ?", (prompt_hash,)).fetchone()
                return row[0] if row else None
            prompt = _stored(session["system_prompt_hash"]) if session["system_prompt_hash"] else None
            # The tools[] pin is content-addressed the same way; a legacy inline list resolves to None.
            tool_pin = _stored(session["tool_names"]) if session["tool_names"] else None
            messages = [dict(r) for r in conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,))]
            usage = [dict(r) for r in conn.execute(
                "SELECT * FROM session_model_usage WHERE session_id = ?", (session_id,))]
            return {"session": dict(session), "system_prompt": prompt, "tool_pin": tool_pin, "messages": messages,
                    "usage": usage}
        with self._reader() as holder:
            payload = holder._read_retrying_ioerr(_read)
            ledgered = payload is not None and session_id in _ledgered_session_ids(holder)
        if ledgered:
            # Re-checked at apply time: the scan may predate a turn, and copying first would leave
            # the session in both stores once the ledger's RESTRICT FK refuses the source delete.
            raise SessionLedgered(SessionId(session_id))
        return payload

    def import_moved_session(
        self, payload: Mapping[str, Any], *, profile_name: str,
    ) -> Literal["present", "imported"]:
        """Insert a moved session into THIS store as *profile_name*'s. ``present`` when the id already
        exists (an earlier run copied but did not delete), else ``imported``. The parent link survives
        only when the parent is already here: a moved row must never point across stores or at a
        row of another profile. Columns the target schema lacks are dropped, never invented. Titles
        are unique per store only, so a title an unrelated row here already holds gets the moved
        row's id tail; the resident row keeps its name, since it is the one this profile's clients
        resolve by title."""
        session = dict(payload["session"])
        session_id = session["id"]

        def _do(conn) -> Literal["present", "imported"]:
            if conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone():
                return "present"
            session["profile_name"] = profile_name
            parent_id = session.get("parent_session_id")
            if parent_id and conn.execute("SELECT 1 FROM sessions WHERE id = ?", (parent_id,)).fetchone() is None:
                session["parent_session_id"] = None
            title = session.get("title")
            if title is not None and conn.execute("SELECT 1 FROM sessions WHERE title = ?", (title,)).fetchone():
                suffix = f" ({session_id[-12:]})"
                session["title"] = title[:MAX_TITLE_LENGTH - len(suffix)] + suffix
            session["system_prompt_hash"] = StoreHolder._store_system_prompt(conn, payload.get("system_prompt"))
            if payload.get("tool_pin") is not None or len(session.get("tool_names") or "") == 64:
                # A pin hash means nothing in this store: re-store the pin, or drop an unresolvable ref.
                session["tool_names"] = StoreHolder._store_system_prompt(conn, payload.get("tool_pin"))
            _insert_row(conn, "sessions", session, skip=frozenset())
            for message in payload.get("messages") or []:
                _insert_row(conn, "messages", {**message, "session_id": session_id}, skip=_MESSAGE_MOVE_SKIP)
            for usage in payload.get("usage") or []:
                _insert_row(conn, "session_model_usage", {**usage, "session_id": session_id}, skip=frozenset())
            return "imported"
        with self._writer("import_moved_session") as holder:
            return holder._execute_write(_do)

    def delete_moved_session(self, session_id: str) -> bool:
        """Remove a session this store no longer owns after the target confirmed it. Children left
        behind are detached (the same FK rule as a session delete); topic bindings on the row
        cascade with it. Fires ``on_session_delete`` (``reason="profile_repair"``) after the commit."""
        def _do(conn) -> bool:
            if conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone() is None:
                return False
            conn.execute("UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id = ?", (session_id,))
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM session_model_usage WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            _delete_unreferenced_system_prompts(conn)
            return True
        with self._writer("delete_moved_session") as holder:
            deleted = holder._execute_write(_do)
            if deleted:
                emit_session_deleted(self.db_path.parent, [session_id], reason="profile_repair")
        return bool(deleted)

    # routing index

    def rekey_legacy_main_sessions(self, ids: Iterable[str], profile: str) -> int:
        """``agent:main:...`` -> ``agent:<profile>:...`` for every row a standalone gateway wrote
        before this store's profile was multiplexed (#113884, #143150).

        The session row, its ``state_meta`` local-policy and API-binding receipts and every
        ``gateway_routing`` row are rewritten in ONE write transaction, so a crash or a lock retry
        can never publish a session whose receipt or routing entry still names the old route. Only
        rows still under the legacy namespace change; a ``main``-named profile gets the marked
        ``agent:main~:`` form.
        """
        wanted = list(ids)
        if not wanted:
            return 0
        new_ns = _session_key_namespace(profile) + ":"

        def _do(conn) -> int:
            changed = 0
            legacy_routes: set[str] = {f"{_LEGACY_MAIN_PREFIX}local:dm:{sid}" for sid in wanted}
            for chunk in _id_chunks(wanted):
                rows = conn.execute(
                    "SELECT id, session_key, origin_json FROM sessions "
                    f"WHERE id IN ({_session_ids_placeholders(chunk)}) "
                    "AND substr(session_key, 1, 11) = 'agent:main:'", chunk).fetchall()
                for session_id, session_key, origin_json in rows:
                    legacy_routes.add(session_key)
                    changed += conn.execute(
                        "UPDATE sessions SET session_key = ?, profile_name = ?, origin_json = ? "
                        "WHERE id = ? AND session_key = ?",
                        (new_ns + session_key[len(_LEGACY_MAIN_PREFIX):], profile,
                         _rekey_origin_json(origin_json, profile), session_id, session_key)).rowcount
                # An older rekey renamed the key but left origin_json on default: align it too.
                for session_id, origin_json in conn.execute(
                        f"SELECT id, origin_json FROM sessions WHERE id IN ({_session_ids_placeholders(chunk)}) "
                        "AND substr(session_key, 1, ?) = ?", (*chunk, len(new_ns), new_ns)).fetchall():
                    if (fixed := _rekey_origin_json(origin_json, profile)) != origin_json:
                        conn.execute("UPDATE sessions SET origin_json = ? WHERE id = ?", (fixed, session_id))
                meta_keys = [prefix + sid for sid in chunk
                             for prefix in (POLICY_PREFIX, API_BINDING_PREFIX)]
                _rekey_meta_receipts(conn, meta_keys, new_ns, profile, legacy_routes)
            _rekey_routing_rows(conn, legacy_routes, new_ns, profile)
            return changed
        with self._writer("rekey_legacy_main_sessions") as holder:
            return holder._execute_write(_do)

    def session_key_profiles(self) -> dict[str, str]:
        """session_id -> the profile named in the row's own session_key, for every keyed session
        row of the store: the evidence a routing-only rekey needs (the target session must be on
        the profile's namespace). An unkeyed or malformed key is absent."""
        if self._absent():
            return {}
        with self._reader() as holder:
            rows = holder._read_all(
                "SELECT id, session_key FROM sessions WHERE session_key LIKE 'agent:%'")
        found: dict[str, str] = {}
        for row in rows:
            profile = session_key_profile(row["session_key"])
            if profile is not None:
                found[row["id"]] = profile
        return found

    def rekey_legacy_main_routing_rows(self, routes: Iterable[str], profile: str) -> int:
        """``agent:main:...`` -> ``agent:<profile>:...`` for the ROUTING rows alone (#same-as
        rekey_legacy_main_sessions's routing half): the session rows are already on the profile's
        namespace and must not be touched. Same rename/rewrite/duplicate-drop rule; one write
        transaction."""
        wanted = [r for r in routes if r and r.startswith(_LEGACY_MAIN_PREFIX)]
        if not wanted:
            return 0
        new_ns = _session_key_namespace(profile) + ":"

        def _do(conn) -> int:
            return _rekey_routing_rows(conn, wanted, new_ns, profile)
        with self._writer("rekey_legacy_main_routing_rows") as holder:
            return holder._execute_write(_do)

    def delete_gateway_routing_rows(self, rows: Iterable[tuple[str, str]]) -> int:
        wanted = list(rows)
        if not wanted:
            return 0

        def _do(conn) -> int:
            return sum(conn.execute(
                "DELETE FROM gateway_routing WHERE scope = ? AND session_key = ?", (scope, key)).rowcount
                for scope, key in wanted)
        with self._writer("delete_gateway_routing_rows") as holder:
            return holder._execute_write(_do)

    def insert_gateway_routing_rows_if_absent(self, rows: Iterable[tuple[str, str, str, float]]) -> int:
        """Adopt ``(scope, session_key, entry_json, updated_at)`` rows another store held for this
        one's routing index. An existing key wins: the row the gateway actually loads stays."""
        wanted = list(rows)
        if not wanted:
            return 0

        def _do(conn) -> int:
            return sum(conn.execute(
                "INSERT OR IGNORE INTO gateway_routing (scope, session_key, entry_json, updated_at) "
                "VALUES (?, ?, ?, ?)", row).rowcount for row in wanted)
        with self._writer("insert_gateway_routing_rows_if_absent") as holder:
            return holder._execute_write(_do)

    # telegram topic tables

    def relabel_telegram_topic_rows(self, rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
        """Stamp the key's profile onto ``default``-labelled bindings (and the chat's mode row when
        only the default one exists). A binding that would collide with one the named profile already
        wrote is the stale duplicate and is removed."""
        wanted = list(rows)
        counts = {"bindings_relabelled": 0, "bindings_duplicates_removed": 0, "mode_rows_relabelled": 0}
        if not wanted:
            return counts

        def _do(conn) -> dict[str, int]:
            mode_has_profile = "profile_name" in _table_columns(conn, "telegram_dm_topic_mode")
            for row in wanted:
                target = session_key_profile(row["session_key"])
                if target in (None, "default"):
                    continue
                chat_id, thread_id = row["chat_id"], row["thread_id"]
                collides = conn.execute(
                    "SELECT 1 FROM telegram_dm_topic_bindings WHERE profile_name = ? AND chat_id = ? "
                    "AND thread_id = ?", (target, chat_id, thread_id)).fetchone()
                if collides:
                    counts["bindings_duplicates_removed"] += conn.execute(
                        "DELETE FROM telegram_dm_topic_bindings WHERE profile_name = 'default' "
                        "AND chat_id = ? AND thread_id = ?", (chat_id, thread_id)).rowcount
                else:
                    counts["bindings_relabelled"] += conn.execute(
                        "UPDATE telegram_dm_topic_bindings SET profile_name = ? WHERE profile_name = 'default' "
                        "AND chat_id = ? AND thread_id = ?", (target, chat_id, thread_id)).rowcount
                if mode_has_profile and conn.execute(
                        "SELECT 1 FROM telegram_dm_topic_mode WHERE profile_name = ? AND chat_id = ?",
                        (target, chat_id)).fetchone() is None:
                    counts["mode_rows_relabelled"] += conn.execute(
                        "UPDATE telegram_dm_topic_mode SET profile_name = ? WHERE profile_name = 'default' "
                        "AND chat_id = ?", (target, chat_id)).rowcount
            return counts
        with self._writer("relabel_telegram_topic_rows") as holder:
            return holder._execute_write(_do)

    # evidence for JSON-file repairs

    def stale_legacy_receipt_ids(self, profile: str) -> list[str]:
        """Sessions whose row is already on *profile*'s namespace while a ``state_meta`` receipt
        still routes ``agent:main:``: what an older ``--legacy-main rekey`` left behind (it rewrote
        only ``sessions.session_key``). ``rekey_legacy_main_sessions`` aligns them."""
        if self._absent():
            return []
        namespace = _session_key_namespace(profile) + ":"
        with self._reader() as holder:
            rows = holder._read_all(
                "SELECT s.id AS id, m.value AS value FROM state_meta m JOIN sessions s "
                "ON m.key IN (? || s.id, ? || s.id) WHERE substr(s.session_key, 1, ?) = ?",
                (POLICY_PREFIX, API_BINDING_PREFIX, len(namespace), namespace))
        return sorted({r["id"] for r in rows
                       if str((_receipt(r["value"]) or {}).get("route") or "").startswith(_LEGACY_MAIN_PREFIX)})

    def legacy_main_session_briefs(self, ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Identity + preview for ``--legacy-main ask``: the row's key/label, title, message count
        and first user message (bounded), so an operator can decide whose chat the row is without
        opening the store. Absent ids are absent from the mapping."""
        wanted = [i for i in dict.fromkeys(ids) if i]
        if not wanted or self._absent():
            return {}
        briefs: dict[str, dict[str, Any]] = {}
        with self._reader() as holder:
            rows = holder._read_all(
                f"SELECT id, session_key, profile_name, title, display_name, message_count "
                f"FROM sessions WHERE id IN ({_session_ids_placeholders(wanted)}) "
                f"ORDER BY started_at, id", wanted)
            for row in rows:
                briefs[row["id"]] = {
                    "session_key": row["session_key"], "profile_name": _stored_profile(row["profile_name"]),
                    "title": row["title"], "display_name": row["display_name"],
                    "message_count": int(row["message_count"] or 0), "first_user_message": None}
            if not briefs:
                return briefs
            sid_marks = _session_ids_placeholders(list(briefs))
            for row in holder._read_all(
                    f"SELECT m.session_id, m.content FROM messages m JOIN "
                    f"(SELECT session_id, MIN(id) AS first_id FROM messages "
                    f"WHERE session_id IN ({sid_marks}) AND role = 'user' AND active = 1 "
                    f"GROUP BY session_id) f ON f.first_id = m.id", list(briefs)):
                brief = briefs.get(row["session_id"])
                if brief is None or brief["first_user_message"] is not None:
                    continue
                text = row["content"] if isinstance(row["content"], str) else ""
                brief["first_user_message"] = text[:400]
        return briefs

    def key_profiles_for_chat(self, platform: str, chat_id: str) -> set[str]:
        """Profiles whose keyed sessions hold *(platform, chat_id)* in this store: the evidence for
        who owns a profile-less ``gateway_voice_mode.json`` entry."""
        if self._absent():
            return set()
        with self._reader() as holder:
            rows = holder._read_all(
                "SELECT DISTINCT session_key FROM sessions WHERE source = ? AND chat_id = ? "
                "AND session_key LIKE 'agent:%'", (platform, str(chat_id)))
        return {p for p in (session_key_profile(r["session_key"]) for r in rows) if p is not None}
