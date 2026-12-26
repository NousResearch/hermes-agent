"""``ProfileIdentityRepository`` on SQLite: the profile rekey and purge of the bound ``state.db``, each one write
transaction; a facet whose lazily created table or column the store lacks is skipped and counted ``None``. The
rekey also moves the API binding and local policy receipts in ``state_meta``, and the receiving-bot pin
(``transport_profile``) of session rows and routing entries."""

from __future__ import annotations

import json
import time
from typing import Mapping, Optional

from persistence.housekeeping.profile_identity import (
    ProfileIdentityCollision, ProfilePurgeCounts, ProfileRekeyCounts, profile_namespace, rehome_text,
)

from .._backend import SQLiteStore, register_repository, translated
from .._schema_ddl import _sql_json_extract
from ..conversation._store.core import _CONTENT_JSON_PREFIX
from ..conversation._store.local import API_BINDING_PREFIX, POLICY_PREFIX
from ..gateway._local_lineage import _receipt

__all__ = ["SQLiteProfileIdentityRepository"]

_OPTIONAL_TABLE_NAMES = (
    "telegram_dm_topic_mode", "telegram_dm_topic_bindings", "delivery_obligations")


def _optional_table_columns(conn) -> dict[str, set[str]]:
    """Live column sets of the lazily-created tables that exist (``{}`` when none do).

    The telegram topic migration runs only on explicit ``/topic`` opt-in, so a store can hold
    supported v1/v2 tables without ``profile_name`` for its whole life; likewise the delivery
    ledger adds ``delivery_obligations.adapter_profile`` only when a gateway opens it. Identity
    settlement gates its column SQL on the column actually being there rather than on table
    existence, and does not force those migrations.
    """
    existing = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?, ?, ?)",
        _OPTIONAL_TABLE_NAMES)}
    return {
        table: {row[1] for row in conn.execute(f"PRAGMA table_info('{table}')")}
        for table in _OPTIONAL_TABLE_NAMES if table in existing
    }


def _moved_key(key: object, old: str, new: str) -> Optional[str]:
    """*key* moved from *old*'s session-key namespace to *new*'s (:func:`profile_namespace`), or None
    when it is not a string in that namespace."""
    old_ns = profile_namespace(old)
    if isinstance(key, str) and key.startswith(old_ns):
        return profile_namespace(new) + key[len(old_ns):]
    return None


def _rekey_entry(entry: dict, old: str, new: str) -> bool:
    """Move one serialized ``SessionEntry`` (a routing row, a session receipt) from profile *old*
    to *new*: its ``agent:<old>:`` session-key namespace, its ``origin.profile`` and the receiving
    bot it is pinned to (``transport_profile``). True when any of them changed."""
    changed = False
    if (session_key := _moved_key(entry.get("session_key"), old, new)) is not None:
        entry["session_key"] = session_key
        changed = True
    origin = entry.get("origin")
    if isinstance(origin, dict) and origin.get("profile") == old:
        origin["profile"] = new
        changed = True
    if entry.get("transport_profile") == old:
        entry["transport_profile"] = new
        changed = True
    return changed


def _rebind_config_reference(payload: dict, homes: tuple[str, str]) -> bool:
    """Point a frozen ``profile-config-v1`` credential reference stamped by the departed home ``homes[0]``
    at the moved home ``homes[1]`` (its ``home`` and ``profile``); fingerprints and bindings stay. True
    when it changed."""
    from gateway.session_policy_credentials import PREFIX
    policy = payload.get("policy")
    if not isinstance(policy, dict):
        return False
    ref = policy.get("config_secret_ref")
    source = _receipt(ref[len(PREFIX):]) if isinstance(ref, str) and ref.startswith(PREFIX) else None
    if source is None or source.get("home") != homes[0] or source.get("profile") != homes[0]:
        return False
    policy["config_secret_ref"] = PREFIX + json.dumps(dict(source, home=homes[1], profile=homes[1]), sort_keys=True)
    return True


def _rekey_session_receipts(conn, prefix: str, old: str, new: str, homes: Optional[tuple[str, str]] = None) -> int:
    """Rewrite the session receipts under *prefix* a profile rename would strand; returns how many
    changed.

    Every receipt stores the route it was minted on, as its top-level ``route`` and in its
    ``entry``. Only the ``agent:<old>:`` namespace and ``origin.profile`` move. ``profile_id``
    stays as stored: it is the home that minted the receipt, and a local session id hashes it. With
    *homes* (the renamed profile's own store), a credential reference of the departed home moves too.
    """
    rewritten = 0
    rows = conn.execute("SELECT key, value FROM state_meta WHERE key GLOB ?", (prefix + "*",)).fetchall()
    for key, raw in rows:
        if (payload := _receipt(raw)) is None:
            continue
        changed = False
        if (route := _moved_key(payload.get("route"), old, new)) is not None:
            payload["route"] = route
            changed = True
        entry = payload.get("entry")
        if isinstance(entry, dict) and _rekey_entry(entry, old, new):
            changed = True
        if homes is not None and _rebind_config_reference(payload, homes):
            changed = True
        if changed:
            conn.execute("UPDATE state_meta SET value=? WHERE key=?",
                         (json.dumps(payload, ensure_ascii=False), key))
            rewritten += 1
    return rewritten


def _pairs(mapping: Mapping[str, str]) -> list[tuple[str, str]]:
    return [(old, new) for old, new in mapping.items() if old and new and old != new]


def _stored_forms(text: str) -> set[str]:
    """*text* as it can appear in a stored column: raw, and escaped inside JSON (both ASCII-escaped,
    the way ``_encode_content`` writes, and raw UTF-8)."""
    return {text, json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1]}


def _rewrite_strings(value, pairs: list[tuple[str, str]]):
    """*value* (decoded JSON) with every string in it rewritten by *pairs*."""
    if isinstance(value, str):
        return rehome_text(value, pairs)
    if isinstance(value, list):
        return [_rewrite_strings(item, pairs) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite_strings(item, pairs) for key, item in value.items()}
    return value


def _rehomed(value: object, pairs: list[tuple[str, str]]) -> object:
    """A stored message column rewritten in the form it is stored: structured content
    (``_CONTENT_JSON_PREFIX`` + JSON) decoded, rewritten and re-encoded as ``_encode_content`` does;
    a plain string replaced as is."""
    if not isinstance(value, str):
        return value
    if value.startswith(_CONTENT_JSON_PREFIX):
        try:
            decoded = json.loads(value[len(_CONTENT_JSON_PREFIX):])
        except ValueError:
            return rehome_text(value, pairs)
        rewritten = _rewrite_strings(decoded, pairs)
        return value if rewritten == decoded else _CONTENT_JSON_PREFIX + json.dumps(rewritten)
    return rehome_text(value, pairs)


#: Every stored copy of a message's text: what is shown, and what the model replays on resume.
_MESSAGE_TEXT_COLUMNS = ("content", "api_content")


def _rehome_messages(conn, pairs: list[tuple[str, str]]) -> int:
    columns = {row[1] for row in conn.execute("PRAGMA table_info('messages')")}
    present = [column for column in _MESSAGE_TEXT_COLUMNS if column in columns]
    # Prefilter on the shortest forms: a file named whole lies under its directory's prefix.
    forms: list[str] = []
    for form in sorted({form for old, _new in pairs for form in _stored_forms(old)}):
        if not forms or not form.startswith(forms[-1]):  # sorted: a prefix sorts right before its kin
            forms.append(form)
    match = " OR ".join(f"instr({column}, ?) > 0" for column in present for _form in forms)
    params = [form for _column in present for form in forms]
    changed = 0
    for row in conn.execute(f"SELECT id, {', '.join(present)} FROM messages WHERE {match}", params).fetchall():
        values = {column: row[index + 1] for index, column in enumerate(present)}
        updated = {column: _rehomed(value, pairs) for column, value in values.items()}
        moved = {column: value for column, value in updated.items() if value != values[column]}
        if moved:
            assignments = ", ".join(f"{column} = ?" for column in moved)
            conn.execute(f"UPDATE messages SET {assignments} WHERE id = ?", (*moved.values(), row[0]))
            changed += 1
    return changed


def _rebind_policy_homes(conn, moved: list[tuple[str, str]]) -> int:
    """Point the frozen config credential references stamped by a departed home at its new one."""
    changed = 0
    rows = conn.execute("SELECT key, value FROM state_meta WHERE key GLOB ?", (POLICY_PREFIX + "*",)).fetchall()
    for key, raw in rows:
        if (payload := _receipt(raw)) is None:
            continue
        if any(_rebind_config_reference(payload, pair) for pair in moved):
            conn.execute("UPDATE state_meta SET value=? WHERE key=?", (json.dumps(payload, ensure_ascii=False), key))
            changed += 1
    return changed


class SQLiteProfileIdentityRepository:
    """Profile identity rewrite and purge inside the bound profile's ``state.db``."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    def rekey_profile(self, old_name: str, new_name: str) -> ProfileRekeyCounts:
        old, new = (old_name or "").strip(), (new_name or "").strip()
        counts: dict[str, int] = {}
        if not old or not new or old == new:
            return ProfileRekeyCounts()
        old_ns, new_ns = profile_namespace(old), profile_namespace(new)
        ns_len = len(old_ns)

        def _do(conn):
            existing = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            topic_columns = _optional_table_columns(conn)
            collision = conn.execute(
                "SELECT old.scope, ? || substr(old.session_key, ?) "
                "FROM gateway_routing AS old JOIN gateway_routing AS target "
                "ON target.scope = old.scope "
                "AND target.session_key = ? || substr(old.session_key, ?) "
                "WHERE substr(old.session_key, 1, ?) = ? LIMIT 1",
                (new_ns, ns_len + 1, new_ns, ns_len + 1, ns_len, old_ns),
            ).fetchone()
            if collision is not None:
                raise ProfileIdentityCollision(
                    new, f"profile routing collision in scope {collision[0]!r}: {collision[1]!r}")
            for table, columns in (
                ("telegram_dm_topic_mode", ("chat_id",)),
                ("telegram_dm_topic_bindings", ("chat_id", "thread_id")),
            ):
                if "profile_name" not in topic_columns.get(table, set()):
                    continue
                equality = " AND ".join(
                    f"target.{column} = old.{column}" for column in columns)
                collision = conn.execute(
                    f"SELECT 1 FROM {table} AS old JOIN {table} AS target "
                    f"ON target.profile_name = ? AND {equality} "
                    "WHERE old.profile_name = ? LIMIT 1", (new, old)).fetchone()
                if collision is not None:
                    raise ProfileIdentityCollision(new, f"profile identity collision in {table}")

            counts["sessions_profile_name"] = conn.execute(
                "UPDATE sessions SET profile_name = ? WHERE profile_name = ?", (new, old)).rowcount
            counts["sessions_transport_profile"] = conn.execute(
                "UPDATE sessions SET transport_profile = ? WHERE transport_profile = ?", (new, old)).rowcount
            counts["gateway_heartbeats_profile"] = conn.execute(
                "UPDATE gateway_heartbeats SET profile = ? WHERE profile = ?", (new, old)).rowcount
            counts["sessions_session_key"] = conn.execute(
                "UPDATE sessions SET session_key = ? || substr(session_key, ?) "
                "WHERE substr(session_key, 1, ?) = ?",
                (new_ns, ns_len + 1, ns_len, old_ns)).rowcount

            origin_count = 0
            for session_id, origin_json in conn.execute(
                    "SELECT id, origin_json FROM sessions WHERE origin_json IS NOT NULL").fetchall():
                try:
                    payload = json.loads(origin_json)
                except (ValueError, TypeError):
                    continue
                if isinstance(payload, dict) and payload.get("profile") == old:
                    payload["profile"] = new
                    conn.execute("UPDATE sessions SET origin_json = ? WHERE id = ?",
                                 (json.dumps(payload, ensure_ascii=False), session_id))
                    origin_count += 1
            counts["sessions_origin_json"] = origin_count

            if "delivery_obligations" in existing:
                if "adapter_profile" in topic_columns.get("delivery_obligations", set()):
                    counts["delivery_obligations_adapter_profile"] = conn.execute(
                        "UPDATE delivery_obligations SET adapter_profile = ? WHERE adapter_profile = ?",
                        (new, old)).rowcount
                counts["delivery_obligations_session_key"] = conn.execute(
                    "UPDATE delivery_obligations SET session_key = ? || substr(session_key, ?) "
                    "WHERE substr(session_key, 1, ?) = ?",
                    (new_ns, ns_len + 1, ns_len, old_ns)).rowcount
            for table in ("telegram_dm_topic_mode", "telegram_dm_topic_bindings"):
                if "profile_name" in topic_columns.get(table, set()):
                    counts[f"{table}_profile_name"] = conn.execute(
                        f"UPDATE {table} SET profile_name = ? WHERE profile_name = ?",
                        (new, old)).rowcount
            if "session_key" in topic_columns.get("telegram_dm_topic_bindings", set()):
                counts["telegram_dm_topic_bindings_session_key"] = conn.execute(
                    "UPDATE telegram_dm_topic_bindings "
                    "SET session_key = ? || substr(session_key, ?) "
                    "WHERE substr(session_key, 1, ?) = ?",
                    (new_ns, ns_len + 1, ns_len, old_ns)).rowcount

            # A chat the old profile's bot received can run under another profile (a shared bot routed
            # to a satellite): its key stays, but its receiving-bot pin must follow the rename.
            routing = conn.execute(
                "SELECT rowid, session_key, entry_json FROM gateway_routing "
                f"WHERE substr(session_key, 1, ?) = ? OR {_sql_json_extract('entry_json', '$.transport_profile')} = ?",
                (ns_len, old_ns, old)).fetchall()
            moved = repinned = 0
            for rowid, session_key, entry_json in routing:
                in_namespace = session_key.startswith(old_ns)
                new_session_key = new_ns + session_key[ns_len:] if in_namespace else session_key
                moved += in_namespace
                new_json = entry_json
                if entry_json:
                    try:
                        payload = json.loads(entry_json)
                    except (ValueError, TypeError):
                        payload = None
                    if isinstance(payload, dict):
                        repinned += payload.get("transport_profile") == old
                        _rekey_entry(payload, old, new)
                        new_json = json.dumps(payload, ensure_ascii=False)
                conn.execute(
                    "UPDATE gateway_routing SET session_key = ?, entry_json = ? WHERE rowid = ?",
                    (new_session_key, new_json, rowid))
            counts["gateway_routing"] = moved
            counts["gateway_routing_transport_profile"] = repinned
            counts["api_binding_receipts"] = _rekey_session_receipts(conn, API_BINDING_PREFIX, old, new)
            home = self._store.scope.profile_dir
            homes = (str(home.with_name(old)), str(home)) if home.name == new else None
            counts["local_policy_receipts"] = _rekey_session_receipts(conn, POLICY_PREFIX, old, new, homes)

        with translated():
            self._store.holder()._execute_write(_do)
        return ProfileRekeyCounts(**counts)

    def purge_profile(self, profile: str, *, routes_only: bool = False) -> ProfilePurgeCounts:
        name = (profile or "").strip()
        counts: dict[str, int] = {}
        if not name:
            return ProfilePurgeCounts()
        ns = profile_namespace(name)
        ns_len = len(ns)

        def _do(conn):
            existing = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            topic_columns = _optional_table_columns(conn)
            if "gateway_routing" in existing:
                counts["gateway_routing"] = conn.execute(
                    "DELETE FROM gateway_routing WHERE substr(session_key, 1, ?) = ?",
                    (ns_len, ns)).rowcount
            if "gateway_heartbeats" in existing and not routes_only:
                counts["gateway_heartbeats"] = conn.execute(
                    "DELETE FROM gateway_heartbeats WHERE profile = ?", (name,)).rowcount
            if "delivery_obligations" in existing and not routes_only:
                # Terminalize, never hard-delete: a pending obligation is delivery state someone may
                # still care about, and the ledger's own retention prunes abandoned rows. Only
                # non-terminal rows are touched; delivered history is left exactly as it was.
                # A ledger created before ``adapter_profile`` existed matches on namespace alone.
                by_profile = ("adapter_profile = ? OR "
                              if "adapter_profile" in topic_columns.get("delivery_obligations", set())
                              else "")
                params = (time.time(), name, ns_len, ns) if by_profile else (time.time(), ns_len, ns)
                counts["delivery_obligations"] = conn.execute(
                    "UPDATE delivery_obligations SET state='abandoned', updated_at=? "
                    f"WHERE ({by_profile}substr(session_key, 1, ?) = ?) "
                    "AND state NOT IN ('delivered', 'abandoned')", params).rowcount
            if "profile_name" in topic_columns.get("telegram_dm_topic_mode", set()):
                counts["telegram_dm_topic_mode"] = conn.execute(
                    "DELETE FROM telegram_dm_topic_mode WHERE profile_name = ?", (name,)).rowcount
            binding_columns = topic_columns.get("telegram_dm_topic_bindings", set())
            if "session_key" in binding_columns:
                # A rename rewrites a binding's session_key namespace as well as its profile_name, so
                # matching on one alone leaves the other behind. Legacy v1/v2 bindings have no
                # profile_name but keep the ``agent:<name>:`` namespace in session_key, so the namespace
                # match alone is the exact cleanup there.
                by_profile = "profile_name = ? OR " if "profile_name" in binding_columns else ""
                params = (name, ns_len, ns) if by_profile else (ns_len, ns)
                counts["telegram_dm_topic_bindings"] = conn.execute(
                    "DELETE FROM telegram_dm_topic_bindings "
                    f"WHERE {by_profile}substr(session_key, 1, ?) = ?", params).rowcount

        with translated():
            self._store.holder()._execute_write(_do)
        return ProfilePurgeCounts(**counts)

    def rehome_paths(self, prefixes: Mapping[str, str], homes: Optional[Mapping[str, str]] = None) -> int:
        pairs = _pairs(prefixes)
        moved = _pairs(homes or {})
        changed = [0]
        if not pairs and not moved:
            return 0

        def _do(conn):
            if pairs:
                changed[0] += _rehome_messages(conn, pairs)
            if moved:
                changed[0] += _rebind_policy_homes(conn, moved)

        with translated():
            self._store.holder()._execute_write(_do)
        return changed[0]


register_repository("profile_identity", SQLiteProfileIdentityRepository)
