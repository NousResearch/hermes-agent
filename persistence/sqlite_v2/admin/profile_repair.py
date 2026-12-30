"""ProfileRepairAdmin on one sqlite-v2 store: crossed-profile identity found and settled in place, and sessions moved
between two profiles' stores.

Every gateway session key encodes the profile that owns the conversation (``agent:main:...`` for the default,
``agent:<name>:...`` for a named one). On a sqlite-v2 store the key and the profile label live on
``session_origins``, the parent edge on ``links``, the routing index on ``routes``, the Telegram topic tables on
``topic_bindings``/``topic_modes``, and a local session's policy receipt either as the ``create`` receipt at
``local_policy:<id>`` (where the migration carries it) or under its ``state_meta`` key, as is an API binding (its receipt
the ``bind`` one at ``bind:<id>``).

A move is two single-store transactions, copy into the target then delete from the source: a crash between them
leaves a duplicate, which the next run settles (``import_moved_session`` answers ``present``). Message, part, reaction
and usage rows get new ids in the target; their order, sequence numbers and bodies (payloads included) travel. A
session with turn or run ledger rows never moves (``SessionLedgered``). The source copy is deleted through the shared
delete engine, like every other session delete.

A move carries no session alias and no segment value: the schema holds neither, so no export carries one, and the
import refuses a payload carrying either (an export of an older schema version), naming what it found, before anything
is written.

A read-only handle never creates a file: without a ``state.db`` every read answers empty.
"""

from __future__ import annotations

import json
import time
from typing import Any, Iterable, Literal, Mapping, Optional

from persistence import PermanentStoreError, SessionId, SessionLedgered
from persistence.conversation.sessions import MAX_TITLE_LENGTH
from persistence.core.keys import session_key_profile

from .. import _ddl, sql_registry
from ..ddl.state import receipt_typed_text
from ..housekeeping import delete_engine
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._base import STATE_DB, AdminTarget
from ._recovery import ALIAS_TABLE, SEGMENT_COLUMNS, alias_data_refusal

__all__ = ["V2ProfileRepairAdmin"]

# Every profile's pre-multiplex standalone gateway minted keys in the default namespace, whatever profile it served.
_LEGACY_MAIN_PREFIX = "agent:main:"
# Where a session's receipts live: the ``create`` receipt of a local one, the ``bind`` receipt of an API one, and the
# ``state_meta`` keys of either.
_LOCAL_RECEIPT_KEY = "create:"
_API_RECEIPT_KEY = "bind:"
_POLICY_META_PREFIX = "gateway.local_policy.v1:"
_API_BINDING_META_PREFIX = "gateway.api.binding.v1."
_EMPTY_TOPIC_COUNTS = {"bindings_relabelled": 0, "bindings_duplicates_removed": 0, "mode_rows_relabelled": 0}


def _namespace(profile: Optional[str]) -> str:
    """``agent:<ns>`` of a profile's keys (as ``session_rules.route_entries``): ``agent:main`` for the default, the
    marked ``agent:main~`` for a profile literally named ``main``, else ``agent:<profile>``."""
    if not profile or profile == "default":
        return "agent:main"
    return "agent:main~" if profile == "main" else f"agent:{profile}"


def _key_range(prefix: str) -> tuple[str, str]:
    """``[prefix, end)`` bounds of every key starting with ``prefix`` (an index range, not a LIKE)."""
    return prefix, prefix[:-1] + chr(ord(prefix[-1]) + 1)


def _receipt(text: Any) -> Optional[dict[str, Any]]:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _label(value: Any) -> Optional[str]:
    """A stored profile label as a comparable value; NULL or blank is unowned, not a crossing."""
    name = str(value or "").strip()
    return name or None


def _rekey_origin(text: Optional[str], profile: str) -> Optional[str]:
    payload = _receipt(text)
    if payload is None or payload.get("profile") == profile:
        return text
    payload["profile"] = profile
    return json.dumps(payload)


def _rekey_receipt(text: Optional[str], new_ns: str, profile: str, legacy: set[str]) -> Optional[str]:
    """Move a receipt's ``route``, its entry's ``session_key`` and origin profile off the legacy namespace, adding each
    legacy route it named to ``legacy``; the text unchanged when nothing moved."""
    receipt = _receipt(text)
    if receipt is None:
        return text
    changed = False
    route = receipt.get("route")
    if isinstance(route, str) and route.startswith(_LEGACY_MAIN_PREFIX):
        legacy.add(route)
        receipt["route"] = new_ns + route[len(_LEGACY_MAIN_PREFIX):]
        changed = True
    entry = receipt.get("entry")
    if isinstance(entry, dict):
        key = entry.get("session_key")
        if isinstance(key, str) and key.startswith(_LEGACY_MAIN_PREFIX):
            legacy.add(key)
            entry["session_key"] = new_ns + key[len(_LEGACY_MAIN_PREFIX):]
            changed = True
        origin = entry.get("origin")
        if isinstance(origin, dict) and origin.get("profile") != profile:
            origin["profile"] = profile
            changed = True
    return json.dumps(receipt) if changed else text


def _rekey_route_entry(text: str, new_ns: str, profile: str) -> str:
    payload = _receipt(text)
    if payload is None:
        return text
    changed = False
    key = payload.get("session_key")
    if isinstance(key, str) and key.startswith(_LEGACY_MAIN_PREFIX):
        payload["session_key"] = new_ns + key[len(_LEGACY_MAIN_PREFIX):]
        changed = True
    origin = payload.get("origin")
    if isinstance(origin, dict) and origin.get("profile") != profile:
        origin["profile"] = profile
        changed = True
    return json.dumps(payload) if changed else text


def _dicts(cursor: Any) -> list[dict[str, Any]]:
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _ids(values: Iterable[str]) -> str:
    return json.dumps(list(dict.fromkeys(str(v) for v in values)))


# ------------------------------------------------------------------ statements

def _d(name: str, sql: str, **kwargs: Any) -> str:
    return sql_registry.declare(f"admin.profile.{name}", "admin", sql, **kwargs)


_ADMIN_SCAN = "admin repair: a whole-table pass, off the turn path"
_KEYED = _d("keyed", """
    SELECT s.id, o.session_key, o.profile_name, l.from_session_id AS parent_session_id, po.session_key AS parent_key,
           s.created_at,
           (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id AND m.kind = 'message') AS message_count,
           EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id)
             OR EXISTS (SELECT 1 FROM runs r WHERE r.session_id = s.id) AS ledgered
    FROM session_origins o
    CROSS JOIN sessions s ON s.id = o.session_id
    LEFT JOIN links l ON l.session_id = s.id
    LEFT JOIN session_origins po ON po.session_id = l.from_session_id
    WHERE o.session_key >= 'agent:' AND o.session_key < 'agent;'""")
_ROUTES = _d("routes", "SELECT route_scope, session_key, entry_text, updated_at FROM routes "
                       "ORDER BY route_scope, session_key", reason=_ADMIN_SCAN, expect="SCAN routes")
_ROUTE = _d("route", "SELECT route_scope, session_key, entry_text, updated_at FROM routes "
                     "WHERE route_scope = ? AND session_key = ?")
_DEFAULT_TOPICS = _d("default_topics", "SELECT chat_id, thread_id, session_key FROM topic_bindings "
                                       "WHERE profile_name = 'default' ORDER BY chat_id, thread_id")
_COUNT_ALL = _d("count_messages_all", "SELECT COUNT(*) FROM messages WHERE session_id = ?")
_RECEIPTS_OF_NAMESPACE = _d("namespace_receipts", f"""
    SELECT o.session_id, r.result_json, b.result_json, m1.value, m2.value
    FROM session_origins o
    LEFT JOIN receipts r ON r.key = '{_LOCAL_RECEIPT_KEY}' || o.session_id
    LEFT JOIN receipts b ON b.key = '{_API_RECEIPT_KEY}' || o.session_id
    LEFT JOIN state_meta m1 ON m1.key = '{_POLICY_META_PREFIX}' || o.session_id
    LEFT JOIN state_meta m2 ON m2.key = '{_API_BINDING_META_PREFIX}' || o.session_id
    WHERE o.session_key >= ? AND o.session_key < ?""",
                            reason="admin repair: state_meta is the residual key/value table of tens of rows",
                            expect="session_origins_key")
_CHAT_KEYS = _d("chat_keys", "SELECT session_key FROM session_origins "
                             "WHERE source = ? COLLATE NOCASE AND chat_id = ? AND session_key IS NOT NULL")
_ORIGINS_OF = _d("origins_of", """
    SELECT o.session_id, o.session_key, o.origin_text FROM json_each(?) j
    CROSS JOIN session_origins o ON o.session_id = j.value""",
                 reason="admin repair: the caller's id list, one probe per id", expect="VIRTUAL TABLE INDEX")
_PARENTS_OF = _d("parents_of", """
    SELECT o.session_id, o.session_key, po.session_key FROM json_each(?) j
    CROSS JOIN session_origins o ON o.session_id = j.value
    CROSS JOIN links l ON l.session_id = o.session_id
    CROSS JOIN session_origins po ON po.session_id = l.from_session_id""",
                 reason="admin repair: the caller's id list, one probe per id", expect="VIRTUAL TABLE INDEX")
_RELABEL = _d("relabel", "UPDATE session_origins SET profile_name = ?1 WHERE session_id = ?2 "
                         "AND profile_name IS NOT ?1")
_SEVER = _d("sever", "UPDATE links SET from_session_id = NULL WHERE session_id = ?")
_REKEY_ORIGIN = _d("rekey_origin", "UPDATE session_origins SET session_key = ?, profile_name = ?, origin_text = ? "
                                   "WHERE session_id = ? AND session_key = ?")
_SET_ORIGIN_TEXT = _d("set_origin_text", "UPDATE session_origins SET origin_text = ? WHERE session_id = ?")
_LOCAL_RECEIPT = _d("local_receipt", "SELECT key, result_json FROM receipts WHERE key = ? AND kind IN ('create', 'bind')")
_SET_LOCAL_RECEIPT = _d("set_local_receipt", "UPDATE receipts SET result_json = ?1, r_session_id = ?3, r_lineage = ?4, r_target = ?5, r_route = "
                                             "?6, r_operation = ?7, r_status = ?8, r_revision = ?9, r_branched = ?10 WHERE key = ?2")
_META = _d("meta", "SELECT key, value FROM state_meta WHERE key = ?")
_SET_META = _d("set_meta", "UPDATE state_meta SET value = ? WHERE key = ?")
_LEGACY_ROUTES = _d("legacy_routes", "SELECT rowid, route_scope, session_key, entry_text FROM routes "
                                     "WHERE substr(session_key, 1, 11) = 'agent:main:'",
                    reason=_ADMIN_SCAN, expect="SCAN routes")
_ROUTE_TAKEN = _d("route_taken", "SELECT 1 FROM routes WHERE route_scope = ? AND session_key = ? AND rowid <> ?")
_DROP_ROUTE_ROW = _d("drop_route_row", "DELETE FROM routes WHERE rowid = ?")
_MOVE_ROUTE_ROW = _d("move_route_row", "UPDATE routes SET session_key = ?, entry_text = ? WHERE rowid = ?")
_DELETE_ROUTE = _d("delete_route", "DELETE FROM routes WHERE route_scope = ? AND session_key = ?")
_INSERT_ROUTE = _d("insert_route", """
    INSERT OR IGNORE INTO routes (route_scope, session_key, entry_text, session_ref, updated_at)
    VALUES (?1, ?2, ?3, CASE WHEN json_valid(?3) AND json_type(?3, '$.session_id') = 'text'
                             THEN json_extract(?3, '$.session_id') END, ?4)""")
_TOPIC_TAKEN = _d("topic_taken", "SELECT 1 FROM topic_bindings WHERE profile_name = ? AND chat_id = ? "
                                 "AND thread_id = ?")
_DROP_DEFAULT_TOPIC = _d("drop_default_topic", "DELETE FROM topic_bindings WHERE profile_name = 'default' "
                                               "AND chat_id = ? AND thread_id = ?")
_RELABEL_TOPIC = _d("relabel_topic", "UPDATE topic_bindings SET profile_name = ? WHERE profile_name = 'default' "
                                     "AND chat_id = ? AND thread_id = ?")
_MODE_TAKEN = _d("mode_taken", "SELECT 1 FROM topic_modes WHERE profile_name = ? AND chat_id = ?")
_RELABEL_MODE = _d("relabel_mode", "UPDATE topic_modes SET profile_name = ? WHERE profile_name = 'default' "
                                   "AND chat_id = ?")

# The move: what one session carries between stores.
_LEDGERED = _d("move.ledgered", "SELECT EXISTS (SELECT 1 FROM turns WHERE session_id = ?1) "
                                "OR EXISTS (SELECT 1 FROM runs WHERE session_id = ?1)")
_EXPORT = {
    "sessions": _d("move.sessions", "SELECT * FROM sessions WHERE id = ?1"),
    "principals": _d("move.principals", "SELECT * FROM principals WHERE id IN ("
                                        "SELECT owner_principal_id FROM sessions WHERE id = ?1 "
                                        "UNION ALL SELECT principal_id FROM session_views WHERE session_id = ?1)"),
    "links": _d("move.links", "SELECT * FROM links WHERE session_id = ?1"),
    "session_origins": _d("move.origins", "SELECT * FROM session_origins WHERE session_id = ?1"),
    "session_views": _d("move.views", "SELECT * FROM session_views WHERE session_id = ?1"),
    "prefixes": _d("move.prefixes", "SELECT pr.* FROM messages m INDEXED BY messages_edits CROSS JOIN prefixes pr "
                                    "ON pr.sha256 = m.prefix_sha256 "
                                    "WHERE m.session_id = ?1 AND m.kind != 'message' AND m.kind = 'prefix'"),
    # The prompt and tools bodies the session's prefixes name.
    "prefix_prompts": _d("move.prefix_prompts", "SELECT pp.* FROM messages m INDEXED BY messages_edits CROSS JOIN prefixes pr "
                                                "ON pr.sha256 = m.prefix_sha256 CROSS JOIN prefix_prompts pp "
                                                "ON pp.sha256 = pr.system_prompt_sha256 "
                                                "WHERE m.session_id = ?1 AND m.kind != 'message' AND m.kind = 'prefix'"),
    "prefix_tools": _d("move.prefix_tools", "SELECT pt.* FROM messages m INDEXED BY messages_edits CROSS JOIN prefixes pr "
                                            "ON pr.sha256 = m.prefix_sha256 CROSS JOIN prefix_tools pt "
                                            "ON pt.sha256 = pr.tools_sha256 "
                                            "WHERE m.session_id = ?1 AND m.kind != 'message' AND m.kind = 'prefix'"),
    "messages": _d("move.messages", "SELECT * FROM messages WHERE session_id = ?1 ORDER BY seq"),
    "parts": _d("move.parts", "SELECT p.* FROM messages m CROSS JOIN parts p ON p.message_id = m.id "
                              "WHERE m.session_id = ?1 ORDER BY m.seq, p.ordinal"),
    "reactions": _d("move.reactions", "SELECT * FROM reactions WHERE session_id = ?1 ORDER BY id"),
    "reaction_takes": _d("move.reaction_takes", "SELECT t.* FROM reactions r CROSS JOIN reaction_takes t "
                                                "ON t.reaction_id = r.id WHERE r.session_id = ?1"),
    "usage": _d("move.usage", "SELECT * FROM usage WHERE session_id = ?1 ORDER BY id"),
    # The text guard keeps the comparison of the alias-resolving ``IN`` this replaced: a non-text id names no subject.
    "automations": _d("move.automations", "SELECT * FROM automations WHERE subject = ?1 AND typeof(?1) = 'text'"),
    # The sidecar config keys of the session (the rest of the runtime row is host-local). ``IN (SELECT ?1)`` keeps the
    # comparison of the alias-resolving ``IN`` this replaced.
    "session_runtime": _d("move.sidecars", "SELECT session_id, sidecars_json FROM session_runtime "
                                           "WHERE sidecars_json IS NOT NULL AND session_id IN (SELECT ?1)"),
}
_EXPORT_PAYLOADS = _d("move.payloads", "SELECT y.* FROM messages m CROSS JOIN parts p ON p.message_id = m.id "
                                       "CROSS JOIN pl.payloads y ON y.sha256 = p.blob_sha256 WHERE m.session_id = ?1")
# Tables whose rows get a new id in the target, and the columns pointing at a moved row's old id.
_RENUMBERED = frozenset({"messages", "parts", "reactions", "usage"})


class _Insert:
    """One registered insert of a moved table's rows, its columns in a fixed order (a renumbered row's ``id`` left
    to the target)."""

    def __init__(self, table: str, *, ignore: bool = False) -> None:
        file = "payloads.db" if table == "payloads" else STATE_DB
        self.columns = tuple(sorted(c for c in _ddl._reference(file)[0][table]
                                    if not (c == "id" and table in _RENUMBERED) and c not in SEGMENT_COLUMNS))
        verb = "INSERT OR IGNORE" if ignore else "INSERT"
        self.sql = _d(f"move.insert.{table}", f"{verb} INTO {table} ({', '.join(self.columns)}) "
                                              f"VALUES ({', '.join('?' * len(self.columns))})")

    def values(self, row: Mapping[str, Any]) -> tuple:
        return tuple(row.get(column) for column in self.columns)

    def many(self, conn: Any, rows: list[dict[str, Any]]) -> None:
        if rows:
            conn.executemany(self.sql, [self.values(row) for row in rows])


_CONTENT_ADDRESSED = ("principals", "prefix_prompts", "prefix_tools", "prefixes", "automations")
_IMPORT = {table: _Insert(table, ignore=table in _CONTENT_ADDRESSED)
           for table in ("principals", "sessions", "links", "session_origins", "session_views", "prefix_prompts",
                         "prefix_tools", "prefixes", "messages", "parts", "reactions", "reaction_takes", "usage",
                         "automations")}
_IMPORT_PAYLOAD = _Insert("payloads", ignore=True)


def _prefix_body_fault(tables: Mapping[str, Any]) -> Optional[str]:
    """Why a move payload's prefixes cannot land whole, or None: a row holding a text instead of its hash (a payload
    shaped before the prefix split), or a hash whose body the payload does not carry."""
    held = {table: {row["sha256"] for row in tables.get(table) or ()} for table in ("prefix_prompts", "prefix_tools")}
    for row in tables.get("prefixes") or ():
        if row.get("system_prompt") is not None or row.get("tools_json") is not None:
            return f"prefix {row.get('sha256')} carries its texts, not their hashes (a payload from another build)"
        for table, cell in (("prefix_prompts", "system_prompt_sha256"), ("prefix_tools", "tools_sha256")):
            if row.get(cell) is not None and row[cell] not in held[table]:
                return f"prefix {row.get('sha256')} names a {table} body the payload does not carry"
    return None
_IMPORT_SIDECARS = _d("move.insert.sidecars", """
    INSERT INTO session_runtime (session_id, sidecars_json, updated_at) VALUES (?1, ?2, ?3)
    ON CONFLICT(session_id) DO UPDATE SET sidecars_json = excluded.sidecars_json, updated_at = excluded.updated_at""")
_PRESENT = _d("move.present", "SELECT 1 FROM sessions WHERE id = ?")
_DETACH_CHILDREN = _d("move.detach_children", "UPDATE links SET from_session_id = NULL WHERE from_session_id = ?")
_TITLE_TAKEN = _d("move.title_taken", "SELECT EXISTS (SELECT 1 FROM sessions WHERE title = ?1)")


def _held(aliases: int, tables: Mapping[str, Any]) -> dict[str, int]:
    """``aliases`` alias rows (a payload's alias collection) and each non-NULL segment cell of ``tables``' rows, by
    ``<table>.<column>``."""
    held = {ALIAS_TABLE: aliases}
    for table, rows in tables.items():
        for row in rows or ():
            for column in SEGMENT_COLUMNS.intersection(row):
                if row[column] is not None:
                    held[f"{table}.{column}"] = held.get(f"{table}.{column}", 0) + 1
    return held


class V2ProfileRepairAdmin(AdminTarget):
    """Per-store crossed-profile identity: find, relabel, sever, move, and settle routing and topic rows."""

    # ---------------- finders

    def find_crossed_profile_sessions(self, owner: str) -> dict[str, list[dict[str, Any]]]:
        """Keyed sessions whose identity disagrees with itself or with this store. ``mislabelled``: the origin's
        profile label names a profile other than its own key's. ``foreign``: the key's profile is not ``owner``.
        ``crossed_parents``: child and parent are both keyed and name different profiles. A row can appear in more
        than one list; rows come in creation order."""
        found: dict[str, list[dict[str, Any]]] = {"mislabelled": [], "foreign": [], "crossed_parents": []}
        if self._absent():
            return found
        with self._reader() as conn:
            rows = _dicts(conn.execute(_KEYED))
        for row in sorted(rows, key=lambda r: (r["created_at"], r["id"])):
            key_profile = session_key_profile(row["session_key"])
            if key_profile is None:
                continue
            label = _label(row["profile_name"])
            if label is not None and label != key_profile:
                found["mislabelled"].append({"id": row["id"], "session_key": row["session_key"],
                                             "profile_name": label, "key_profile": key_profile})
            if key_profile != owner:
                found["foreign"].append({"id": row["id"], "session_key": row["session_key"],
                                         "key_profile": key_profile, "message_count": int(row["message_count"] or 0),
                                         "parent_session_id": row["parent_session_id"],
                                         "ledgered": bool(row["ledgered"])})
            parent_profile = session_key_profile(row["parent_key"])
            if parent_profile is not None and parent_profile != key_profile:
                found["crossed_parents"].append({"id": row["id"], "key_profile": key_profile,
                                                 "parent_session_id": row["parent_session_id"],
                                                 "parent_profile": parent_profile})
        return found

    @staticmethod
    def _route_dict(row: Any) -> dict[str, Any]:
        return {"scope": row[0], "session_key": row[1], "entry_json": row[2], "updated_at": row[3]}

    def list_gateway_routing_rows(self) -> list[dict[str, Any]]:
        """Every routing row as ``{scope, session_key, entry_json, updated_at}``, by scope then key."""
        if self._absent():
            return []
        with self._reader() as conn:
            return [self._route_dict(row) for row in conn.execute(_ROUTES).fetchall()]

    def gateway_routing_row(self, scope: str, keys: Iterable[str]) -> dict[str, Any] | None:
        """The first of ``keys``, in order, holding a routing row under ``scope``; None when none does."""
        wanted = list(keys)
        if self._absent() or not wanted:
            return None
        with self._reader() as conn:
            for key in wanted:
                row = conn.execute(_ROUTE, (scope, key)).fetchone()
                if row is not None:
                    return self._route_dict(row)
        return None

    def stale_legacy_receipt_ids(self, profile: str) -> list[str]:
        """Sessions already keyed to ``profile``'s namespace whose policy or API-binding receipt still routes the
        legacy ``agent:main:`` namespace (what an older rekey of only the key left behind); sorted."""
        if self._absent():
            return []
        low, high = _key_range(_namespace(profile) + ":")
        with self._reader() as conn:
            rows = conn.execute(_RECEIPTS_OF_NAMESPACE, (low, high)).fetchall()
        return sorted({row[0] for row in rows
                       if any(str((_receipt(text) or {}).get("route") or "").startswith(_LEGACY_MAIN_PREFIX)
                              for text in row[1:])})

    def find_profile_less_telegram_topic_rows(self) -> list[dict[str, Any]]:
        """Topic bindings labelled ``default`` whose key names a named profile (written before the multiplexer
        stamped the routed profile)."""
        if self._absent():
            return []
        with self._reader() as conn:
            rows = _dicts(conn.execute(_DEFAULT_TOPICS))
        out = []
        for row in rows:
            key_profile = session_key_profile(row["session_key"])
            if key_profile not in (None, "default"):
                out.append({**row, "key_profile": key_profile})
        return out

    def count_messages_all(self, session_id: str) -> int:
        """Every log entry of the session, whatever its kind; 0 without a store."""
        if self._absent():
            return 0
        with self._reader() as conn:
            return int(conn.execute(_COUNT_ALL, (session_id,)).fetchone()[0])

    def key_profiles_for_chat(self, platform: str, chat_id: str) -> set[str]:
        """The profiles whose keyed sessions hold ``(platform, chat_id)`` in this store."""
        if self._absent():
            return set()
        with self._reader() as conn:
            keys = [row[0] for row in conn.execute(_CHAT_KEYS, (platform, str(chat_id))).fetchall()]
        return {p for p in map(session_key_profile, keys) if p is not None}

    # ---------------- in-store fixers

    def relabel_sessions_to_key_profile(self, ids: Iterable[str]) -> int:
        """Set each origin's profile label to the profile its own key names, re-derived inside the transaction;
        returns the rows changed."""
        wanted = list(ids)
        if not wanted:
            return 0

        def apply(conn: Any) -> int:
            rows = conn.execute(_ORIGINS_OF, (_ids(wanted),)).fetchall()
            changes = [(target, sid) for sid, key, _text in rows if (target := session_key_profile(key)) is not None]
            changed = conn.executemany(_RELABEL, changes).rowcount if changes else 0
            if changed:
                bump_session_projection_revision(conn)
            return changed

        with self._writer("relabel_sessions_to_key_profile") as holder:
            return holder.write(apply)

    def sever_crossed_parents(self, ids: Iterable[str]) -> int:
        """Detach each session from a parent keyed under another profile, only while the crossing still holds; the
        edge keeps its kind. Returns the rows changed."""
        wanted = list(ids)
        if not wanted:
            return 0

        def apply(conn: Any) -> int:
            crossed = [(sid,) for sid, key, parent_key in conn.execute(_PARENTS_OF, (_ids(wanted),)).fetchall()
                       if None not in (mine := session_key_profile(key), theirs := session_key_profile(parent_key))
                       and mine != theirs]
            severed = conn.executemany(_SEVER, crossed).rowcount if crossed else 0
            if severed:
                bump_session_projection_revision(conn)
            return severed

        with self._writer("sever_crossed_parents") as holder:
            return holder.write(apply)

    def rekey_legacy_main_sessions(self, ids: Iterable[str], profile: str) -> int:
        """``agent:main:...`` -> the profile's namespace for each session a standalone gateway keyed before its
        profile was multiplexed: the origin (key, label, origin profile), its policy and API-binding receipts and
        every routing row of its legacy routes, in ONE write transaction. A route already present under the new key
        wins and the legacy duplicate is dropped. Returns the origins renamed."""
        wanted = list(dict.fromkeys(ids))
        if not wanted:
            return 0
        new_ns = _namespace(profile) + ":"

        def apply(conn: Any) -> int:
            changed = texts = 0
            legacy: set[str] = {f"{_LEGACY_MAIN_PREFIX}local:dm:{sid}" for sid in wanted}
            for sid, key, text in conn.execute(_ORIGINS_OF, (_ids(wanted),)).fetchall():
                if isinstance(key, str) and key.startswith(_LEGACY_MAIN_PREFIX):
                    legacy.add(key)
                    changed += conn.execute(_REKEY_ORIGIN, (new_ns + key[len(_LEGACY_MAIN_PREFIX):], profile,
                                                            _rekey_origin(text, profile), sid, key)).rowcount
                elif isinstance(key, str) and key.startswith(new_ns) and _rekey_origin(text, profile) != text:
                    texts += conn.execute(_SET_ORIGIN_TEXT, (_rekey_origin(text, profile), sid)).rowcount
            for sid in wanted:
                for prefix in (_LOCAL_RECEIPT_KEY, _API_RECEIPT_KEY):
                    row = conn.execute(_LOCAL_RECEIPT, (prefix + sid,)).fetchone()
                    if row is not None and (fixed := _rekey_receipt(row[1], new_ns, profile, legacy)) != row[1]:
                        conn.execute(_SET_LOCAL_RECEIPT, (fixed, row[0], *receipt_typed_text(fixed)))
                for prefix in (_POLICY_META_PREFIX, _API_BINDING_META_PREFIX):
                    row = conn.execute(_META, (prefix + sid,)).fetchone()
                    if row is not None and (fixed := _rekey_receipt(row[1], new_ns, profile, legacy)) != row[1]:
                        conn.execute(_SET_META, (fixed, row[0]))
            for rowid, scope, key, entry in conn.execute(_LEGACY_ROUTES).fetchall():
                if key not in legacy:
                    continue
                new_key = new_ns + key[len(_LEGACY_MAIN_PREFIX):]
                if conn.execute(_ROUTE_TAKEN, (scope, new_key, rowid)).fetchone():
                    conn.execute(_DROP_ROUTE_ROW, (rowid,))
                else:
                    conn.execute(_MOVE_ROUTE_ROW, (new_key, _rekey_route_entry(entry, new_ns, profile), rowid))
            if changed or texts:
                bump_session_projection_revision(conn)
            return changed

        with self._writer("rekey_legacy_main_sessions") as holder:
            return holder.write(apply)

    def delete_gateway_routing_rows(self, rows: Iterable[tuple[str, str]]) -> int:
        """Delete the ``(scope, session_key)`` routing rows; returns how many went."""
        wanted = [tuple(row) for row in rows]
        if not wanted:
            return 0
        with self._writer("delete_gateway_routing_rows") as holder:
            return holder.write(lambda conn: conn.executemany(_DELETE_ROUTE, wanted).rowcount)

    def insert_gateway_routing_rows_if_absent(self, rows: Iterable[tuple[str, str, str, float]]) -> int:
        """Adopt ``(scope, session_key, entry_json, updated_at)`` rows another store held for this one's routing
        index; an existing key (the row the gateway loads) wins, and an entry that is not JSON is skipped. Returns
        how many were added."""
        wanted = [tuple(row) for row in rows]
        if not wanted:
            return 0
        with self._writer("insert_gateway_routing_rows_if_absent") as holder:
            return holder.write(lambda conn: conn.executemany(_INSERT_ROUTE, wanted).rowcount)

    def relabel_telegram_topic_rows(self, rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
        """Stamp the key's profile onto ``default``-labelled topic bindings (and the chat's mode row when only the
        default one exists); a binding that collides with one the named profile already wrote is the stale duplicate
        and is removed. Returns the counts by outcome."""
        wanted = list(rows)
        counts = dict(_EMPTY_TOPIC_COUNTS)
        if not wanted:
            return counts

        def apply(conn: Any) -> dict[str, int]:
            for row in wanted:
                target = session_key_profile(row["session_key"])
                if target in (None, "default"):
                    continue
                chat_id, thread_id = row["chat_id"], row["thread_id"]
                if conn.execute(_TOPIC_TAKEN, (target, chat_id, thread_id)).fetchone():
                    counts["bindings_duplicates_removed"] += conn.execute(_DROP_DEFAULT_TOPIC,
                                                                          (chat_id, thread_id)).rowcount
                else:
                    counts["bindings_relabelled"] += conn.execute(_RELABEL_TOPIC, (target, chat_id, thread_id)).rowcount
                if conn.execute(_MODE_TAKEN, (target, chat_id)).fetchone() is None:
                    counts["mode_rows_relabelled"] += conn.execute(_RELABEL_MODE, (target, chat_id)).rowcount
            return counts

        with self._writer("relabel_telegram_topic_rows") as holder:
            return holder.write(apply)

    # ---------------- cross-store move

    def export_session_for_move(self, session_id: str) -> dict[str, Any] | None:
        """Everything the target store needs to hold the session as its own: ``session`` (its row, with
        ``parent_session_id`` from its inbound edge), ``messages`` (every log entry, whatever its kind), ``tables``
        (each session-scoped table's rows, the principals, prefixes and prefix bodies they name included) and
        ``payloads`` (the bodies its parts name). None when absent; ``SessionLedgered`` when turn or run ledger rows
        name it."""
        if self._absent():
            return None
        with self._reader() as conn:
            session = _dicts(conn.execute(_EXPORT["sessions"], (session_id,)))
            if not session:
                return None
            if conn.execute(_LEDGERED, (session_id,)).fetchone()[0]:
                raise SessionLedgered(SessionId(session_id))
            tables = {table: _dicts(conn.execute(sql, (session_id,))) for table, sql in _EXPORT.items()}
            payloads = _dicts(conn.execute(_EXPORT_PAYLOADS, (session_id,)))
        for table in ("prefixes", "prefix_prompts", "prefix_tools"):
            tables[table] = list({row["sha256"]: row for row in tables[table]}.values())
        payloads = list({row["sha256"]: row for row in payloads}.values())
        links = tables["links"]
        row = {**session[0], "parent_session_id": links[0]["from_session_id"] if links else None}
        return {"session": row, "messages": tables["messages"], "tables": tables, "payloads": payloads}

    def import_moved_session(self, payload: Mapping[str, Any], *, profile_name: str) -> Literal["present", "imported"]:
        """Insert a moved session into this store as ``profile_name``'s: ``present`` when the id already exists (an
        earlier run copied but did not delete), else ``imported``. The parent edge keeps its kind but points at the
        parent only when the parent is already here; a title another session here holds gets the moved row's id tail.
        Bodies are written to ``payloads.db`` before the record names them. A payload carrying alias rows or a non-NULL
        segment value is refused before anything is written."""
        session_id = payload["session"]["id"]
        # One snapshot of the rows the import reads, each read once: the refusal checks the rows it inserts.
        given: Mapping[str, Any] = payload["tables"]
        tables = {table: [dict(row) for row in given.get(table) or ()]
                  for table in (*_IMPORT, "session_runtime", ALIAS_TABLE)}
        found = alias_data_refusal(_held(len(tables.pop(ALIAS_TABLE)), tables))
        if found is not None:
            raise ValueError(f"The moved session {session_id} {found}. A move cannot carry session aliases or segment "
                             "values: nothing was imported. Export it again from a store that holds none.")
        if (fault := _prefix_body_fault(tables)) is not None:
            raise PermanentStoreError(f"import_moved_session refused for {session_id}: {fault}; nothing was written")
        with self._writer("import_moved_session") as holder:
            with holder.read() as conn:
                if conn.execute(_PRESENT, (session_id,)).fetchone():
                    return "present"
            bodies: list[dict[str, Any]] = list(payload.get("payloads") or ())
            if bodies:
                holder.write(lambda conn: _IMPORT_PAYLOAD.many(conn, bodies), file="payloads")

            def apply(conn: Any) -> Literal["present", "imported"]:
                if conn.execute(_PRESENT, (session_id,)).fetchone():
                    return "present"
                rows = {table: [dict(row) for row in tables[table]] for table in _IMPORT}

                def untaken(title: Any) -> Any:
                    if title is None or not conn.execute(_TITLE_TAKEN, (title,)).fetchone()[0]:
                        return title
                    suffix = f" ({session_id[-12:]})"
                    return title[:MAX_TITLE_LENGTH - len(suffix)] + suffix

                for row in rows["sessions"]:
                    row["title"] = untaken(row.get("title"))
                for row in rows["links"]:
                    parent = row.get("from_session_id")
                    if parent is not None and not conn.execute(_PRESENT, (parent,)).fetchone():
                        row.update(from_session_id=None, from_seq=None)
                for row in rows["session_origins"]:
                    row["profile_name"] = profile_name
                for table in ("principals", "sessions", "links", "session_origins", "session_views",
                              "prefix_prompts", "prefix_tools", "prefixes", "automations"):
                    _IMPORT[table].many(conn, rows[table])
                new_ids: dict[int, int] = {}
                messages = _IMPORT["messages"]
                for row in rows["messages"]:
                    row["turn_id"] = None                     # a moved session carries no ledger
                    new_ids[row["id"]] = conn.execute(messages.sql, messages.values(row)).lastrowid
                for row in rows["parts"] + rows["reactions"]:
                    row["message_id"] = new_ids[row["message_id"]]
                reactions = _IMPORT["reactions"]
                new_reactions: dict[int, int] = {}
                for row in rows["reactions"]:
                    new_reactions[row["id"]] = conn.execute(reactions.sql, reactions.values(row)).lastrowid
                for row in rows["reaction_takes"]:
                    row["reaction_id"] = new_reactions[row["reaction_id"]]
                for row in rows["usage"]:
                    row["turn_id"] = None
                for table in ("parts", "reaction_takes", "usage"):
                    _IMPORT[table].many(conn, rows[table])
                now = time.time()
                sidecars = [(row["session_id"], row["sidecars_json"], now) for row in tables.get("session_runtime") or ()]
                if sidecars:
                    conn.executemany(_IMPORT_SIDECARS, sidecars)
                bump_session_projection_revision(conn)
                return "imported"

            return holder.write(apply)

    def delete_moved_session(self, session_id: str) -> bool:
        """Remove a session this store no longer owns after the target confirmed it, through the shared delete engine
        (the schema's cascades, then the post-commit purge of its derived rows); whether it was removed. Children left
        behind are detached first, so a delegate child that did not move stays; the routes are the caller's to fix."""
        with self._writer("delete_moved_session") as holder:
            def apply(conn: Any) -> Optional[delete_engine.DeleteTxnResult]:
                if not conn.execute(_PRESENT, (session_id,)).fetchone():
                    return None
                conn.execute(_DETACH_CHILDREN, (session_id,))
                return delete_engine.execute_delete_in_txn(conn, [session_id], mode="discard")

            result = holder.write(apply)
            if result is None:
                return False
            delete_engine.post_commit_purge(holder, result)
        return session_id in result.deleted
