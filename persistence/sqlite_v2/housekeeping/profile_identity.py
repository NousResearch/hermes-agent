"""``ProfileIdentityRepository`` on sqlite-v2: the profile rekey and purge of the bound ``state.db``, each one write
transaction.

Where each identity shape lives: a session's owner tag, key and origin payload on ``session_origins`` (``profile_name``,
``session_key``, ``origin_text``), heartbeat owners on ``backends.profile``, the delivery obligations on the
address-keyed ``deliveries`` rows (``platform`` set; ``adapter_profile`` and ``session_key``), the telegram topic rows
on ``topic_modes`` and ``topic_bindings``, routing entries on ``routes`` (key and the entry's ``session_key`` and
``origin.profile``), and the API binding and local creation receipts on ``receipts`` (kinds ``bind`` at ``bind:<id>``
and ``create`` at ``create:<id>``, the receipt in ``result_json``). Every table exists in every store, so every count
is present. A namespace is matched as a literal key prefix (a ``[ns, ns')`` range, ``;`` sorting right after ``:``).
"""

from __future__ import annotations

import dataclasses
import json
import time
from typing import Any, Mapping, Optional

from persistence.housekeeping.profile_identity import (
    ProfileIdentityCollision, ProfilePurgeCounts, ProfileRekeyCounts, profile_namespace, rehome_text,
)

from .. import sql_registry
from .._backend import register_repository, translated
from .._holder import TRANSCRIPT_WRITE_PATIENCE_S
from ..conversation._messages_log import append_edit, transcript_write
from ..conversation._messages_rows import load_ids
from ..conversation._parts import API_CONTENT_SLOT, CONTENT_SLOT
from ..conversation._payloads import fill, spill
from ..ddl.state import receipt_typed_text
from .projections_maint import bump_session_projection_revision

__all__ = ["SQLiteV2ProfileIdentityRepository"]

_ADMIN_SCAN = "a profile rename or purge is a rare admin write; it reads the table once"

# Parameters of the namespace statements: ?1 and ?2 bound the old namespace, ?3 is the new one and ?4 the first
# character after the old one.
_ROUTE_COLLISION = sql_registry.declare(
    "profile_identity.collision.routes", "admin",
    """SELECT o.route_scope, ?3 || substr(o.session_key, ?4) FROM routes o
         CROSS JOIN routes t ON t.route_scope = o.route_scope AND t.session_key = ?3 || substr(o.session_key, ?4)
       WHERE +o.session_key >= ?1 AND +o.session_key < ?2 LIMIT 1""",
    reason=f"{_ADMIN_SCAN} (routes has no session-key-leading index); each candidate probes its target by the unique key",
    expect="SCAN o",
)
_MODE_COLLISION = sql_registry.declare(
    "profile_identity.collision.topic_modes", "admin",
    """SELECT 1 FROM topic_modes o CROSS JOIN topic_modes t ON t.profile_name = ?1 AND t.chat_id = o.chat_id
       WHERE o.profile_name = ?2 LIMIT 1""",
)
_BINDING_COLLISION = sql_registry.declare(
    "profile_identity.collision.topic_bindings", "admin",
    """SELECT 1 FROM topic_bindings o
         CROSS JOIN topic_bindings t ON t.profile_name = ?1 AND t.chat_id = o.chat_id AND t.thread_id = o.thread_id
       WHERE o.profile_name = ?2 LIMIT 1""",
)
_ORIGIN_PROFILE = sql_registry.declare(
    "profile_identity.origins.profile", "admin",
    "UPDATE session_origins AS o SET profile_name = ?1, updated_at = ?3 WHERE o.profile_name = ?2",
    reason=f"{_ADMIN_SCAN} (no index on the owner tag)",
    expect="SCAN o",
)
_ORIGIN_KEY = sql_registry.declare(
    "profile_identity.origins.key", "admin",
    """UPDATE session_origins AS o SET session_key = ?3 || substr(o.session_key, ?4), updated_at = ?5
       WHERE o.session_key >= ?1 AND o.session_key < ?2""",
)
_ORIGIN_PAYLOAD = sql_registry.declare(
    "profile_identity.origins.payload", "admin",
    """UPDATE session_origins AS o SET origin_text = json_set(o.origin_text, '$.profile', ?1), updated_at = ?3
       WHERE o.origin_text IS NOT NULL AND json_type(o.origin_text) = 'object'
         AND json_type(o.origin_text, '$.profile') = 'text' AND json_extract(o.origin_text, '$.profile') = ?2""",
    reason=f"{_ADMIN_SCAN} (the profile lives inside the origin payload)",
    expect="SCAN o",
)
_HEARTBEATS = sql_registry.declare(
    "profile_identity.backends.rekey", "admin",
    "UPDATE backends AS b SET profile = ?1 WHERE b.profile = ?2",
    reason=f"{_ADMIN_SCAN}: backends holds one row per running gateway",
    expect="SCAN b",
)
_OBLIGATION_PROFILE = sql_registry.declare(
    "profile_identity.deliveries.profile", "admin",
    "UPDATE deliveries AS d SET adapter_profile = ?1 WHERE d.platform IS NOT NULL AND d.adapter_profile = ?2",
    reason=f"{_ADMIN_SCAN}; the obligation ledger is capped",
    expect="SCAN d",
)
_OBLIGATION_KEY = sql_registry.declare(
    "profile_identity.deliveries.key", "admin",
    """UPDATE deliveries AS d SET session_key = ?3 || substr(d.session_key, ?4)
       WHERE d.platform IS NOT NULL AND d.session_key >= ?1 AND d.session_key < ?2""",
)
_MODE_PROFILE = sql_registry.declare(
    "profile_identity.topic_modes.rekey", "admin",
    "UPDATE topic_modes AS m SET profile_name = ?1 WHERE m.profile_name = ?2",
)
_BINDING_PROFILE = sql_registry.declare(
    "profile_identity.topic_bindings.rekey", "admin",
    "UPDATE topic_bindings AS b SET profile_name = ?1 WHERE b.profile_name = ?2",
)
_BINDING_KEY = sql_registry.declare(
    "profile_identity.topic_bindings.key", "admin",
    """UPDATE topic_bindings AS b SET session_key = ?3 || substr(b.session_key, ?4)
       WHERE b.session_key >= ?1 AND b.session_key < ?2""",
    reason=f"{_ADMIN_SCAN} (topic bindings are keyed by chat, not by session key)",
    expect="SCAN b",
)
_ROUTES = sql_registry.declare(
    "profile_identity.routes.read", "admin",
    "SELECT r.rowid, r.session_key, r.entry_text FROM routes r WHERE +r.session_key >= ?1 AND +r.session_key < ?2",
    reason=f"{_ADMIN_SCAN} (routes has no session-key-leading index)",
    expect="SCAN r",
)
_ROUTE_SET = sql_registry.declare(
    "profile_identity.routes.set", "admin",
    "UPDATE routes AS r SET session_key = ?1, entry_text = ?2 WHERE r.rowid = ?3",
)
# The rows a rehome could change: each row whose content or api_content part (its own, or an edit's over it) holds one
# of the old texts ?1 (a JSON array) inline, or is spilled (its whole body is checked once read). Answers the row's
# ``messages`` entry, the one ``load_ids`` reads with its edits overlaid.
_REHOME_CANDIDATES = sql_registry.declare(
    "profile_identity.rehome.candidates", "admin",
    f"""SELECT DISTINCT b.session_id, b.id FROM parts p
         CROSS JOIN messages m ON m.id = p.message_id
         CROSS JOIN messages b ON b.session_id = m.session_id
                              AND b.seq = CASE WHEN m.kind = 'edit' THEN m.from_seq ELSE m.seq END
       WHERE +p.ordinal IN ({CONTENT_SLOT}, {API_CONTENT_SLOT})
         AND (p.blob_sha256 IS NOT NULL OR EXISTS (SELECT 1 FROM json_each(?1) f WHERE instr(p.body, f.value) > 0))""",
    reason="a profile's move to another home is a rare admin write; it reads every content part once",
    expect="SCAN p",
)
_RECEIPTS = {
    kind: sql_registry.declare(
        f"profile_identity.receipts.{kind}", "admin",
        f"SELECT k.key, k.result_json FROM receipts k WHERE k.key >= '{kind}:' AND k.key < '{kind};' AND k.kind = '{kind}'",
    )
    for kind in ("bind", "create")
}
_RECEIPT_SET = sql_registry.declare(
    "profile_identity.receipts.set", "admin",
    "UPDATE receipts AS k SET result_json = ?1, r_session_id = ?3, r_lineage = ?4, r_target = ?5, r_route = ?6, r_oper"
    "ation = ?7, r_status = ?8, r_revision = ?9, r_branched = ?10 WHERE k.key = ?2")
# Whether a rekey of ?3 (keys in [?1, ?2)) could change or refuse anything outside the receipts: a row any rekey
# statement would touch, or a collision probe's own side (each needs an old row). Read before the write transaction so
# an absent profile never takes the writer lock; the receipts are checked by ``_RECEIPT_MEMBERS``. One scan of
# session_origins answers both the owner column and the origin payload (the payload term is the rekey UPDATE's own
# predicate, so malformed origin JSON raises as the UPDATE would).
_REKEY_PRESENT = sql_registry.declare(
    "profile_identity.rekey.present", "admin",
    """SELECT EXISTS (SELECT 1 FROM session_origins o WHERE o.profile_name = ?3
        OR (o.origin_text IS NOT NULL AND json_type(o.origin_text) = 'object'
            AND json_type(o.origin_text, '$.profile') = 'text' AND json_extract(o.origin_text, '$.profile') = ?3))
    OR EXISTS (SELECT 1 FROM session_origins o WHERE o.session_key >= ?1 AND o.session_key < ?2)
    OR EXISTS (SELECT 1 FROM backends b WHERE b.profile = ?3)
    OR EXISTS (SELECT 1 FROM deliveries d WHERE d.platform IS NOT NULL AND d.adapter_profile = ?3)
    OR EXISTS (SELECT 1 FROM deliveries d WHERE d.platform IS NOT NULL AND d.session_key >= ?1 AND d.session_key < ?2)
    OR EXISTS (SELECT 1 FROM topic_modes m WHERE m.profile_name = ?3)
    OR EXISTS (SELECT 1 FROM topic_bindings b WHERE b.profile_name = ?3 OR (b.session_key >= ?1 AND b.session_key < ?2))
    OR EXISTS (SELECT 1 FROM routes r WHERE +r.session_key >= ?1 AND +r.session_key < ?2)""",
    reason=f"{_ADMIN_SCAN}, on a reader: the rekey statements' own predicates as existence probes, each stopping at "
           "its first row",
    expect="SCAN o",
)
# The two members of each bind/create receipt a rekey reads (``_move``): every top-level ``route`` and ``entry`` member
# with its node id (document order: the last of a repeated key wins, as it does for ``json.loads``), its JSON type and
# its value (a string's UTF-8 bytes, decoded with ``surrogatepass`` as ``json.loads`` keeps a lone surrogate; an
# object's JSON text, its own escapes and repeated keys kept). The rest of a receipt (its policy text, most of its
# size) never leaves SQLite. ``result_json`` is NULL or valid JSON (the table's CHECK), so ``json_each`` reads every row.
# Only a receipt (``c``) that could move is read: one with a ``route`` string in the old namespace [?1, ?2), or an
# ``entry`` object whose ``session_key`` string is in it or whose ``origin`` object's ``profile`` is the old name ?3.
# Every repeated key is tested (``json_each`` lists each; ``json.loads`` keeps the last) and keys and values are
# compared decoded, so this is a superset of what ``_move`` matches; ``_move`` then decides on these alone, and an
# absent profile carries no member into Python.
_ENTRY = "json_each(CASE WHEN {0}.type = 'object' THEN {0}.value END)"
_RECEIPT_MEMBERS = {
    kind: sql_registry.declare(
        f"profile_identity.receipts.{kind}.members", "admin",
        f"""WITH c(key, result_json) AS MATERIALIZED (
             SELECT k.key, k.result_json FROM receipts k
             WHERE k.key >= '{kind}:' AND k.key < '{kind};' AND k.kind = '{kind}' AND EXISTS (
               SELECT 1 FROM json_each(k.result_json) m
               WHERE (m.key = 'route' AND m.type = 'text' AND m.atom >= ?1 AND m.atom < ?2)
                  OR (m.key = 'entry' AND m.type = 'object' AND (
                      EXISTS (SELECT 1 FROM {_ENTRY.format('m')} s
                              WHERE s.key = 'session_key' AND s.type = 'text' AND s.atom >= ?1 AND s.atom < ?2)
                      OR EXISTS (SELECT 1 FROM {_ENTRY.format('m')} o CROSS JOIN {_ENTRY.format('o')} p
                                 WHERE o.key = 'origin' AND p.key = 'profile' AND p.type = 'text' AND p.atom = ?3)))))
           SELECT c.key, d.key, d.id, d.type, CASE WHEN d.type = 'text' THEN CAST(d.value AS BLOB) ELSE d.value END
           FROM c CROSS JOIN json_each(c.result_json) d WHERE d.key IN ('route', 'entry')""",
        reason="the receipts of the key range, each tested once by json_each over its top-level members and its "
               "entry's (the candidates kept in c); json_each walks each candidate's top-level members",
        expect="VIRTUAL TABLE INDEX",
    )
    for kind in ("bind", "create")
}
_PURGE_ROUTES = sql_registry.declare(
    "profile_identity.purge.routes", "admin",
    "DELETE FROM routes AS r WHERE +r.session_key >= ?1 AND +r.session_key < ?2",
    reason=f"{_ADMIN_SCAN} (routes has no session-key-leading index)",
    expect="SCAN r",
)
_PURGE_HEARTBEATS = sql_registry.declare(
    "profile_identity.purge.backends", "admin",
    "DELETE FROM backends AS b WHERE b.profile = ?1",
    reason=f"{_ADMIN_SCAN}: backends holds one row per running gateway",
    expect="SCAN b",
)
# Terminalize, never hard-delete: a pending obligation is delivery state someone may still care about, and the
# ledger's own retention prunes abandoned rows; delivered history is left as it was.
_PURGE_OBLIGATIONS = sql_registry.declare(
    "profile_identity.purge.deliveries", "admin",
    """UPDATE deliveries AS d SET state = 'abandoned', updated_at = ?4
       WHERE d.platform IS NOT NULL AND (d.adapter_profile = ?1 OR (d.session_key >= ?2 AND d.session_key < ?3))
         AND d.state NOT IN ('delivered', 'abandoned')""",
    reason=f"{_ADMIN_SCAN}; the obligation ledger is capped",
    expect="SCAN d",
)
_PURGE_MODES = sql_registry.declare(
    "profile_identity.purge.topic_modes", "admin", "DELETE FROM topic_modes AS m WHERE m.profile_name = ?1")
# A rename moves a binding's key namespace with its owner tag, so the purge matches either.
_PURGE_BINDINGS = sql_registry.declare(
    "profile_identity.purge.topic_bindings", "admin",
    "DELETE FROM topic_bindings AS b WHERE b.profile_name = ?1 OR (b.session_key >= ?2 AND b.session_key < ?3)",
    reason=f"{_ADMIN_SCAN} (topic bindings are keyed by chat, not by session key)",
    expect="SCAN b",
)


def _bounds(namespace: str) -> tuple[str, str]:
    """``(low, high)`` of every key with the literal prefix ``namespace`` (which ends in ``:``)."""
    return namespace, namespace[:-1] + ";"


def _moved_key(key: object, old_ns: str, new_ns: str) -> Optional[str]:
    """``key`` moved from the old namespace to the new one, or None when it is not a string in the old one."""
    if isinstance(key, str) and key.startswith(old_ns):
        return new_ns + key[len(old_ns):]
    return None


def _rekey_entry(entry: dict[str, Any], old: str, new: str) -> bool:
    """Move one serialized session entry (a routing entry, a receipt's entry): its key namespace and its
    ``origin.profile``. True when either changed."""
    changed = False
    if (key := _moved_key(entry.get("session_key"), profile_namespace(old), profile_namespace(new))) is not None:
        entry["session_key"] = key
        changed = True
    origin = entry.get("origin")
    if isinstance(origin, dict) and origin.get("profile") == old:
        origin["profile"] = new
        changed = True
    return changed


def _decoded(raw: Any) -> Optional[dict[str, Any]]:
    try:
        value = json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _moved_receipt(raw: Any, old: str, new: str, homes: Optional[tuple[str, str]] = None) -> Optional[str]:
    """One stored receipt with what a rename would strand moved (its ``route`` and entry; ``profile_id`` stays, it is
    the home that minted the receipt; with ``homes``, a credential reference of the departed home), or None when
    nothing in it changed."""
    receipt = _decoded(raw)
    if receipt is None:
        return None
    moved = _move(receipt, old, new)
    if homes is not None and _rebind_config_reference(receipt, homes):
        moved = True
    return json.dumps(receipt, ensure_ascii=False) if moved else None


def _rebind_config_reference(payload: dict[str, Any], homes: tuple[str, str]) -> bool:
    """Point a frozen ``profile-config-v1`` credential reference stamped by the departed home ``homes[0]`` at the moved
    home ``homes[1]`` (its ``home`` and ``profile``); fingerprints and bindings stay. True when it changed (main
    e4af3ddec61, bc4f6b9874c)."""
    from gateway.session_policy_credentials import PREFIX
    policy = payload.get("policy")
    if not isinstance(policy, dict):
        return False
    ref = policy.get("config_secret_ref")
    source = _decoded(ref[len(PREFIX):]) if isinstance(ref, str) and ref.startswith(PREFIX) else None
    if source is None or source.get("home") != homes[0] or source.get("profile") != homes[0]:
        return False
    policy["config_secret_ref"] = PREFIX + json.dumps(dict(source, home=homes[1], profile=homes[1]), sort_keys=True)
    return True


def _rebind_policy_homes(conn: Any, moved: list[tuple[str, str]]) -> int:
    """Point the frozen config credential references in the local creation receipts stamped by a departed home at its
    new one. Returns how many receipts changed."""
    changed: list[tuple[str, ...]] = []
    for key, raw in conn.execute(_RECEIPTS["create"]).fetchall():
        if (receipt := _decoded(raw)) is None:
            continue
        if any(_rebind_config_reference(receipt, pair) for pair in moved):
            text = json.dumps(receipt, ensure_ascii=False)
            changed.append((text, key, *receipt_typed_text(text)))
    if changed:
        conn.executemany(_RECEIPT_SET, changed)
    return len(changed)


def _pairs(mapping: Optional[Mapping[str, str]]) -> list[tuple[str, str]]:
    return [(old, new) for old, new in (mapping or {}).items() if old and new and old != new]


def _stored_forms(text: str) -> set[str]:
    """``text`` as it can appear in a stored body: raw, and escaped inside JSON (ASCII-escaped and raw UTF-8)."""
    return {text, json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1]}


def _rewrite_strings(value: Any, pairs: list[tuple[str, str]]) -> Any:
    """``value`` (decoded JSON) with every string in it rewritten by ``pairs``."""
    if isinstance(value, str):
        return rehome_text(value, pairs)
    if isinstance(value, list):
        return [_rewrite_strings(item, pairs) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite_strings(item, pairs) for key, item in value.items()}
    return value


def _rehomed_body(fmt: str, text: Optional[str], pairs: list[tuple[str, str]]) -> Optional[str]:
    """A content or api_content body rewritten in the form it is stored (legacy's ``_rehomed``): structured content
    (format ``json``) decoded, rewritten and re-encoded as the append encodes it; text replaced as is. None when
    nothing moved."""
    if not text:
        return None
    if fmt == "json":
        try:
            decoded = json.loads(text)
        except ValueError:
            decoded = None
        else:
            rewritten = _rewrite_strings(decoded, pairs)
            return None if rewritten == decoded else json.dumps(rewritten, ensure_ascii=False)
    moved = rehome_text(text, pairs)
    return None if moved == text else moved


def _rehome_messages(conn: Any, holder: Any, pairs: list[tuple[str, str]]) -> int:
    """Rewrite every stored copy of a message's text (content and api_content) under ``pairs``: one ``edit`` entry per
    changed row carrying its rewritten parts, as every in-place rewrite on v2 is (legacy updates the columns). Returns
    how many rows changed."""
    forms: list[str] = []
    for form in sorted({form for old, _new in pairs for form in _stored_forms(old)}):
        if not forms or not form.startswith(forms[-1]):  # sorted: a prefix sorts right before its kin
            forms.append(form)
    by_session: dict[str, list[int]] = {}
    for session_id, entry_id in conn.execute(_REHOME_CANDIDATES, (json.dumps(forms),)).fetchall():
        by_session.setdefault(session_id, []).append(entry_id)
    changed = 0
    for session_id, ids in by_session.items():
        rows = load_ids(conn, session_id, ids, in_write=True)[0]
        fill(holder, rows)
        for row in rows:
            parts = []
            for part in row.parts:
                if part.ordinal not in (CONTENT_SLOT, API_CONTENT_SLOT):
                    continue
                if (body := _rehomed_body(part.format, part.text, pairs)) is not None:
                    parts.append(dataclasses.replace(part, body=body, blob_sha256=None, full=None))
            if not parts:
                continue
            (parts,) = spill(holder, [parts], patience_s=TRANSCRIPT_WRITE_PATIENCE_S)
            op = "content" if any(part.ordinal == CONTENT_SLOT for part in parts) else "api_content"
            append_edit(conn, session_id, row.seq, op, parts)
            changed += 1
    return changed


def _move(receipt: dict[str, Any], old: str, new: str) -> bool:
    """Move a decoded receipt's ``route`` and entry in place; True when either named the old profile. Reads no other
    member, so the rekey probe hands it those two alone (``_receipts_present``)."""
    moved = False
    if (route := _moved_key(receipt.get("route"), profile_namespace(old), profile_namespace(new))) is not None:
        receipt["route"] = route
        moved = True
    entry = receipt.get("entry")
    if isinstance(entry, dict) and _rekey_entry(entry, old, new):
        moved = True
    return moved


def _receipts_present(conn: Any, old: str, new: str) -> bool:
    """Whether a rekey would move any bind or create receipt: ``_move`` over each receipt's ``route`` and ``entry`` as
    ``json.loads`` decodes them (``_RECEIPT_MEMBERS``: the last of a repeated key, a string's lone surrogate kept), so
    the probe and the rewrite agree on every receipt without the receipts' other members leaving SQLite; only the
    receipts holding a string that names the old profile are read."""
    low, high = _bounds(profile_namespace(old))
    for statement in _RECEIPT_MEMBERS.values():
        receipts: dict[str, dict[str, tuple[int, Any]]] = {}
        for key, name, node, kind, value in conn.execute(statement, (low, high, old)):
            if kind == "text":
                value = bytes(value).decode("utf-8", "surrogatepass")
            elif kind == "object":
                try:
                    value = json.loads(value)
                except ValueError:                       # the whole receipt would not decode: _decoded's None
                    receipts[key] = {"": (node, None)}
                    continue
            members = receipts.setdefault(key, {})
            if "" not in members and node > members.get(name, (-1, None))[0]:
                members[name] = (node, value)
        for members in receipts.values():
            if "" not in members and _move({name: value for name, (_node, value) in members.items()}, old, new):
                return True
    return False


def _rekey_receipts(conn: Any, kind: str, old: str, new: str, homes: Optional[tuple[str, str]] = None) -> int:
    """Move the receipts of ``kind`` a rename would strand (``_moved_receipt``). Returns how many changed."""
    changed: list[tuple[str, str]] = []
    for key, raw in conn.execute(_RECEIPTS[kind]).fetchall():
        if (moved := _moved_receipt(raw, old, new, homes)) is not None:
            changed.append((moved, key, *receipt_typed_text(moved)))
    if changed:
        conn.executemany(_RECEIPT_SET, changed)
    return len(changed)


def _references_present(conn: Any, homes: tuple[str, str]) -> bool:
    """Whether a local creation receipt holds a credential reference the departed home ``homes[0]`` stamped (a rekey
    re-run repairs one a previous release left stale, after its route already moved)."""
    return any(_rebind_config_reference(receipt, homes) for _key, raw in conn.execute(_RECEIPTS["create"])
               if (receipt := _decoded(raw)) is not None)


def _rekey_routes(conn: Any, old: str, new: str, low: str, high: str) -> int:
    old_ns, new_ns = profile_namespace(old), profile_namespace(new)
    rows = conn.execute(_ROUTES, (low, high)).fetchall()
    updates = []
    for rowid, session_key, entry_text in rows:
        entry = _decoded(entry_text)
        if entry is not None:
            _rekey_entry(entry, old, new)
            entry_text = json.dumps(entry, ensure_ascii=False)
        updates.append((new_ns + session_key[len(old_ns):], entry_text, rowid))
    if updates:
        conn.executemany(_ROUTE_SET, updates)
    return len(rows)


class SQLiteV2ProfileIdentityRepository:
    """Profile identity rewrite and purge inside the bound profile's ``state.db``."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def rekey_profile(self, old_name: str, new_name: str) -> ProfileRekeyCounts:
        old, new = (old_name or "").strip(), (new_name or "").strip()
        if not old or not new or old == new:
            return ProfileRekeyCounts()
        old_ns, new_ns = profile_namespace(old), profile_namespace(new)
        low, high = _bounds(old_ns)
        keyed = (low, high, new_ns, len(old_ns) + 1)
        # In the renamed profile's own store, a credential reference the departed home stamped follows the move.
        home = self._store.scope.profile_dir
        homes = (str(home.with_name(old)), str(home)) if home.name == new else None

        def write(conn: Any) -> ProfileRekeyCounts:
            collision = conn.execute(_ROUTE_COLLISION, keyed).fetchone()
            if collision is not None:
                raise ProfileIdentityCollision(
                    new, f"profile routing collision in scope {collision[0]!r}: {collision[1]!r}")
            for table, statement in (("telegram_dm_topic_mode", _MODE_COLLISION),
                                     ("telegram_dm_topic_bindings", _BINDING_COLLISION)):
                if conn.execute(statement, (new, old)).fetchone() is not None:
                    raise ProfileIdentityCollision(new, f"profile identity collision in {table}")
            now = time.time()
            bump_session_projection_revision(conn)
            return ProfileRekeyCounts(
                sessions_profile_name=conn.execute(_ORIGIN_PROFILE, (new, old, now)).rowcount,
                gateway_heartbeats_profile=conn.execute(_HEARTBEATS, (new, old)).rowcount,
                sessions_session_key=conn.execute(_ORIGIN_KEY, (*keyed, now)).rowcount,
                sessions_origin_json=conn.execute(_ORIGIN_PAYLOAD, (new, old, now)).rowcount,
                delivery_obligations_adapter_profile=conn.execute(_OBLIGATION_PROFILE, (new, old)).rowcount,
                delivery_obligations_session_key=conn.execute(_OBLIGATION_KEY, keyed).rowcount,
                telegram_dm_topic_mode_profile_name=conn.execute(_MODE_PROFILE, (new, old)).rowcount,
                telegram_dm_topic_bindings_profile_name=conn.execute(_BINDING_PROFILE, (new, old)).rowcount,
                telegram_dm_topic_bindings_session_key=conn.execute(_BINDING_KEY, keyed).rowcount,
                gateway_routing=_rekey_routes(conn, old, new, low, high),
                api_binding_receipts=_rekey_receipts(conn, "bind", old, new),
                local_policy_receipts=_rekey_receipts(conn, "create", old, new, homes),
            )
        with translated():
            holder = self._store.holder()
            with holder.read() as conn:
                present = (bool(conn.execute(_REKEY_PRESENT, (low, high, old)).fetchone()[0])
                           or _receipts_present(conn, old, new)
                           or (homes is not None and _references_present(conn, homes)))
            if not present and not holder.read_only:   # nothing names the old profile: every facet counts 0, no write
                return ProfileRekeyCounts(**{f.name: 0 for f in dataclasses.fields(ProfileRekeyCounts)})
            return holder.write(write)  # type: ignore[no-any-return]

    def rehome_paths(self, prefixes: Mapping[str, str], homes: Optional[Mapping[str, str]] = None) -> int:
        """Main f2f8fe9e409, bc4f6b9874c, e52460e64bb, 0587a43491f: the message copies and the frozen credential
        references a home move strands, in one write."""
        pairs, moved = _pairs(prefixes), _pairs(homes)
        if not pairs and not moved:
            return 0
        with translated():
            holder = self._store.holder()

            def write(conn: Any) -> int:
                changed = _rehome_messages(conn, holder, pairs) if pairs else 0
                return changed + (_rebind_policy_homes(conn, moved) if moved else 0)
            return transcript_write(holder, write)  # type: ignore[no-any-return]

    def purge_profile(self, profile: str, *, routes_only: bool = False) -> ProfilePurgeCounts:
        """``routes_only`` keeps heartbeats and obligations, whose ``profile`` names the transport and can be another
        agent's (main 9a3e88719d1)."""
        name = (profile or "").strip()
        if not name:
            return ProfilePurgeCounts()
        low, high = _bounds(profile_namespace(name))

        def write(conn: Any) -> ProfilePurgeCounts:
            return ProfilePurgeCounts(
                gateway_routing=conn.execute(_PURGE_ROUTES, (low, high)).rowcount,
                gateway_heartbeats=0 if routes_only else conn.execute(_PURGE_HEARTBEATS, (name,)).rowcount,
                delivery_obligations=(0 if routes_only
                                      else conn.execute(_PURGE_OBLIGATIONS, (name, low, high, time.time())).rowcount),
                telegram_dm_topic_mode=conn.execute(_PURGE_MODES, (name,)).rowcount,
                telegram_dm_topic_bindings=conn.execute(_PURGE_BINDINGS, (name, low, high)).rowcount,
            )
        with translated():
            return self._store.holder().write(write)  # type: ignore[no-any-return]


register_repository("profile_identity", SQLiteV2ProfileIdentityRepository)
