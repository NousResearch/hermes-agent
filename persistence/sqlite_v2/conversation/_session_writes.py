"""Session writes on the sqlite-v2 schema, each inside the caller's write transaction on state.db.

Where each fact lands: identity, start, end and title on ``sessions``; source and routing on ``session_origins``;
prompt, tools, model, config, cwd and git as a content-addressed ``prefixes`` row pinned by a ``prefix`` entry of the
session, its prompt and tools texts held once each in ``prefix_prompts`` and ``prefix_tools`` by the sha256 of the text
(an entry is appended only when a facet changes, or always for a workspace claim, whose entry count is the git
metadata generation); view flags on the owner's ``session_views`` row; controller state on ``session_runtime``. A new
session is owned by the store's local principal.

A child of a session is its own ``sessions`` row with a ``links`` edge: ``continuation`` without a fork marker,
``delegation``, ``branch`` or ``reset`` with one. Compression never folds a new id into its parent.

A title is unique among sessions: the ``sessions_title`` unique index refuses a second holder, and a title write first
frees the title from its holder or raises ``TitleConflict`` (``sessions.py``).
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Iterable, Mapping, Optional

from persistence import PermanentStoreError, RetiredSessionError, SessionId
from persistence.conversation.sessions import (
    END_REASON_COMPRESSION, RECOVERABLE_END_REASONS, NewSession, SessionLineageKind, parse_model_config,
)
from persistence.core.canonical import canonical_json
from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY

from .. import sql_registry
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._session_rows import (
    MARKERS, SIDECAR_CONFIG_KEYS, TITLE_SOURCE_CELL, Row, effective_config_text, load_texts, read_rows, same_json,
    sidecars_of, text_digest,
)

__all__ = [
    "FACETS", "LOCAL_PRINCIPAL", "PREFIX_COLUMNS", "RESET_END_REASONS", "advance_peer_generation", "append_prefix",
    "branch_config", "config_text", "create_in_txn", "is_retired", "known_bodies", "prefix_cells", "put_prefix_bodies",
    "put_sidecars", "released_bot_chat", "set_facets", "set_origin", "set_title_cells", "set_views", "source_cell",
    "title_holder",
]

#: The principal owning every session this provider creates (one owner per store).
LOCAL_PRINCIPAL = "hermes:local"

#: The facets a prefix entry pins; a prefix's key is the sha256 of their canonical JSON.
FACETS: tuple[str, ...] = ("system_prompt", "tools_json", "model", "model_config_json", "cwd", "git_repo_root",
                           "git_branch")
#: The columns of ``prefixes`` holding :data:`FACETS`, in order: the two texts as the sha256 of each.
PREFIX_COLUMNS: tuple[str, ...] = ("system_prompt_sha256", "tools_sha256", *FACETS[2:])

#: End reasons that advance a peer's conversation generation (a compression end continues the conversation).
RESET_END_REASONS = ("session_reset", "session_switch", "idle", "daily", "suspended", "resume_pending_expired")

_LINK_KINDS = {SessionLineageKind.NONE: "continuation", SessionLineageKind.DELEGATE: "delegation",
               SessionLineageKind.BRANCH: "branch", SessionLineageKind.RESET: "reset"}
_MARKER_OF_KIND = {kind: key for key, kind in MARKERS}


def _link_kind(config: Mapping[str, Any], parent_id: str) -> str:
    """The kind of the edge to ``parent_id``: the marker naming it (most callers pass only that), else a continuation."""
    return next((_LINK_KINDS[kind] for key, kind in MARKERS if config.get(key) == parent_id), "continuation")


_ROUTING = ("user_id", "session_key", "chat_id", "chat_type", "thread_id")
_ORIGIN = ("source", "created_source", "user_id", "session_key", "chat_id", "chat_type", "thread_id", "display_name",
           "origin_text", "transport_profile", "profile_name")
# A placeholder creating surface a real one replaces.
_UNSET_CREATED = (None, "", "unknown", "local")
_FORK_AFTER = "_fork_after_row_id"

_PRINCIPAL = sql_registry.declare(
    "sessions.principal", "hot write",
    "INSERT INTO principals(id, kind, created_at) VALUES (?1, 'system', ?2) ON CONFLICT(id) DO NOTHING",
)
_INSERT_SESSION = sql_registry.declare(
    "sessions.insert", "hot write",
    "INSERT INTO sessions(id, owner_principal_id, created_via, created_at, title) VALUES (?1, ?2, ?3, ?4, ?5)",
)
_INSERT_ORIGIN = sql_registry.declare(
    "sessions.origin.insert", "hot write",
    f"""INSERT INTO session_origins(session_id, {', '.join(_ORIGIN)}, updated_at)
    VALUES (?, {', '.join('?' * len(_ORIGIN))}, ?)""",
)
_UPDATE_ORIGIN = sql_registry.declare(
    "sessions.origin.fill", "hot write",
    f"""UPDATE session_origins SET {', '.join(f'{c} = ?' for c in _ORIGIN)}, updated_at = ? WHERE session_id = ?""",
)
_INSERT_LINK = sql_registry.declare(
    "sessions.link.insert", "hot write",
    """INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?1, ?2, ?3, ?4)
    ON CONFLICT(session_id) DO NOTHING""",
)
_RETIRED = sql_registry.declare(
    "sessions.retired", "hot read",
    "SELECT 1 FROM receipts INDEXED BY p1_receipts_key WHERE key = 'retired_session:' || ?1 AND kind = 'retired_session'",
)
_PUT_PREFIX = sql_registry.declare(
    "sessions.prefix.put", "hot write",
    f"""INSERT INTO prefixes(sha256, {', '.join(PREFIX_COLUMNS)}, created_at)
    VALUES (?, {', '.join('?' * len(PREFIX_COLUMNS))}, ?)
    ON CONFLICT(sha256) DO NOTHING""",
)
_PUT_PROMPT = sql_registry.declare(
    "sessions.prefix.put_prompt", "hot write",
    "INSERT INTO prefix_prompts(sha256, system_prompt) VALUES (?1, ?2) ON CONFLICT(sha256) DO NOTHING",
)
_PUT_TOOLS = sql_registry.declare(
    "sessions.prefix.put_tools", "hot write",
    "INSERT INTO prefix_tools(sha256, tools_json) VALUES (?1, ?2) ON CONFLICT(sha256) DO NOTHING",
)
#: Each text facet, the statement writing its body and the row cell holding its hash.
_BODIES: tuple[tuple[str, str, str], ...] = (("system_prompt", _PUT_PROMPT, "system_prompt_sha256"),
                                             ("tools_json", _PUT_TOOLS, "tools_sha256"))
_PREFIX_ENTRY = sql_registry.declare(
    "sessions.prefix.entry", "hot write",
    """INSERT INTO messages(session_id, seq, kind, created_at, prefix_sha256, prefix_cause)
    SELECT ?1, COALESCE(MAX(seq), 0) + 1, 'prefix', ?2, ?3, ?4 FROM messages WHERE session_id = ?1 RETURNING seq""",
)
# The sidecar set of one addressed id (its runtime row, created on first write); the caller read the row in the same
# write transaction, so no existence guard. A sidecar write never changes a listed value: no revision bump.
_PUT_SIDECARS = sql_registry.declare(
    "sessions.sidecars.put", "hot write",
    """INSERT INTO session_runtime(session_id, sidecars_json, updated_at) VALUES (?1, ?2, ?3)
    ON CONFLICT(session_id) DO UPDATE SET sidecars_json = excluded.sidecars_json, updated_at = excluded.updated_at""",
)
_PEER_BOUNDARY = sql_registry.declare(
    "sessions.peer_boundary", "hot write",
    """INSERT INTO peer_boundaries(source, session_key, generation, session_id, end_reason, at)
    SELECT ?1, ?2, COALESCE(MAX(generation), 0) + 1, ?3, ?4, ?5 FROM peer_boundaries
    WHERE source = ?1 AND session_key = ?2""",
)
_TITLE_HOLDERS = sql_registry.declare(
    "sessions.title.holders", "hot read",
    "SELECT id FROM sessions INDEXED BY sessions_title WHERE title = ?1",
)
_SET_SESSION_TITLE = sql_registry.declare(
    "sessions.title.set", "hot write", "UPDATE sessions SET title = ?2, title_source = ?3 WHERE id = ?1",
)


def _view_upsert(name: str, cells: str, sets: str) -> str:
    return sql_registry.declare(
        name, "hot write",
        f"""INSERT INTO session_views(principal_id, session_id, {cells}, updated_at)
        SELECT s.owner_principal_id, s.id, {', '.join('?' + str(i + 2) for i in range(cells.count(',') + 1))}, ?9
        FROM json_each(?1) j CROSS JOIN sessions s ON s.id = j.value WHERE true
        ON CONFLICT(session_id, principal_id) DO UPDATE SET {sets}, updated_at = excluded.updated_at""",
        reason="one row per session id of the caller's lineage (the JSON array), each a primary-key seek",
        expect="SEARCH s USING PRIMARY KEY (id=?)",
    )


_VIEW_STATEMENTS: dict[tuple[str, ...], str] = {
    ("pinned",): _view_upsert("sessions.views.pinned", "pinned", "pinned = excluded.pinned"),
    ("pinned", "hidden"): _view_upsert("sessions.views.pinned_shown", "pinned, hidden",
                                       "pinned = excluded.pinned, hidden = excluded.hidden"),
    ("hidden",): _view_upsert("sessions.views.hidden", "hidden", "hidden = excluded.hidden"),
    ("last_read_at",): _view_upsert("sessions.views.read", "last_read_at", "last_read_at = excluded.last_read_at"),
    ("archived",): _view_upsert("sessions.views.archived", "archived", "archived = excluded.archived"),
    ("project_id",): _view_upsert("sessions.views.project", "project_id", "project_id = excluded.project_id"),
}


def set_views(conn: Any, session_ids: Iterable[str], now: Optional[float] = None, **cells: Any) -> None:
    """Upsert ``cells`` on the owner's view row of each session id."""
    ids = [str(i) for i in dict.fromkeys(session_ids) if i]
    if not ids:
        return
    statement = _VIEW_STATEMENTS[tuple(cells)]
    values = list(cells.values()) + [None] * (7 - len(cells))
    conn.execute(statement, (json.dumps(ids), *values, time.time() if now is None else now))
    bump_session_projection_revision(conn)


def config_text(config: Optional[Mapping[str, Any]]) -> Optional[str]:
    """A config as its stored ``model_config_json`` cell (``None`` for no config)."""
    return None if config is None else json.dumps(dict(config))


def _sha(facets: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(dict(facets)).encode("utf-8", "surrogatepass")).hexdigest()


def body_digests(facets: Mapping[str, Any]) -> dict[str, Optional[str]]:
    """The sha256 of each text of ``facets`` (None when unset), by text facet: computed once per write."""
    return {key: text_digest(facets.get(key)) for key, _statement, _cell in _BODIES}


def prefix_cells(facets: Mapping[str, Any], digests: Optional[Mapping[str, Optional[str]]] = None) -> tuple:
    """The :data:`PREFIX_COLUMNS` cells of ``facets``: each text as the sha256 of it (None when unset); ``digests``
    holds those hashes when the caller computed them (:func:`body_digests`)."""
    if digests is None:
        digests = body_digests(facets)
    return (digests["system_prompt"], digests["tools_json"], *(facets.get(key) for key in FACETS[2:]))


def known_bodies(row: Mapping[str, Any]) -> dict[str, Optional[str]]:
    """The body hashes a read row's current prefix names, by text facet (the bodies the store already holds)."""
    return {"system_prompt": row.get("system_prompt_sha256"), "tools_json": row.get("tools_sha256")}


def put_prefix_bodies(conn: Any, facets: Mapping[str, Any], known: Optional[Mapping[str, Optional[str]]] = None,
                      digests: Optional[Mapping[str, Optional[str]]] = None) -> None:
    """Write the body row of each set text of ``facets`` before the prefix naming it. A text that is unset (None) has
    no body, and one whose sha256 is the hash ``known`` holds for it (the current prefix's) is already stored: both
    are skipped, so a write that keeps the texts runs no body statement. ``digests`` holds the texts' hashes when the
    caller computed them (:func:`body_digests`)."""
    for key, statement, _cell in _BODIES:
        text = facets.get(key)
        if text is None:
            continue
        sha = digests[key] if digests is not None else text_digest(text)
        if known is not None and known.get(key) == sha:
            continue
        conn.execute(statement, (sha, text))


def append_prefix(conn: Any, sid: str, seg: Optional[str], facets: Mapping[str, Any], cause: str,
                  now: Optional[float] = None, *, known: Optional[Mapping[str, Optional[str]]] = None,
                  digests: Optional[Mapping[str, Optional[str]]] = None) -> int:
    """Pin ``facets`` (every key of :data:`FACETS`) for the session with a new prefix entry at its head; returns the
    entry's seq. ``known`` holds the body hashes the session's current prefix names (:func:`known_bodies`);
    ``digests`` the hashes of ``facets``' texts when the caller computed them (each body is digested once per write,
    besides the content address over every facet). ``seg`` must be None: a prefix entry has no segment (the parameter
    stays for callers in other files until ``p3-sc9-close``)."""
    if seg is not None:
        raise ValueError(f"a prefix entry has no segment: {seg!r}")
    now = time.time() if now is None else now
    values = {key: facets.get(key) for key in FACETS}
    sha = _sha(values)
    if digests is None:
        digests = body_digests(values)
    put_prefix_bodies(conn, values, known, digests)
    conn.execute(_PUT_PREFIX, (sha, *prefix_cells(values, digests), now))
    seq = int(conn.execute(_PREFIX_ENTRY, (sid, now, sha, cause)).fetchone()[0])
    bump_session_projection_revision(conn)
    return seq


def current_facets(row: Row) -> dict[str, Any]:
    return {key: row[key] for key in FACETS}


def put_sidecars(conn: Any, session_id: str, sidecars: Mapping[str, Any], now: Optional[float] = None) -> Optional[str]:
    """Store ``sidecars`` as the addressed id's sidecar set (NULL for none); returns the stored text."""
    text = json.dumps(dict(sidecars)) if sidecars else None
    conn.execute(_PUT_SIDECARS, (session_id, text, time.time() if now is None else now))
    return text


def _is_object(text: Optional[str]) -> bool:
    """Whether a stored config text is a JSON object (not absent, not another JSON value)."""
    try:
        return text is not None and isinstance(json.loads(text), dict)
    except ValueError:
        return False


def _split_sidecars(row: Row, text: Optional[str]) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """A new effective config text as ``(prefix text, sidecar set)``; the set is None when the runtime row needs no
    write. A session that never held a sidecar key keeps today's write exactly. Otherwise the stored prefix is kept
    when its other keys are unchanged, every sidecar key it still holds stays set (that stale copy is shadowed by the
    runtime value) and the config is not emptied over a prefix holding no object; else the prefix is written without
    the sidecar keys and the whole set is carried."""
    stored_text = row["prefix_config_json"]
    stored, runtime = parse_model_config(stored_text), sidecars_of(row["sidecars_json"])
    try:
        decoded = {} if text is None else json.loads(text)
    except ValueError:
        decoded = None
    new = decoded if isinstance(decoded, dict) else None
    stale = {key: stored[key] for key in SIDECAR_CONFIG_KEYS if key in stored}
    wanted = {key: value for key, value in (new or {}).items() if key in SIDECAR_CONFIG_KEYS}
    if not (wanted or runtime or stale):
        return text, None
    if new is None:                                      # not an object: the text replaces the config whole
        return text, {}
    rest = {key: value for key, value in new.items() if key not in SIDECAR_CONFIG_KEYS}
    # An emptied config is stored as today's "{}" when the prefix holds no object (absent, or another JSON value).
    kept = text is not None and set(stale) <= set(wanted) and (bool(new) or _is_object(stored_text)) and \
        same_json(rest, {key: value for key, value in stored.items() if key not in SIDECAR_CONFIG_KEYS})
    if not kept:
        return (None if text is None else json.dumps(rest)), wanted
    return stored_text, (None if same_json(wanted, {**stale, **runtime}) else wanted)


def set_facets(conn: Any, row: Row, changes: Mapping[str, Any], cause: str, *, now: Optional[float] = None,
               always: bool = False) -> Optional[int]:
    """Apply ``changes`` over the row's current facets; appends an entry when something changed (or ``always``) and
    returns its seq, else None. A config change keeps the branch's ``_fork_after_row_id`` unless the new config names
    it; its :data:`SIDECAR_CONFIG_KEYS` go to the runtime row (:func:`_split_sidecars`), so a change of those alone
    appends nothing.

    The texts compare by their sha256 (the row's stored body hashes against the digest of each changed text, one per
    body), so ``row`` may be a narrow read (``texts=False``): its texts are read by hash only when an entry is
    appended that keeps one of them (:func:`load_texts`)."""
    texts = [key for key, _statement, _cell in _BODIES]
    current = {key: row[key] for key in FACETS if key not in texts} | {"model_config_json": row["prefix_config_json"]}
    merged = {**current, **{key: value for key, value in changes.items() if key not in texts}}
    if "model_config_json" in changes and changes["model_config_json"] is not None:
        old = row.config
        if _FORK_AFTER in old:
            new = json.loads(changes["model_config_json"])
            if isinstance(new, dict) and _FORK_AFTER not in new and not changes.get("_drop_fork_after"):
                new[_FORK_AFTER] = old[_FORK_AFTER]
                merged["model_config_json"] = json.dumps(new)
    merged.pop("_drop_fork_after", None)
    sidecars = None
    if "model_config_json" in changes:
        merged["model_config_json"], sidecars = _split_sidecars(row, merged["model_config_json"])
    held = {key: row[cell] for key, _statement, cell in _BODIES}
    digests = {**held, **{key: text_digest(changes[key]) for key in texts if key in changes}}
    seq = None
    if merged != current or digests != held or always:
        if any(key not in changes and held[key] is not None for key in texts):
            load_texts(conn, row)                       # a kept text: the new entry's address covers it
        values = {**{key: changes[key] if key in changes else row[key] for key in texts}, **merged}
        seq = append_prefix(conn, row["sid"], None, values, cause, now, known=held, digests=digests)
        for key in FACETS:
            row[key] = values[key]
        for key, _statement, cell in _BODIES:
            row[cell] = digests[key]
        row["prefix_config_json"] = merged["model_config_json"]
    moved = seq is not None
    if sidecars is not None and not same_json(sidecars, sidecars_of(row["sidecars_json"])):
        row["sidecars_json"] = put_sidecars(conn, row["id"], sidecars, now)
        moved = True
    if moved:                                           # nothing written: the row's effective config stands
        row["model_config_json"] = effective_config_text(row["prefix_config_json"], row["sidecars_json"])
    return seq


def is_retired(conn: Any, session_id: str) -> bool:
    return conn.execute(_RETIRED, (session_id,)).fetchone() is not None


def advance_peer_generation(conn: Any, row: Mapping[str, Any], reason: str, now: float) -> None:
    """Append the next peer boundary of the row's ``(source, session_key)`` when ``reason`` is a reset boundary."""
    if reason not in RESET_END_REASONS:
        return
    source, key = (str(row[k] or "").strip() for k in ("source", "session_key"))
    if source and key:
        conn.execute(_PEER_BOUNDARY, (source, key, row["sid"], reason, now))


def title_holder(conn: Any, title: str, *, excluding: str) -> Optional[str]:
    """Another session holding exactly ``title``."""
    for (holder,) in conn.execute(_TITLE_HOLDERS, (title,)).fetchall():
        if holder != excluding:
            return str(holder)
    return None


def set_title_cells(conn: Any, row: Row, title: Optional[str], source_cell: Optional[str]) -> None:
    """Write the title cells of the row's session (a cleared title clears its provenance)."""
    cell = source_cell if title is not None else None
    conn.execute(_SET_SESSION_TITLE, (row["id"], title, cell))
    bump_session_projection_revision(conn)
    row["title"], row["title_source"] = title, cell


# ------------------------------------------------------------------ create


def _key_namespace(key: str) -> str:
    """The ``agent:<ns>:`` head of a routing key."""
    return key[: key[6:].find(":") + 7]


def _same_key_namespace(parent_key: Optional[str], child_key: Optional[str]) -> bool:
    return parent_key is None or child_key is None or _key_namespace(parent_key) == _key_namespace(child_key)


def _origin_of(row: Row) -> dict[str, Any]:
    return {key: row[key] for key in _ORIGIN}


def set_origin(conn: Any, row: Row, **cells: Any) -> None:
    """Write ``cells`` over the row's session origin (the other cells as read)."""
    origin = {**_origin_of(row), **cells}
    conn.execute(_UPDATE_ORIGIN, (*(origin[k] for k in _ORIGIN), time.time(), row["sid"]))
    bump_session_projection_revision(conn)
    for key, value in cells.items():
        row[key] = value


def _inherit(parent: Row, config: Mapping[str, Any], facets: dict[str, Any], origin: dict[str, Any]) -> None:
    """NULL-fill a child's cwd and git from its parent, its owner within the same key namespace, and (the parent
    ended by compression, the child no delegate or branch fork of it) its routing and peer columns."""
    for key in ("cwd", "git_repo_root", "git_branch"):
        if facets.get(key) is None:
            facets[key] = parent[key]
    if origin.get("profile_name") is None and _same_key_namespace(parent["session_key"], origin.get("session_key")):
        origin["profile_name"] = parent["profile_name"]
    if parent.effective_end[1] != END_REASON_COMPRESSION:
        return
    if parent["id"] in (config.get("_delegate_from"), config.get("_branched_from")):
        return
    for key in (*_ROUTING, "display_name", "origin_text", "transport_profile"):
        if origin.get(key) is None:
            origin[key] = parent[key]


def branch_config(parent: Row, config: Mapping[str, Any]) -> dict[str, Any]:
    """A new branch child's config: its own keys over the parent's rejected-thinking set. The child replays the
    parent's copied transcript, so the signed thinking the parent retired stays retired (main 1b8559415c)."""
    key, stored = ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY, parent.config
    return {**({key: stored[key]} if key in stored else {}), **config}


def _inherited_project(parent: Row, config: Mapping[str, Any]) -> Optional[str]:
    """A non-reset, non-delegate child's project membership: its parent's."""
    if parent["id"] in (config.get("_delegate_from"), config.get("_reset_from")):
        return None
    return parent["project_id"]


def create_in_txn(conn: Any, spec: NewSession, *, own_profile: Optional[str], now: float,
                  absent: bool = False) -> SessionId:
    """``SessionRepository.create`` inside the caller's write transaction; ``absent`` when the caller has just read,
    in this transaction, that the id holds no session (the existence read is not repeated)."""
    sid = str(spec.session_id)
    config = dict(spec.model_config or {})
    if key := _MARKER_OF_KIND.get(spec.lineage_kind):
        config[key] = spec.parent_session_id
    stored_config = bool(config)
    origin = {
        "source": spec.source, "created_source": spec.source, "user_id": spec.user_id,
        "session_key": spec.session_key, "chat_id": spec.chat_id, "chat_type": spec.chat_type,
        "thread_id": spec.thread_id, "display_name": spec.display_name,
        "origin_text": json.dumps(dict(spec.origin)) if spec.origin else None,
        "transport_profile": spec.transport_profile,
        "profile_name": spec.profile_name if (spec.profile_name or "").strip() else own_profile,
    }
    existing = [] if absent else read_rows(conn, [sid], texts=False)    # the narrow row: texts read only to write
    if existing:
        _fill_existing(conn, existing[0], spec, config, origin, own_profile, now)
        return SessionId(sid)
    if is_retired(conn, sid):
        raise RetiredSessionError(SessionId(sid), "not_found")
    parent: Optional[Row] = None
    if spec.parent_session_id:                          # the parent's facets and routing: never its texts
        found = read_rows(conn, [str(spec.parent_session_id)], texts=False)
        if not found:
            raise PermanentStoreError("FOREIGN KEY constraint failed")
        parent = found[0]
        if config.get("_branched_from") == spec.parent_session_id:
            config = branch_config(parent, config)
    facets = {"system_prompt": spec.system_prompt, "tools_json": None, "model": spec.model,
              "model_config_json": config_text(config) if stored_config else None, "cwd": spec.cwd,
              "git_repo_root": spec.git_repo_root, "git_branch": None}
    project: Optional[str] = None
    if parent is not None:
        _inherit(parent, config, facets, origin)
        project = _inherited_project(parent, config)
    conn.execute(_PRINCIPAL, (LOCAL_PRINCIPAL, now))
    conn.execute(_INSERT_SESSION, (sid, LOCAL_PRINCIPAL, spec.source, now, None))
    conn.execute(_INSERT_ORIGIN, (sid, *(origin[k] for k in _ORIGIN), now))
    if parent is not None:
        conn.execute(_INSERT_LINK, (sid, _link_kind(config, parent["sid"]), parent["sid"], now))
    if any(value is not None for value in facets.values()):
        append_prefix(conn, sid, None, facets, "config", now)        # its bump covers the rows above
    else:
        bump_session_projection_revision(conn)
    if project is not None:
        set_views(conn, [sid], now, project_id=project)
    return SessionId(sid)


def _fill_existing(conn: Any, row: Row, spec: NewSession, config: Mapping[str, Any], origin: Mapping[str, Any],
                   own_profile: Optional[str], now: float) -> None:
    """Keep every fact an earlier writer set and fill the unset ones; a new parent edge brings the inheritance."""
    stored = _origin_of(row)
    filled = dict(stored)
    for key in ("session_key", "chat_id", "chat_type", "thread_id", "display_name", "origin_text", "transport_profile"):
        if filled[key] is None and origin.get(key) is not None:
            filled[key] = origin[key]
    if filled["source"] in (None, "unknown"):
        filled["source"] = spec.source
    if filled["created_source"] in _UNSET_CREATED and spec.source != "local":
        filled["created_source"] = spec.source
    if filled["profile_name"] is None:
        filled["profile_name"] = origin.get("profile_name") or own_profile
    facets = current_facets(row)                       # a narrow row: the texts read None, their hashes say if set
    texts_set = {key: row[cell] is not None for key, _statement, cell in _BODIES}
    changed: set[str] = set()
    for key, value in (("model", spec.model), ("system_prompt", spec.system_prompt), ("cwd", spec.cwd),
                       ("git_repo_root", spec.git_repo_root)):
        if not texts_set.get(key, facets[key] is not None) and value is not None:
            facets[key] = value
            changed.add(key)
    current = row.config
    if config and set(current) == {"_reset_from"} and row["model_config_json"] is not None:
        facets["model_config_json"] = json.dumps({**config, "_reset_from": current["_reset_from"]})
    elif row["model_config_json"] is None and config:
        facets["model_config_json"] = json.dumps(dict(config))
    adds_parent = spec.parent_session_id and row.parent_id is None
    parent: Optional[Row] = None
    if spec.parent_session_id:
        found = read_rows(conn, [str(spec.parent_session_id)], texts=False)
        parent = found[0] if found else None
        if parent is not None:
            new_config = json.loads(facets["model_config_json"]) if facets["model_config_json"] else {}
            _inherit(parent, new_config if isinstance(new_config, dict) else {}, facets, filled)
    if filled != stored:
        conn.execute(_UPDATE_ORIGIN, (*(filled[k] for k in _ORIGIN), now, row["sid"]))
        bump_session_projection_revision(conn)
    if adds_parent and parent is not None:
        conn.execute(_INSERT_LINK, (row["sid"], _link_kind(config, parent["sid"]), parent["sid"], now))
        bump_session_projection_revision(conn)
        if row["project_id"] is None:
            new_config = json.loads(facets["model_config_json"]) if facets["model_config_json"] else {}
            project = _inherited_project(parent, new_config if isinstance(new_config, dict) else {})
            if project is not None:
                set_views(conn, [row["sid"]], now, project_id=project)
    set_facets(conn, row, {k: facets[k] for k in FACETS if k in changed or k not in texts_set}, "config", now=now)


# ------------------------------------------------------------------ titles: who may yield a title


def released_bot_chat(holder: Row, tip: Optional[Row]) -> bool:
    """Whether an archived holder no longer holds the canonical Bot Chat name: archived deliberately (not by the idle
    sweep) and its compression tip's end reason not recoverable."""
    if holder["archived"] is None or holder["archived"] == "auto":
        return False
    reason = (tip or holder).effective_end[1] or ""
    return reason not in RECOVERABLE_END_REASONS


def source_cell(source: Any) -> Optional[str]:
    return TITLE_SOURCE_CELL.get(source) if source is not None else None
