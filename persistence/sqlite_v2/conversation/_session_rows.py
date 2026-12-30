"""Session rows on the sqlite-v2 schema: one session id read as the contract's row.

A row is spread over its homes: ``sessions`` (start and title), ``session_origins`` (source and routing), the
session's latest ``prefix`` entry (prompt, tools, model, config, cwd, git), ``session_runtime`` (activity and
compaction counters), the owner's ``session_views`` row (pin, archive, hide, read marker, project), ``handoffs``, the turn
``leases`` row (runtime generation and revision) and ``links`` (the parent edge). :data:`ROW_COLUMNS` is that join, read
in one statement for one id (``p1.get.core``) or for a JSON array of ids (``sessions.rows``); a row never reads a
total: the counts, the usage and the revision counts of a record are loaded on first access, each group by its own
narrow read (:class:`LazySessionRecord`), the usage after the holder's usage buffer drained for that session. The
record's decoded cells (config and its markers, origin, tools pin) and its prompt and tools digests are computed from
the row's own texts on first access too; nothing is kept between records.

The row keeps the columns that once carried a folded segment (``seg``, ``first_seq``, ``link_from_segment``,
``next_start``, ``prev_segment``) as constants, so the column tuple the sessions, graph and house readers share keeps its
shape.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import re
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from persistence import SessionId
from persistence.conversation.sessions import SessionLineageKind, SessionRecord, TitleSource, parse_model_config
from persistence.core.answering import client_waiting
from persistence.core.conventions import UNTRUSTED_INSTANT, stored_instant

from .. import sql_registry
from ..projections import rollup

__all__ = [
    "BOUNDS",
    "LATEST_PREFIX",
    "MARKERS",
    "ROW_COLUMNS",
    "SIDECAR_CONFIG_KEYS",
    "TITLE_SOURCE_CELL",
    "LazySessionRecord",
    "ListedPrompts",
    "ListedTools",
    "Row",
    "TotalsLoader",
    "build_record",
    "drain_before_read",
    "effective_config_text",
    "live_counts",
    "load_now",
    "load_texts",
    "marker",
    "read_rows",
    "record_source",
    "same_json",
    "sidecars_of",
    "title_source_of",
    "totals_loader",
]


#: Fork markers in ``model_config`` and the lineage kind each names, in the order a record reads them.
MARKERS: tuple[tuple[str, SessionLineageKind], ...] = (
    ("_delegate_from", SessionLineageKind.DELEGATE),
    ("_branched_from", SessionLineageKind.BRANCH),
    ("_reset_from", SessionLineageKind.RESET),
)

#: The contract's title provenance as the schema's ``title_source`` cell (``llm`` is stored as ``auto``).
TITLE_SOURCE_CELL: dict[TitleSource, str] = {TitleSource.USER: "user", TitleSource.LLM: "auto",
                                             TitleSource.DERIVED: "derived"}
_TITLE_SOURCE_OUT = {cell: source for source, cell in TITLE_SOURCE_CELL.items()}

#: The latest prefix entry of session ``{sid}``: a seek of messages_edits (session_id, kind) read backwards by seq and
#: stopped at the first entry (the ``kind != 'message'`` term is the partial index's own predicate).
LATEST_PREFIX = """SELECT m.prefix_sha256 FROM messages m INDEXED BY messages_edits
        WHERE m.session_id = {sid} AND m.kind != 'message' AND m.kind = 'prefix' ORDER BY m.seq DESC LIMIT 1"""

# The joined homes of one target ``g`` (id, sid, seg, first_seq, started, title, title_source): a session, ``seg``
# NULL and ``first_seq`` 1.
_JOINS = f"""
    CROSS JOIN sessions s ON s.id = g.sid
    LEFT JOIN session_origins o ON o.session_id = g.sid
    LEFT JOIN session_runtime r ON r.session_id = g.id
    LEFT JOIN session_views v ON v.session_id = g.sid AND v.principal_id = s.owner_principal_id
    LEFT JOIN handoffs h ON h.session_id = g.sid
    LEFT JOIN leases l ON l.session_id = g.sid AND l.resource = 'turn'
    LEFT JOIN links k ON k.session_id = g.sid
    LEFT JOIN prefixes x ON x.sha256 = ({LATEST_PREFIX.format(sid="g.sid")})"""

# The prompt and tools texts of the joined prefix ``x``, each a primary-key read of its body table (NULL when unset).
PROMPT_TEXT = "(SELECT pp.system_prompt FROM prefix_prompts pp WHERE pp.sha256 = x.system_prompt_sha256)"
TOOLS_TEXT = "(SELECT pt.tools_json FROM prefix_tools pt WHERE pt.sha256 = x.tools_sha256)"

_SELECT = f"""
    g.id, g.sid, g.seg, g.first_seq, g.started, g.title, g.title_source,
    s.ended_at, s.end_reason, s.created_via, s.owner_principal_id,
    o.source, o.created_source, o.user_id, o.session_key, o.chat_id, o.chat_type, o.thread_id, o.display_name,
    o.origin_text, o.profile_name, o.transport_profile,
    {PROMPT_TEXT}, {TOOLS_TEXT}, x.model, x.model_config_json, x.cwd, x.git_repo_root, x.git_branch,
    (SELECT u.model FROM usage u INDEXED BY usage_session WHERE u.session_id = g.sid AND u.task = '' AND u.model IS NOT NULL
     ORDER BY u.id LIMIT 1),
    r.activity_at, r.activity_description, r.activity_provenance, r.turn_started_at, r.compaction_cooldown_until,
    r.compaction_error, r.compaction_fallback_streak, r.compaction_ineffective_count, r.compaction_overload_streak,
    r.compaction_count, r.compaction_recovery_deadline, r.prompt_cache_clock_json,
    v.pinned, v.archived, v.hidden, v.last_read_at, v.project_id,
    h.state, h.platform, h.error,
    l.generation, l.revision,
    k.kind, k.from_session_id, NULL,
    NULL, NULL,
    (SELECT w.seq FROM messages w INDEXED BY messages_edits
     WHERE w.session_id = g.sid AND w.kind != 'message' AND w.kind = 'prefix' AND w.prefix_cause = 'workspace'
     ORDER BY w.seq DESC LIMIT 1),
    x.sha256, r.sidecars_json, x.system_prompt_sha256, x.tools_sha256"""

#: The names of the columns ``_SELECT`` reads, in order.
ROW_COLUMNS: tuple[str, ...] = (
    "id", "sid", "seg", "first_seq", "started", "title", "title_source",
    "ended_at", "end_reason", "created_via", "owner_principal_id",
    "source", "created_source", "user_id", "session_key", "chat_id", "chat_type", "thread_id", "display_name",
    "origin_text", "profile_name", "transport_profile",
    "system_prompt", "tools_json", "model", "model_config_json", "cwd", "git_repo_root", "git_branch",
    "usage_model",
    "activity_at", "activity_description", "activity_provenance", "turn_started_at", "compaction_cooldown_until",
    "compaction_error", "compaction_fallback_streak", "compaction_ineffective_count", "compaction_overload_streak",
    "compaction_count", "compaction_recovery_deadline", "prompt_cache_clock_json",
    "pinned", "archived", "hidden", "last_read_at", "project_id",
    "handoff_state", "handoff_platform", "handoff_error",
    "lease_generation", "lease_revision",
    "link_kind", "link_from_session", "link_from_segment",
    "next_start", "prev_segment", "git_generation",
    "prefix_sha256", "sidecars_json", "system_prompt_sha256", "tools_sha256",
)

#: The config keys a session's runtime row holds (``session_runtime.sidecars_json``) instead of its prefix config: the
#: per-response readings a provider response writes, which are not part of any request. A row's effective config is
#: its prefix config with these set over it (:func:`effective_config_text`).
SIDECAR_CONFIG_KEYS: frozenset[str] = frozenset({"_usage_anchor", "_context_route"})


def sidecars_of(text: Optional[str]) -> dict[str, Any]:
    """The stored sidecar set (``{}`` for none); only :data:`SIDECAR_CONFIG_KEYS` count."""
    value = _decoded(text)
    return {k: v for k, v in value.items() if k in SIDECAR_CONFIG_KEYS} if isinstance(value, Mapping) else {}


def same_json(a: Any, b: Any) -> bool:
    """Whether two decoded JSON values are the same JSON (``true`` is not ``1``, ``1`` is not ``1.0``; key order aside)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def effective_config_text(prefix_text: Optional[str], sidecars_text: Optional[str]) -> Optional[str]:
    """The config text a reader sees: the prefix's stored text verbatim without a sidecar set, else the prefix config
    with each sidecar key set over it at the top level (never a nested merge)."""
    sidecars = sidecars_of(sidecars_text)
    if not sidecars:
        return prefix_text
    return json.dumps({**parse_model_config(prefix_text), **sidecars})


_ONE = sql_registry.declare(
    "p1.get.core", "hot read",
    f"""WITH g(id, sid, seg, first_seq, started, title, title_source) AS (
        SELECT id, id, NULL, 1, created_at, title, title_source FROM sessions WHERE id = ?1)
    SELECT {_SELECT} FROM g {_JOINS}""",
    reason="g holds the addressed id only (one primary-key seek); every join and subquery is a primary-key or index "
           "seek of that one row",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)

_MANY = sql_registry.declare(
    "sessions.rows", "user read",
    f"""WITH t(id) AS (SELECT DISTINCT value FROM json_each(?1)),
    g(id, sid, seg, first_seq, started, title, title_source) AS (
        SELECT s.id, s.id, NULL, 1, s.created_at, s.title, s.title_source FROM t CROSS JOIN sessions s ON s.id = t.id)
    SELECT {_SELECT} FROM g {_JOINS}""",
    reason="one row per requested id from the JSON array (the caller's bounded id list); every join and subquery is a "
           "primary-key or index seek of that row",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)

# A listing's form of ``sessions.rows``: every cell but the prompt and tools texts (a listed record carries their
# stored body hashes as its digests, and reads its prompt with :class:`ListedPrompts` when first asked). The prompt
# cell is a typed NULL, so the text differs from ``sessions.rows.facts`` (the registry keys statements by text).
_LISTED = sql_registry.declare(
    "sessions.rows.listed", "user read",
    _MANY.replace(f"{PROMPT_TEXT}, {TOOLS_TEXT},", "CAST(NULL AS TEXT), NULL,"),
    reason="one row per requested id from the JSON array (the caller's bounded id list); every join and subquery is a "
           "primary-key or index seek of that row",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
# The rows without their prompt and tools texts: a write that reads a row for its other facets (a parent's
# inheritance on create) never walks the prefix row's overflow pages for the texts it does not use.
_FACTS = sql_registry.declare(
    "sessions.rows.facts", "hot write",
    _MANY.replace(f"{PROMPT_TEXT}, {TOOLS_TEXT},", "NULL, NULL,"),
    reason="one row per requested id from the JSON array (the caller's bounded id list); every join and subquery is a "
           "primary-key or index seek of that row",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
# The narrow form of ``p1.get.core``: one id's row without its prompt and tools texts (a write that may change
# nothing, a title write, an existence check, a list row); :func:`load_texts` reads the texts by hash when a write
# needs them.
_ONE_FACTS = sql_registry.declare(
    "p1.get.facts", "hot read",
    _ONE.replace(f"{PROMPT_TEXT}, {TOOLS_TEXT},", "NULL, NULL,"),
    reason="g holds the addressed id only (one primary-key seek); every join and subquery is a primary-key or index "
           "seek of that one row",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
_TEXTS = sql_registry.declare(
    "p1.get.texts", "hot write",
    """SELECT (SELECT pp.system_prompt FROM prefix_prompts pp WHERE pp.sha256 = ?1),
              (SELECT pt.tools_json FROM prefix_tools pt WHERE pt.sha256 = ?2)""",
    reason="the prompt and tools bodies a narrow row's prefix names, each a primary-key seek of its body table",
)
_PROMPT_TEXTS = sql_registry.declare(
    "sessions.rows.prompts", "user read",
    "SELECT j.value, pp.system_prompt FROM json_each(?1) j CROSS JOIN prefix_prompts pp ON pp.sha256 = j.value",
    reason="one row per requested prompt body hash (the JSON array of a listing's rows), each a primary-key seek",
    expect="SCAN j",
)
_TOOLS_TEXTS = sql_registry.declare(
    "sessions.rows.tools", "user read",
    f"SELECT x.sha256, {TOOLS_TEXT} FROM json_each(?1) j CROSS JOIN prefixes x ON x.sha256 = j.value",
    reason="one row per requested prefix address (the JSON array of a listing's rows), each a primary-key seek",
    expect="SCAN j",
)


class Row(dict):
    """One target's joined cells by :data:`ROW_COLUMNS` name. ``model_config_json`` is the effective config text
    (:func:`effective_config_text`); ``prefix_config_json`` is the prefix's own stored text."""

    #: ``(text, config, corrupt)``: the decode of ``model_config_json`` when that text is ``text`` (the same object);
    #: a row whose cell was replaced since decodes the new text.
    _decoded: Optional[tuple[Optional[str], dict[str, Any], bool]] = None
    #: Whether the row was read with its prompt and tools texts (a narrow read holds None for both).
    has_texts: bool = True

    @classmethod
    def of(cls, values: Sequence[Any], *, texts: bool = True) -> Row:
        row = cls(zip(ROW_COLUMNS, values))
        prefix_text = row["model_config_json"]
        row["prefix_config_json"] = prefix_text
        row.has_texts = texts
        sidecars = sidecars_of(row["sidecars_json"])
        if sidecars:
            # The effective config: decoded once here and kept with its text, so the record's config cells and
            # ``config`` read this decode instead of decoding the merged text again.
            merged = {**parse_model_config(prefix_text), **sidecars}
            text = json.dumps(merged)
            row["model_config_json"] = text
            row._decoded = (text, merged, False)
        return row

    def decoded_config(self) -> tuple[dict[str, Any], bool]:
        """``(config, corrupt)`` of the row's effective config text, decoded once per text."""
        text = self["model_config_json"]
        held = self._decoded
        if held is None or held[0] is not text:
            held = (text, *_config_of(text))
            self._decoded = held
        return held[1], held[2]

    @property
    def effective_end(self) -> tuple[Optional[float], Optional[str]]:
        """``(ended_at, end_reason)`` as the contract reads them."""
        return self["ended_at"], self["end_reason"]

    @property
    def parent_id(self) -> Optional[str]:
        return self["link_from_session"]

    @property
    def config(self) -> dict[str, Any]:
        return dict(self.decoded_config()[0])

    @property
    def effective_model(self) -> Optional[str]:
        return self["model"] if self["model"] is not None else self["usage_model"]


def read_rows(conn: Any, ids: Sequence[str], *, listed: bool = False, texts: bool = True) -> list[Row]:
    """The rows of ``ids`` (absent ids skipped) in one statement; order is the store's. ``listed`` and ``texts`` False
    each leave the prompt and the tools text out (both read None): a listing's records take their digests from the
    stored body hashes (:func:`listed_digests`) and read the prompt through :class:`ListedPrompts`."""
    wanted = [str(i) for i in dict.fromkeys(ids) if i]
    if not wanted:
        return []
    if not texts:
        if len(wanted) == 1:
            return [Row.of(r, texts=False) for r in conn.execute(_ONE_FACTS, (wanted[0],)).fetchall()]
        return [Row.of(r, texts=False) for r in conn.execute(_FACTS, (json.dumps(wanted),)).fetchall()]
    if listed:
        return [Row.of(r, texts=False) for r in conn.execute(_LISTED, (json.dumps(wanted),)).fetchall()]
    if len(wanted) == 1:
        return [Row.of(r) for r in conn.execute(_ONE, (wanted[0],)).fetchall()]
    return [Row.of(r) for r in conn.execute(_MANY, (json.dumps(wanted),)).fetchall()]


def listed_digests(row: Row) -> tuple[Optional[str], Optional[str]]:
    """A listing row's ``(system_prompt_hash, tool_names)``: the body hashes its prefix stores, which are the digests of
    the texts (``text_digest``, by the writer and the migrator alike). A projected or compact row sets
    ``prompt_sha256`` for the prompt it carries (its tip's, or none); the tools are always the row's own."""
    return row.get("prompt_sha256", row["system_prompt_sha256"]), row["tools_sha256"]


def load_texts(conn: Any, row: Row) -> Row:
    """Fill a narrow row's prompt and tools texts from the bodies its prefix names (one statement); a row read with
    its texts is returned as is."""
    if not row.has_texts:
        prompt_sha, tools_sha = row["system_prompt_sha256"], row["tools_sha256"]
        if prompt_sha is not None or tools_sha is not None:
            row["system_prompt"], row["tools_json"] = conn.execute(_TEXTS, (prompt_sha, tools_sha)).fetchone()
        row.has_texts = True
    return row


class ListedPrompts:
    """The prompt texts of one listing's records, by body hash: every hash a record was built with is read in one
    statement when the first of the listing's records reads its ``system_prompt``, and held by that listing's records
    until each has read its own (nothing is shared between listings). A listing reads no prompt body until then."""

    __slots__ = ("_holder", "_lock", "_texts", "_wanted")

    def __init__(self, holder: Any) -> None:
        self._holder = holder
        self._wanted: set[str] = set()
        self._texts: dict[str, Optional[str]] = {}
        self._lock = threading.Lock()

    def of(self, sha: Optional[str]) -> Callable[[], Optional[str]]:
        """The text of the body ``sha`` names (None without one), read on first call."""
        if sha is not None:
            with self._lock:
                self._wanted.add(sha)
        return lambda: self._text(sha)

    def _text(self, sha: Optional[str]) -> Optional[str]:
        if sha is None:
            return None
        with self._lock:
            missing = sorted(self._wanted - self._texts.keys())
            if missing:
                with self._holder.read() as conn:
                    found = dict(conn.execute(_PROMPT_TEXTS, (json.dumps(missing),)).fetchall())
                self._texts.update({h: found.get(h) for h in missing})
            return self._texts.get(sha)


class ListedTools:
    """The tools-text digests of one listing's rows (read with ``listed``), by prefix address: the texts are read in one
    statement when the first of the listing's records reads its ``tool_names`` hash, hashed at once and dropped; only
    the digests stay, held by that listing's records until each has read its own (nothing is shared between
    listings)."""

    __slots__ = ("_digests", "_holder", "_lock", "_shas")

    def __init__(self, holder: Any, rows: Sequence[Row]) -> None:
        self._holder = holder
        self._shas = sorted({row["prefix_sha256"] for row in rows if row["prefix_sha256"]})
        self._digests: Optional[dict[str, Optional[str]]] = None
        self._lock = threading.Lock()

    def of(self, row: Row) -> Callable[[], Optional[str]]:
        """The digest of ``row``'s tools text (None without one), read on first call."""
        sha = row["prefix_sha256"]
        return lambda: self._digest(sha)

    def _digest(self, sha: Optional[str]) -> Optional[str]:
        if sha is None:
            return None
        with self._lock:
            if self._digests is None:
                with self._holder.read() as conn:
                    found = conn.execute(_TOOLS_TEXTS, (json.dumps(self._shas),)).fetchall()
                self._digests = {address: text_digest(text) for address, text in found}
            return self._digests.get(sha)


def marker(config: Mapping[str, Any], key: str) -> Optional[str]:
    """A fork marker's stripped value; ``None`` when absent, blank or not text."""
    value = config.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


def title_source_of(cell: Optional[str]) -> Optional[TitleSource]:
    return _TITLE_SOURCE_OUT.get(cell) if cell is not None else None


def _instant(value: Any, sid: str, field: str) -> Optional[float]:
    instant = stored_instant(value, session_id=sid, field=field)
    return None if instant is None else instant.timestamp()


def _fork_after(config: Mapping[str, Any]) -> Optional[int]:
    value = config.get("_fork_after_row_id")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _decoded(text: Optional[str]) -> Any:
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


#: The lazy fields of a record by group, each group read on the first access of any of its fields: the counts, the
#: usage (sums, costs, billing route and cost labels; the holder's usage buffer drains first) and the revision counts.
COUNT_FIELDS: tuple[str, ...] = ("message_count", "tool_call_count")
USAGE_FIELDS: tuple[str, ...] = (
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens", "api_call_count",
    "estimated_cost_usd", "actual_cost_usd", "billing_provider", "billing_base_url", "billing_mode", "cost_status",
    "cost_source", "pricing_version",
)
REVISION_FIELDS: tuple[str, ...] = ("rewind_count", "transcript_revision")
#: The record fields read on first access (the counts, the usage and the revision counts), never by the core row read.
LAZY_FIELDS: frozenset[str] = frozenset((*COUNT_FIELDS, *USAGE_FIELDS, *REVISION_FIELDS))
#: The cells decoded from the row's own texts on first access: the config and what its markers name, the origin, the
#: tools pin, and the prompt and tools digests.
CONFIG_FIELDS: tuple[str, ...] = (
    "model_config", "model_config_corrupt", "lineage_kind", "reset_from", "branched_from", "lineage_origin_id",
    "fork_after_row_id",
)
_DERIVED_FIELDS: frozenset[str] = frozenset((*CONFIG_FIELDS, "origin", "tool_pin", "system_prompt_hash", "tool_names"))

_RECORD_FIELDS = dataclasses.fields(SessionRecord)
#: The slot of each record field on :class:`SessionRecord` (a frozen slotted dataclass): an unset slot raises
#: AttributeError on read.
_SLOTS: dict[str, Any] = {f.name: SessionRecord.__dict__[f.name] for f in _RECORD_FIELDS}
# Resolution writes a group's slots under this lock, so two threads reading the same record see one value per field.
_RESOLVING = threading.Lock()


class _Deferred:
    """One deferred field of :class:`LazySessionRecord`: its :class:`SessionRecord` slot once set, else the record's
    loader for the field fills its group's slots first. Every other field stays a plain slot read."""

    __slots__ = ("_slot", "name")

    def __init__(self, name: str) -> None:
        self.name = name
        self._slot = _SLOTS[name]

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        if obj is None:
            return self
        try:
            return self._slot.__get__(obj, owner)
        except AttributeError:
            return _resolve(obj, self.name)

    def __set__(self, obj: Any, value: Any) -> None:
        self._slot.__set__(obj, value)


class LazySessionRecord(SessionRecord):
    """A :class:`SessionRecord` whose counts, usage and revision counts (:data:`LAZY_FIELDS`) and whose decoded and
    hashed cells (the config and its markers, origin, tools pin, prompt and tools digests) are computed on first access,
    one group at a time, once; a record built by ``dataclasses.replace`` holds plain cells."""

    __slots__ = ("_lazy_groups",)

    def __eq__(self, other: object) -> bool:
        # A record equals any record of the same cells, plain or lazy (the dataclass eq refuses another class).
        if not isinstance(other, SessionRecord):
            return NotImplemented
        return all(getattr(self, f.name) == getattr(other, f.name) for f in _RECORD_FIELDS)

    __hash__ = SessionRecord.__hash__

    def __reduce__(self) -> Any:
        # Pickled and copied as a plain record with its loaded values.
        return (SessionRecord, tuple(getattr(self, f.name) for f in _RECORD_FIELDS))


for _name in sorted(LAZY_FIELDS | _DERIVED_FIELDS):
    setattr(LazySessionRecord, _name, _Deferred(_name))
del _name


class ListedSessionRecord(LazySessionRecord):
    """A listing's :class:`LazySessionRecord`: its ``system_prompt`` is read on first access too (the listing reads no
    prompt body until a record asks; :class:`ListedPrompts`). Every other record keeps the prompt a plain slot."""

    __slots__ = ()


ListedSessionRecord.system_prompt = _Deferred("system_prompt")  # ty: ignore[invalid-assignment]  # a descriptor over the slot, as LazySessionRecord's fields

_GROUPS_SLOT = LazySessionRecord.__dict__["_lazy_groups"]


def _resolve(record: Any, name: str) -> Any:
    """Fill the group of ``record``'s deferred field ``name`` (a field already set keeps its value; a value the loader
    returns for another group's field is dropped) and read it."""
    try:
        groups = _GROUPS_SLOT.__get__(record)
    except AttributeError:
        raise AttributeError(name) from None
    load = groups.get(name)
    if load is None:
        # Another thread resolved the group after this read missed its slot: the slot is set now (the resolver sets
        # the slots before it drops the loader, both under the lock). A field no group defers raises as before.
        with _RESOLVING:
            return _SLOTS[name].__get__(record)
    values = load()
    with _RESOLVING:
        for field_name, value in values.items():
            if groups.get(field_name) is not load:     # another group's field (a projected row's counts are its tip's)
                continue
            slot = _SLOTS[field_name]
            try:
                slot.__get__(record)
            except AttributeError:
                slot.__set__(record, value)
        for field_name in [f for f, loader in groups.items() if loader is load]:
            del groups[field_name]                      # resolved: the loader (and what it holds) is released
    return _SLOTS[name].__get__(record)


_ZERO_TOTALS: dict[str, Any] = {
    "message_count": 0, "tool_call_count": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
    "cache_write_tokens": 0, "reasoning_tokens": 0, "api_call_count": 0, "estimated_cost_usd": None,
    "actual_cost_usd": None, "billing_provider": None, "billing_base_url": None, "billing_mode": None,
    "cost_status": None, "cost_source": None, "pricing_version": None, "rewind_count": 0, "transcript_revision": 0,
}


def _config_of(text: Any) -> tuple[dict[str, Any], bool]:
    """``(parse_model_config(text), is_corrupt_model_config(text))`` in one decode."""
    if not isinstance(text, str) or not text.strip():
        return parse_model_config(text), False
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}, True
    return (dict(value) if isinstance(value, Mapping) else {}), False


def _config_cells(text: Any, decoded: Optional[tuple[dict[str, Any], bool]] = None) -> dict[str, Any]:
    """The record cells read from the stored ``model_config`` text: the config, its corruption flag and its markers.
    ``decoded`` is ``(config, corrupt)`` of ``text`` when the row already decoded it."""
    config, corrupt = (dict(decoded[0]), decoded[1]) if decoded is not None else _config_of(text)
    kind, origin_id = SessionLineageKind.NONE, None
    for key, marker_kind in MARKERS:
        if marker(config, key):
            kind, origin_id = marker_kind, config[key]
            break
    return dict(
        model_config=config,
        model_config_corrupt=corrupt,
        lineage_kind=kind,
        reset_from=SessionId(rf) if (rf := marker(config, "_reset_from")) else None,
        branched_from=SessionId(bf) if (bf := marker(config, "_branched_from")) else None,
        lineage_origin_id=SessionId(origin_id) if origin_id else None,
        fork_after_row_id=_fork_after(config),
    )


def _origin_of(text: Optional[str]) -> Optional[dict[str, Any]]:
    origin = _decoded(text)
    return dict(origin) if isinstance(origin, Mapping) else None


def text_digest(text: Optional[str]) -> Optional[str]:
    """The SHA-256 of a stored text as hex (None for an absent text): a record's ``system_prompt_hash`` and a listing
    row's ``tool_names``."""
    return None if text is None else hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


class TotalsLoader:
    """The loaders of a record's lazy groups: ``counts()``, ``usage()`` and ``revisions()`` each return at least its
    group's fields (a record keeps only those); calling the loader returns them all."""

    __slots__ = ("counts", "revisions", "usage")

    def __init__(self, counts: Callable[[], Mapping[str, Any]], usage: Callable[[], Mapping[str, Any]],
                 revisions: Callable[[], Mapping[str, Any]]) -> None:
        self.counts, self.usage, self.revisions = counts, usage, revisions

    def __call__(self) -> dict[str, Any]:
        return {**self.usage(), **self.revisions(), **self.counts()}


def build_record(row: Row, *, resolve_pin: bool = True,
                 loader: Optional[TotalsLoader | Callable[[], Mapping[str, Any]]] = None,
                 known: Optional[Mapping[str, Any]] = None,
                 tools_digest: Optional[Callable[[], Optional[str]]] = None,
                 listed_prompt: Optional[Callable[[], Optional[str]]] = None,
                 digests: Optional[tuple[Optional[str], Optional[str]]] = None) -> SessionRecord:
    """The record of one joined row. ``resolve_pin`` False carries the tools pin's content hash (listing reads);
    ``loader`` supplies the lazy counts, usage and revision counts (a :class:`TotalsLoader`, or one callable returning
    them all; without one they read zero and unset); ``known`` holds lazy fields a batched read already has (a
    listing's counts), which never call the loader; ``tools_digest`` reads the tools-text digest of a ``listed`` row,
    which left the text out (:meth:`ListedTools.of`); ``listed_prompt`` reads the prompt text of a row read without it
    on first access (:meth:`ListedPrompts.of`); ``digests`` holds the ``(prompt, tools)`` text digests a listing row
    stores (its body hashes), so neither text is read to hash it. A record with a loader decodes and hashes its texts
    on first access; one without is built whole."""
    sid = row["id"]
    config_text, origin_text = row["model_config_json"], row["origin_text"]
    held = row._decoded
    decoded = (held[1], held[2]) if held is not None and held[0] is config_text else None
    prompt, tools = row["system_prompt"], row["tools_json"]
    tools_hash: Callable[[], Optional[str]] = (
        tools_digest if tools_digest is not None and not resolve_pin else lambda: text_digest(tools))
    prompt_hash: Callable[[], Optional[str]] = lambda: text_digest(prompt)
    if digests is not None:
        prompt_hash, tools_hash = (lambda: digests[0]), (lambda: digests[1])
    ended_at, end_reason = row.effective_end
    archived = row["archived"]
    cells: dict[str, Any] = dict(
        session_id=SessionId(sid),
        source=row["source"] or "",
        created_source=row["created_source"],
        user_id=row["user_id"],
        session_key=row["session_key"],
        chat_id=row["chat_id"],
        chat_type=row["chat_type"],
        thread_id=row["thread_id"],
        display_name=row["display_name"],
        expiry_finalized=False,
        model=row.effective_model,
        parent_session_id=SessionId(p) if (p := row.parent_id) else None,
        started_at=_instant(row["started"], sid, "started_at") or UNTRUSTED_INSTANT.timestamp(),
        ended_at=_instant(ended_at, sid, "ended_at"),
        end_reason=end_reason,
        cwd=row["cwd"],
        git_branch=row["git_branch"],
        git_repo_root=row["git_repo_root"],
        git_metadata_generation=int(row["git_generation"] or 0),
        title=row["title"],
        title_source=title_source_of(row["title_source"]) if row["title"] is not None else None,
        last_activity_at=row["activity_at"],
        last_activity_description=row["activity_description"],
        last_activity_provenance=row["activity_provenance"],
        turn_started_at=row["turn_started_at"],
        handoff_state=row["handoff_state"],
        handoff_platform=row["handoff_platform"],
        handoff_error=row["handoff_error"],
        compression_failure_cooldown_until=row["compaction_cooldown_until"],
        compression_failure_error=row["compaction_error"],
        compression_fallback_streak=int(row["compaction_fallback_streak"] or 0),
        compression_ineffective_count=int(row["compaction_ineffective_count"] or 0),
        compression_recovery_deadline=row["compaction_recovery_deadline"],
        compression_overload_streak=int(row["compaction_overload_streak"] or 0),
        compression_count=int(row["compaction_count"] or 0),
        profile_name=row["profile_name"],
        transport_profile=row["transport_profile"],
        archived=archived is not None,
        auto_archived=archived == "auto",
        pinned=bool(row["pinned"]),
        hidden=bool(row["hidden"]),
        last_read_at=row["last_read_at"],
        runtime_revision=int(row["lease_revision"] or 0),
        runtime_generation=int(row["lease_generation"] or 0),
        model_config_json=config_text,
        origin_json=origin_text,
        prompt_cache_clock=row["prompt_cache_clock_json"],
        project_id=row["project_id"],
    )
    if resolve_pin:
        cells["tool_names"] = tools
    else:
        cells["tool_pin"] = None
    if listed_prompt is None:
        cells["system_prompt"] = prompt
    if loader is None:
        return SessionRecord(
            **cells, **_config_cells(config_text, decoded), origin=_origin_of(origin_text),
            system_prompt_hash=prompt_hash(),
            **({"tool_pin": _decoded(tools)} if resolve_pin else {"tool_names": tools_hash()}),
            **({"system_prompt": listed_prompt()} if listed_prompt is not None else {}),
            **_ZERO_TOTALS)
    kind = ListedSessionRecord if listed_prompt is not None else LazySessionRecord
    record = kind.__new__(kind)
    for name, value in (*cells.items(), *(known or {}).items()):
        _SLOTS[name].__set__(record, value)
    if not isinstance(loader, TotalsLoader):
        whole = loader
        loader = TotalsLoader(whole, whole, whole)
    config_group = lambda: _config_cells(config_text, decoded)
    groups: dict[str, Callable[[], Mapping[str, Any]]] = dict.fromkeys(CONFIG_FIELDS, config_group)
    groups["origin"] = lambda: {"origin": _origin_of(origin_text)}
    groups["system_prompt_hash"] = lambda: {"system_prompt_hash": prompt_hash()}
    if listed_prompt is not None:
        groups["system_prompt"] = lambda: {"system_prompt": listed_prompt()}
    if resolve_pin:
        groups["tool_pin"] = lambda: {"tool_pin": _decoded(tools)}
    else:
        groups["tool_names"] = lambda: {"tool_names": tools_hash()}
    groups.update(dict.fromkeys(COUNT_FIELDS, loader.counts))
    groups.update(dict.fromkeys(USAGE_FIELDS, loader.usage))
    groups.update(dict.fromkeys(REVISION_FIELDS, loader.revisions))
    _GROUPS_SLOT.__set__(record, groups)
    return record


# ------------------------------------------------------------------ the lazy counts and usage

# A record's usage group: ``p3.totals`` without the log-tail aggregate (the counts group reads the log; the usage
# reads the rollup row, the usage tail and the route walks only), read with :func:`rollup._usage`.
_USAGE_NAMES: tuple[str, ...] = tuple(name for name, _ in rollup._TOTALS_COLUMNS if not name.startswith("t_"))


def _usage_sql() -> str:
    full = rollup._totals_sql(fold=False)
    select = "SELECT " + ", ".join(expr for _, expr in rollup._TOTALS_COLUMNS)
    tail = re.search(r"\n    CROSS JOIN \(\n        SELECT COUNT\(\*\) FILTER \(WHERE m\.kind IN .*?FROM messages m WHERE m\.session_id = \?1 "
                     r"AND m\.seq > [^\n]*\) t", full, re.DOTALL)
    assert full.startswith(select) and tail is not None, "p3.totals changed shape"
    narrowed = full.replace(tail.group(0), "")
    return "SELECT " + ", ".join(expr for name, expr in rollup._TOTALS_COLUMNS if not name.startswith("t_")) + \
        narrowed[len(select):]


_USAGE_ONLY = sql_registry.declare(
    "p3.totals.usage", "user read", _usage_sql(),
    reason="one session: its rollup row by primary key, the one-row aggregate of its usage past the row's "
           "usage_through (usage_session range), and backward walks of its usage that stop at the first match",
    expect="usage_session (session_id=?",
)


# The whole log's rewind and revising entries: no seq bound at all.
# A projected root's revision counts in one statement: the root's rewinds, its tip's transcript revision (main
# fe933998a32: a compressed conversation lists its newest session's revision).
_PROJECTED_REWINDS = sql_registry.declare(
    "sessions.rewinds.projected", "user read",
    """SELECT COUNT(*) FILTER (WHERE session_id = ?1 AND kind = 'rewind'),
              COUNT(*) FILTER (WHERE session_id = ?2 AND kind IN ('compaction','prune','rewind','edit'))
    FROM messages INDEXED BY messages_edits_seq WHERE session_id IN (?1, ?2) AND kind != 'message'""",
    reason="two sessions' non-message entries by messages_edits_seq (each session's edit overlay, small per session)",
    expect="messages_edits_seq (session_id=?)",
)
_ALL_REWINDS = sql_registry.declare(
    "sessions.rewinds.all", "user read",
    """SELECT COUNT(*) FILTER (WHERE kind = 'rewind'),
              COUNT(*) FILTER (WHERE kind IN ('compaction','prune','rewind','edit'))
    FROM messages INDEXED BY messages_edits_seq WHERE session_id = ?1 AND kind != 'message'""",
    reason="one session's non-message entries by messages_edits_seq (the session's edit overlay, small per session)",
    expect="messages_edits_seq (session_id=?)",
)


# The live counts of a batch of sessions (a listing's rows), the counts a record's lazy load reads for one: message
# entries no later compaction, prune or rewind covers, and the tool_call parts of those entries (an entry's latest
# prune_rewrite edit carries its parts when one replaced them). A session with a rollup row and no retracting or
# edit entry past the row's head reads the row plus the entries past its head (``p3.fast``); any other walks its log.
_LIVE = """FROM messages m WHERE m.session_id = j.value AND m.kind IN ('message','observation','compaction')
      AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                      WHERE c.session_id = j.value AND c.kind != 'message' AND c.kind IN ('compaction','prune','rewind')
                        AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)"""
_TAIL = """FROM messages t WHERE t.session_id = j.value AND t.seq > r.head_seq
      AND t.kind IN ('message','observation','compaction')"""
# Past the row's head, an entry that changes earlier counts: a cover, or an edit that rewrites or recounts parts.
_FAST = """r.session_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM messages x INDEXED BY messages_edits_seq
        WHERE x.session_id = j.value AND x.kind != 'message' AND x.seq > r.head_seq
          AND (x.kind IN ('compaction','prune','rewind') OR x.edit_op IN ('prune_rewrite','recount')))"""
_LIVE_COUNTS = sql_registry.declare(
    "sessions.live_counts", "user read",
    f"""SELECT j.value,
           CASE WHEN {_FAST} THEN r.live_count + (SELECT COUNT(*) {_TAIL}) ELSE (SELECT COUNT(*) {_LIVE}) END,
           CASE WHEN {_FAST} THEN r.tool_call_count + (SELECT COALESCE(SUM((SELECT COUNT(*) FROM parts p
                    WHERE p.message_id = t.id AND p.kind = 'tool_call')), 0) {_TAIL})
           ELSE (SELECT COALESCE(SUM((SELECT COUNT(*) FROM parts p WHERE p.kind = 'tool_call' AND p.message_id = COALESCE(
                (SELECT e.id FROM messages e INDEXED BY messages_edit_target
                 WHERE e.session_id = j.value AND e.kind = 'edit' AND e.to_seq = m.seq
                   AND (e.edit_op = 'prune_rewrite'
                        OR (e.edit_op IN ('content', 'api_content') AND EXISTS (
                            SELECT 1 FROM messages rc INDEXED BY messages_edits_seq
                            WHERE rc.session_id = j.value AND rc.kind != 'message' AND rc.kind = 'edit'
                              AND rc.edit_op = 'recount' AND rc.seq > e.seq)))
                 ORDER BY e.seq DESC LIMIT 1), m.id))), 0) {_LIVE}) END
    FROM json_each(?1) j LEFT JOIN pj.session_rollup r ON r.session_id = j.value""",
    reason="one row per listed session (the JSON array, bounded by the listing's window): its rollup row by primary "
           "key plus the entries past the row's head by the (session_id, seq) range, or, without a row or past a "
           "retracting entry, its own entries against its edit entries",
    expect="SCAN j",
)


#: The sessions of the JSON array ?1 of ids (absent ids skipped), each with its whole log as the seq range ``[lo, hi)``.
#: Statements of ``_session_listing`` read their rows through it.
BOUNDS = """b(id, sid, lo, hi) AS (
        SELECT j.value, s.id, 1, 4611686018427387904 FROM json_each(?1) j CROSS JOIN sessions s ON s.id = j.value)"""

# The counts of a batch of sessions, each over its own log, with no rollup row read (a state.db writer has no
# projections.db attached).
_SEGMENT_LIVE_COUNTS = sql_registry.declare(
    "sessions.segment_live_counts", "user read",
    f"""WITH {BOUNDS}
    SELECT b.id, COUNT(m.id), COALESCE(SUM((SELECT COUNT(*) FROM parts p WHERE p.message_id = m.id AND p.kind = 'tool_call')), 0)
    FROM b LEFT JOIN messages m ON m.session_id = b.sid AND m.seq >= b.lo AND m.seq < b.hi
      AND m.kind IN ('message','observation','compaction')
      AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                      WHERE c.session_id = b.sid AND c.kind != 'message' AND c.kind IN ('compaction','prune','rewind')
                        AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)
    GROUP BY b.id""",
    reason="one group per listed session (the JSON array, bounded by the caller's list): its entries by the "
           "(session_id, seq) range, each probed against the session's edit entries",
    expect="SCAN j",
)


def live_counts(conn: Any, rows: Sequence[Any]) -> dict[str, dict[str, int]]:
    """``{id: {message_count, tool_call_count}}`` of ``rows`` in one read: each session by its rollup row and tail."""
    ids = list(dict.fromkeys(row["id"] for row in rows))
    found = conn.execute(_LIVE_COUNTS, (json.dumps(ids),)).fetchall() if ids else []
    return {sid: {"message_count": int(count), "tool_call_count": int(tools)} for sid, count, tools in found}


def projected_revisions(holder: Any, root: Row, tip: Row) -> Callable[[], dict[str, Any]]:
    """The revision loader of a projected root: its own rewind count, its tip's transcript revision, one read."""
    def revisions() -> dict[str, Any]:
        with holder.read() as rd:
            rewinds, revised = rd.execute(_PROJECTED_REWINDS, (root["sid"], tip["sid"])).fetchone()
        return {"rewind_count": int(rewinds or 0), "transcript_revision": int(revised or 0)}
    return revisions


class _LentReader:
    """The read side of a read-only holder, over the one connection a listing already holds."""

    read_only = True

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    @contextmanager
    def read(self, *, snapshot: bool = False) -> Iterator[Any]:
        yield self._conn


def record_source(holder: Any, conn: Any) -> Any:
    """What a listing's records load from: a writable holder on first access; a read-only store's ``conn``, before the
    listing returns (:func:`load_now`)."""
    return _LentReader(conn) if holder.read_only else holder


def load_now(source: Any, records: Sequence[SessionRecord]) -> None:
    """Load every value ``records`` would read from a read-only store later (one field per group): callers use a
    reader's records after they close it."""
    if source.read_only:
        for record in records:
            for name in (COUNT_FIELDS[0], USAGE_FIELDS[0], REVISION_FIELDS[0], "system_prompt"):
                getattr(record, name)


def totals_loader(holder: Any, row: Row, *, conn: Any = None) -> TotalsLoader:
    """The loaders of one row's lazy groups, each its own read: the counts (no drain), the usage (drains the holder's
    usage buffer for the session first, not on a thread running an event loop) and the revision counts. The session's
    rollup row and tails are read (the counts alone first, the whole totals for the usage).

    With ``conn`` (a read connection the caller holds in one snapshot, and must hold until the record's groups are
    read) every group reads on it and none drains: the caller drained the session's usage before opening it
    (:func:`drain_before_read`)."""
    sid = row["sid"]

    @contextmanager
    def read(snapshot: bool = False) -> Iterator[Any]:
        if conn is not None:
            yield conn
            return
        with holder.read(snapshot=snapshot) as fresh:
            yield fresh

    def counts() -> dict[str, Any]:
        with read(snapshot=True) as rd:                 # a retracting tail walks the log in the statement's snapshot
            live, calls = rollup.read_session_counts(rd, sid)
        return {"message_count": live, "tool_call_count": calls}

    def usage() -> dict[str, Any]:
        # The usage alone: no log-tail aggregate, and a retracting tail never walks the log again (counts() does).
        if conn is None and drain_before_read(holder):
            holder.drain_usage(sid)
        with read(snapshot=True) as rd:
            found = dict(zip(_USAGE_NAMES, rd.execute(_USAGE_ONLY, (sid,)).fetchone()))
            usage = rollup._usage(rd, sid, found)
        return {name: usage["api_calls"] if name == "api_call_count" else usage[name] for name in USAGE_FIELDS}

    def revisions() -> dict[str, Any]:
        with read() as rd:
            rewinds, revised = rd.execute(_ALL_REWINDS, (sid,)).fetchone()
        return {"rewind_count": int(rewinds or 0), "transcript_revision": int(revised or 0)}

    return TotalsLoader(counts, usage, revisions)


_TOTAL_FIELDS = ("message_count", "tool_call_count", "input_tokens", "output_tokens", "cache_read_tokens",
                 "cache_write_tokens", "reasoning_tokens", "estimated_cost_usd", "actual_cost_usd", "billing_provider",
                 "billing_base_url", "billing_mode", "cost_status", "cost_source", "pricing_version", "api_call_count")


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def drain_before_read(holder: Any) -> bool:
    """Whether a totals read drains the holder's usage buffer first: on a writable holder, not on a thread running an
    event loop, nor in a task or thread answering a waiting client (``client_waiting``), which reads the committed
    totals."""
    return not holder.read_only and not _on_event_loop() and not client_waiting()
