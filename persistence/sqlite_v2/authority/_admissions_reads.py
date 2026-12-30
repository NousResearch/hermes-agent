"""The admission ledger's reads on sqlite-v2 and its media door: the row reads, the gateway's partial-key and pending
probes, the webhook and API maintenance reads, the stored results, and the media paths the ledger and the transcript
still hold with the durable retirement candidates.

Retirement candidates are receipts (``retired_media:<sha256 of the path>``, ``retired_spillover:<name>``); the
contract's keys (``gateway.media.retired.v1.<digest>``, ``gateway.spillover.retired.v1.<name>``) are rebuilt on read
and translated back on drop.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from persistence.authority.admissions import AdmissionWait, wait_view
from persistence.core.errors import AuthorityRefusal
from session_rules.api_payloads import compacted_api_payload
from session_rules.automation import admits_identity
from session_rules.media import hosted_document_references

from .. import sql_registry
from ..conversation._parts import CONTENT_SLOT
from ..conversation._payloads import fetch_bodies
from ..ddl.state import RECEIPT_TYPED, receipt_typed, turn_typed
from ._admissions_extras import SET_PAYLOAD, terminal_api_admissions
from ._admissions_hold import held_requests
from ._admissions_rows import (
    IDENTITY, RECORD_COLS, STEER_EVIDENCE_PREFIX, WAIT_PREFIX, TurnRow, admission, check_epoch, get_meta,
    ledger_sorted, live, load_result, payload_text, tombstone,
)

__all__ = [
    "MEDIA_KEY", "SPILLOVER_KEY", "admitting", "api_compaction_candidates", "compact_api_payloads", "drop_retired_candidates",
    "find", "finish_result", "has_pending", "history_mentions", "latest", "ledger_busy", "list_rows", "list_unknown",
    "match", "pending_targets", "queue_hold", "record_retired_media", "retired_candidates", "settled_media",
    "settled_result", "steer_evidence", "terminal_ids", "unfinalized_webhook_admissions", "unheld_media", "wait",
    "webhook_ingress_payloads",
]

_LIVE = ("queued", "started", "unknown")

# A result poll reads the wide row (payload, result) only once it is terminal: first the live-turn cover when this
# process knows the admission's session, then the row by primary key with its wide columns only for a terminal status
# (SQLite reads a column's bytes only when the row returns it), in the :data:`COLS` order.
_LIVE_STATUS = sql_registry.declare(
    "admissions.result.live", "hot read",
    "SELECT status FROM turns INDEXED BY p1_turns_live_cover WHERE session_id = ?1 AND status != 'terminal' AND id = ?2")
_RESULT_ROW = sql_registry.declare(
    "admissions.result.row", "hot read",
    """SELECT id, session_id, ordinal, principal_id, request_id, intent, status, outcome,
       CASE WHEN status = 'terminal' THEN owner_epoch END, CASE WHEN status = 'terminal' THEN generation END,
       CASE WHEN status = 'terminal' THEN payload_json END, CASE WHEN status = 'terminal' THEN payload_digest END,
       CASE WHEN status = 'terminal' THEN result_text END, CASE WHEN status = 'terminal' THEN result_sha256 END,
       CASE WHEN status = 'terminal' THEN admitted_at END, started_at
FROM turns WHERE id = ?1""")

_PENDING = sql_registry.declare(
    "admissions.list.pending", "hot read",
    f"SELECT {RECORD_COLS} FROM turns WHERE session_id = ?1 AND status != 'terminal' ORDER BY ordinal")
_ALL = sql_registry.declare(
    "admissions.list.all", "hot read", f"SELECT {RECORD_COLS} FROM turns WHERE session_id = ?1 ORDER BY ordinal")
_NEWEST_FIRST = sql_registry.declare(
    "admissions.latest", "hot read", f"SELECT {RECORD_COLS} FROM turns WHERE session_id = ?1 ORDER BY ordinal DESC")
_BY_REQUEST = sql_registry.declare(
    "admissions.match.request", "hot read", f"SELECT {RECORD_COLS} FROM turns WHERE request_id = ?1")
_BY_PRINCIPAL = sql_registry.declare(
    "admissions.match.principal", "hot read",
    f"SELECT {RECORD_COLS} FROM turns INDEXED BY sqlite_autoindex_turns_2 WHERE principal_id = ?1",
    reason="one principal's turns (its identity key range), pinned: with statistics showing few principals the "
           "planner scans the rowid table instead",
    expect="SEARCH turns USING INDEX sqlite_autoindex_turns_2 (principal_id=?)")
_EVERY = sql_registry.declare(
    "admissions.match.every", "admin", f"SELECT {RECORD_COLS} FROM turns",
    reason="a match with no filter at all lists the whole ledger (an operator listing; every caller in the gateway "
           "names a filter)",
    expect="SCAN turns")
_PENDING_TARGETS = sql_registry.declare(
    "admissions.pending_targets", "maintenance",
    "SELECT DISTINCT session_id FROM turns WHERE status != 'terminal' AND status IN (SELECT value FROM json_each(?1))",
    reason="the live turns only (the p1_turns_live_cover partial index), deduplicated",
    expect="p1_turns_live_cover")
_PENDING_TARGETS_OF = sql_registry.declare(
    "admissions.pending_targets.principal", "maintenance",
    """SELECT DISTINCT session_id FROM turns
WHERE status != 'terminal' AND status IN (SELECT value FROM json_each(?1)) AND principal_id = ?2""",
    reason="one principal's turns (its identity autoindex range) or the live turns (the p1_turns_live_cover partial "
           "index), whichever the planner finds narrower; the status set is a JSON array of at most three",
    expect="turns USING")
_SETTLED_TARGETS = sql_registry.declare(
    "admissions.settled_targets", "maintenance", "SELECT DISTINCT session_id FROM turns WHERE status = 'terminal'",
    reason="a terminal-status target listing walks the ledger (no caller asks it on a turn path)",
    expect="SCAN turns")
_SETTLED_TARGETS_OF = sql_registry.declare(
    "admissions.settled_targets.principal", "maintenance",
    "SELECT DISTINCT session_id FROM turns WHERE principal_id = ?1 AND status = 'terminal'")
_UNKNOWN = sql_registry.declare(
    "admissions.unknown", "admin",
    f"SELECT {RECORD_COLS} FROM turns WHERE status != 'terminal' AND status = 'unknown'",
    reason="the live turns only (the p1_turns_live_cover partial index)", expect="p1_turns_live_cover")
_ANY_LIVE_ON = sql_registry.declare(
    "admissions.has_pending.live_on", "hot read",
    """SELECT 1 FROM json_each(?1) j CROSS JOIN turns t ON t.session_id = j.value
WHERE t.status != 'terminal' AND t.status IN (SELECT value FROM json_each(?2)) LIMIT 1""",
    reason="the named sessions (a JSON array), each a p1_turns_live_cover range", expect="p1_turns_live_cover")
_ANY_ON = sql_registry.declare(
    "admissions.has_pending.on", "hot read",
    """SELECT 1 FROM json_each(?1) j CROSS JOIN turns t ON t.session_id = j.value
WHERE t.status IN (SELECT value FROM json_each(?2)) LIMIT 1""",
    reason="the named sessions (a JSON array), each a (session_id, ordinal) autoindex range",
    expect="SEARCH t USING INDEX sqlite_autoindex_turns_3 (session_id=?)")
_ANY_LIVE = sql_registry.declare(
    "admissions.has_pending.live", "hot read",
    "SELECT 1 FROM turns WHERE status != 'terminal' AND status IN (SELECT value FROM json_each(?1)) LIMIT 1",
    reason="the live turns only (the p1_turns_live_cover partial index), first hit", expect="p1_turns_live_cover")
_ANY = sql_registry.declare(
    "admissions.has_pending.any", "hot read",
    "SELECT 1 FROM turns WHERE status IN (SELECT value FROM json_each(?1)) LIMIT 1",
    reason="any row in a status set holding 'terminal': the first row of the ledger answers it", expect="SCAN turns")
_BUSY = sql_registry.declare(
    "admissions.ledger_busy", "hot read",
    """SELECT 1 FROM turns WHERE session_id = ?1 AND status != 'terminal'
UNION ALL SELECT 1 FROM runs WHERE session_id IN (?2, ?3) AND status IN ('registered', 'running', 'unknown')
LIMIT 1""")
_WEBHOOK_INGRESS = sql_registry.declare(
    "admissions.webhook.ingress", "hot read",
    """SELECT payload_json FROM turns
WHERE json_extract(payload_json, '$.native_text_v1.source.chat_id') = ?1
  AND p_platform = 'webhook'
  AND p_no_automation = 1""")
_WEBHOOK_UNFINALIZED = sql_registry.declare(
    "admissions.webhook.unfinalized", "maintenance",
    """SELECT t.id FROM session_origins o CROSS JOIN sessions s ON s.id = o.session_id
  CROSS JOIN turns t ON t.session_id = o.session_id
WHERE o.source = 'webhook' AND s.ended_at IS NULL AND t.status = 'terminal' AND t.generation IS NOT NULL
  AND t.p_platform = 'webhook'
  AND t.p_no_automation = 1""")
_TERMINAL_IDS = sql_registry.declare(
    "admissions.terminal_ids", "maintenance",
    """SELECT t.id FROM json_each(?1) j CROSS JOIN turns t ON t.id = j.value WHERE t.status = 'terminal'
UNION
SELECT substr(r.key, 16) FROM json_each(?1) j CROSS JOIN receipts r ON r.key = 'turn_tombstone:' || j.value
WHERE r.kind = 'turn_tombstone'""",
    reason="the named ids (a JSON array the caller bounds), each a turns and a receipts primary-key seek",
    expect="VIRTUAL TABLE INDEX")
# Settled API admissions still carrying inline image data or an inline audio part (any request kind, Responses
# included), or a stored history outside the Responses API. ``?1`` is the inline-image pattern (:data:`_INLINE_IMAGE`).
# LIKE, not instr(): SQLite LIKE is ASCII case-insensitive, as the inline-image detector is. ``"input_audio"`` with its
# quotes matches only a JSON key/value: typed text keeps its quotes escaped.
_API_PREDICATE = """((p_api_media_type IS NOT NULL AND payload_json LIKE +?1)
       OR (p_api_history_type = 'array' AND request_id NOT LIKE 'responses:%')
       OR (json_type(payload_json, '$.api_turn_v1') IS NOT NULL AND payload_json LIKE '%"input_audio"%'))"""
_INLINE_IMAGE = "%data:image/%"
_API_CANDIDATES = sql_registry.declare(
    "admissions.api.candidates", "maintenance",
    f"SELECT id FROM turns INDEXED BY sqlite_autoindex_turns_2 WHERE principal_id = 'api' AND status = 'terminal' "
    f"AND {_API_PREDICATE}",
    reason="the API principal's turns (its identity key range), pinned: with statistics showing few principals the "
           "planner scans the rowid table instead",
    expect="SEARCH turns USING INDEX sqlite_autoindex_turns_2 (principal_id=?)")
_API_CANDIDATE = sql_registry.declare(
    "admissions.api.candidate", "maintenance",
    f"SELECT payload_json, request_id FROM turns WHERE id = ?2 AND principal_id = 'api' AND status = 'terminal' "
    f"AND {_API_PREDICATE}")
_HELD = sql_registry.declare(
    "admissions.media.held", "maintenance",
    """SELECT status, request_id, json_extract(payload_json,
        '$.attachments_v1.media', '$.native_text_v1.media', '$.api_turn_v1.media'),
    CASE WHEN status != 'terminal' AND request_id LIKE 'hosted:%'
         THEN CAST(json_extract(payload_json, '$.text') AS BLOB) END
FROM turns WHERE status != 'terminal' OR p_api_media_type IS NOT NULL""",
    reason="media retirement (maintenance, off the turn path): the live turns' media and every API turn's images",
    expect="SCAN turns")
_LAST_MESSAGE = sql_registry.declare(
    "admissions.media.last_message", "maintenance", "SELECT COALESCE(MAX(id), 0) AS high FROM messages")
# The content slot of every entry above ``after``, prefiltered on the candidates' digests (one bound JSON array, so the
# statement's size never grows with the candidate count); a spilled body is matched after its payload is read.
_MENTIONS = sql_registry.declare(
    "admissions.media.mentions", "maintenance",
    f"""WITH digests(value) AS MATERIALIZED (SELECT value FROM json_each(?1))
SELECT p.body, p.blob_sha256 FROM messages m CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal = {CONTENT_SLOT}
WHERE m.id > ?2 AND (p.blob_sha256 IS NOT NULL OR EXISTS (SELECT 1 FROM digests WHERE instr(p.body, digests.value)))""",
    reason="media retirement (maintenance): every entry above the caller's id watermark (a rowid range), each "
           "content part by its (message_id, ordinal) key, tested against the candidates' digests (a JSON array)",
    expect="SEARCH m USING INTEGER PRIMARY KEY (rowid>?)")
_SETTLED_MEDIA = sql_registry.declare(
    "admissions.media.settled", "maintenance",
    """SELECT json_extract(payload_json, '$.attachments_v1.media', '$.native_text_v1.media') FROM turns
WHERE status = 'terminal' AND (p_att_media_type IS NOT NULL OR p_native_media_type IS NOT NULL)
ORDER BY id""",
    reason="media retirement (maintenance, off the turn path): the settled turns' media lists",
    expect="SCAN turns")
_RECORD_MEDIA = sql_registry.declare(
    "admissions.media.record", "maintenance",
    f"""INSERT OR IGNORE INTO receipts(key, kind, result_json, created_at, {', '.join(RECEIPT_TYPED)})
VALUES ('retired_media:' || ?1, 'retired_media', ?2, unixepoch('subsec'), ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)""")
_CANDIDATES = {
    "media": sql_registry.declare(
        "admissions.media.candidates", "maintenance",
        """SELECT substr(key, 15), result_json FROM receipts
WHERE key >= 'retired_media:' AND key < 'retired_media;' AND kind = 'retired_media' ORDER BY key"""),
    "spillover": sql_registry.declare(
        "admissions.spillover.candidates", "maintenance",
        """SELECT substr(key, 19), result_json FROM receipts
WHERE key >= 'retired_spillover:' AND key < 'retired_spillover;' AND kind = 'retired_spillover' ORDER BY key"""),
}
_DROP_CANDIDATE = sql_registry.declare(
    "admissions.media.drop", "maintenance",
    "DELETE FROM receipts WHERE key = ?1 AND kind IN ('retired_media', 'retired_spillover')")

#: The contract's candidate key prefixes and the receipt key prefix each maps to.
MEDIA_KEY = "gateway.media.retired.v1."
SPILLOVER_KEY = "gateway.spillover.retired.v1."
_RECEIPT_KEY = {MEDIA_KEY: "retired_media:", SPILLOVER_KEY: "retired_spillover:"}
_CONTRACT_KEY = {"media": MEDIA_KEY, "spillover": SPILLOVER_KEY}


def _rows(cursor: Any) -> list[TurnRow]:
    return [TurnRow.of(r) for r in cursor.fetchall()]


# ------------------------------------------------------------------ row reads

def find(conn: Any, *, principal_id: str, session_id: str, request_id: str) -> Optional[TurnRow]:
    """The live row at the identity (the store holds no alias, so a session id names its own rows only)."""
    found = conn.execute(IDENTITY, (principal_id, session_id, request_id)).fetchone()
    return None if found is None else TurnRow.of(found)


def list_rows(conn: Any, *, session_id: str, pending_only: bool) -> list[TurnRow]:
    return _rows(conn.execute(_PENDING if pending_only else _ALL, (session_id,)))


_ADMITTING = sql_registry.declare(
    "admissions.admitting", "hot read",
    f"""SELECT {RECORD_COLS} FROM turns
WHERE principal_id >= 'automation:' AND principal_id < 'automation;'
  AND +session_id = ?1
  AND (instr(payload_json, ?2) OR instr(payload_json, ?3))
ORDER BY ordinal""",
    reason="producer rows of one session on the (principal_id, session_id, request_id) unique index, ordered by ordinal",
    expect="USING INDEX sqlite_autoindex_turns_2",
)


def _stored_spellings(text: str) -> tuple[str, str]:
    spellings = {json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1]}
    clean = sorted(s for s in spellings if s.isascii() or not any("\ud800" <= c <= "\udfff" for c in s))
    return (clean[0], clean[-1])


def latest(conn: Any, *, session_id: str, payload_marker: str,
           accept: Optional[Callable[[Mapping[str, Any]], bool]] = None) -> Optional[TurnRow]:
    """The newest row whose payload holds ``payload_marker`` (and passes ``accept``), walking the session's ordinals
    down to the first."""
    cursor = conn.execute(_NEWEST_FIRST, (session_id,))
    try:
        while True:
            batch = cursor.fetchmany(32)
            if not batch:
                return None
            for values in batch:
                row = TurnRow.of(values)
                if (isinstance(row["payload"], dict) and payload_marker in row["payload"]
                        and (accept is None or accept(row["payload"]))):
                    return row
    finally:
        cursor.close()


def admitting(conn: Any, *, session_id: str, identity: str) -> Optional[TurnRow]:
    """The first row of ``session_id`` by ordinal whose automation descriptor admits ``identity``."""
    s0, s1 = _stored_spellings(identity)
    rows = _rows(conn.execute(_ADMITTING, (session_id, s0, s1)))
    return next((row for row in rows if admits_identity(row["payload"], identity)), None)


def match(conn: Any, *, request_id: Optional[str], admission_id: Optional[str], principal_id: Optional[str],
          session_id: Optional[str], include_retired: bool) -> list[TurnRow]:
    """Live rows matching every given filter in ledger order, read through the narrowest key the filters name; with
    ``include_retired`` and a request id, the API tombstones carrying it that match the other filters."""
    given = {key: value for key, value in (("principal_id", principal_id), ("session_id", session_id),
                                           ("request_id", request_id), ("id", admission_id)) if value is not None}
    if admission_id is not None:
        found = live(conn, admission_id)
        rows = [found] if found is not None else []
    elif session_id is not None and principal_id is not None and request_id is not None:
        rows = [r for r in [find(conn, principal_id=principal_id, session_id=session_id, request_id=request_id)] if r]
    elif session_id is not None:
        rows = list_rows(conn, session_id=session_id, pending_only=False)
    elif request_id is not None:
        rows = _rows(conn.execute(_BY_REQUEST, (request_id,)))
    elif principal_id is not None:
        rows = _rows(conn.execute(_BY_PRINCIPAL, (principal_id,)))
    else:
        rows = _rows(conn.execute(_EVERY))
    rows = ledger_sorted(r for r in rows if all(r[key] == value for key, value in given.items()))
    if include_retired and request_id is not None:
        rows += [r for r in terminal_api_admissions(conn, request_id)
                 if all(r[key] == value for key, value in given.items())]
    return rows


def list_unknown(conn: Any) -> list[TurnRow]:
    return ledger_sorted(_rows(conn.execute(_UNKNOWN)))


def pending_targets(conn: Any, *, statuses: frozenset[str], principal_id: Optional[str]) -> frozenset[str]:
    live = json.dumps(sorted(set(statuses) & set(_LIVE)))
    found: set[str] = set()
    if live != "[]":
        if principal_id is None:
            found |= {r[0] for r in conn.execute(_PENDING_TARGETS, (live,))}
        else:
            found |= {r[0] for r in conn.execute(_PENDING_TARGETS_OF, (live, principal_id))}
    if "terminal" in statuses:
        if principal_id is None:
            found |= {r[0] for r in conn.execute(_SETTLED_TARGETS)}
        else:
            found |= {r[0] for r in conn.execute(_SETTLED_TARGETS_OF, (principal_id,))}
    return frozenset(found)


def has_pending(conn: Any, *, session_ids: Sequence[str], statuses: Optional[frozenset[str]]) -> bool:
    wanted = sorted(statuses) if statuses is not None else [*_LIVE, "terminal"]
    if not wanted:
        return False
    live_only = "terminal" not in wanted
    encoded = json.dumps(wanted)
    if session_ids:
        ids = json.dumps(list(dict.fromkeys(session_ids)))
        return conn.execute(_ANY_LIVE_ON if live_only else _ANY_ON, (ids, encoded)).fetchone() is not None
    return conn.execute(_ANY_LIVE if live_only else _ANY, (encoded,)).fetchone() is not None


def ledger_busy(conn: Any, session_id: str, target: str) -> bool:
    return conn.execute(_BUSY, (session_id, session_id, target)).fetchone() is not None


def webhook_ingress_payloads(conn: Any, chat_id: str) -> list[Any]:
    return [json.loads(r[0]) for r in conn.execute(_WEBHOOK_INGRESS, (chat_id,))]


def unfinalized_webhook_admissions(conn: Any) -> list[str]:
    return [r[0] for r in conn.execute(_WEBHOOK_UNFINALIZED)]


def terminal_ids(conn: Any, admission_ids: Sequence[str]) -> frozenset[str]:
    ids = [i for i in dict.fromkeys(admission_ids) if isinstance(i, str)]
    if not ids:
        return frozenset()
    return frozenset(r[0] for r in conn.execute(_TERMINAL_IDS, (json.dumps(ids),)))


# ------------------------------------------------------------------ stored results

def _result(conn: Any, row: Mapping[str, Any]) -> Any:
    """The row's stored result decoded: inline, else its body in payloads.db (``storage_unavailable`` when gone)."""
    if isinstance(row["result_text"], str):
        return load_result(row["result_text"])
    sha = row["result_sha256"]
    body = fetch_bodies(conn, [sha]).get(sha)
    if body is None:
        raise AuthorityRefusal("storage_unavailable")
    return load_result(body)


def _stored(row: Mapping[str, Any]) -> bool:
    return row["result_text"] is not None or row["result_sha256"] is not None


def settled_result(conn: Any, admission_id: str, session_id: Optional[str] = None) -> Optional[tuple[TurnRow, Any]]:
    """``(row, result)`` of a terminal row holding a stored result, else None; ``not_found`` for no row.
    ``session_id`` is where the admission was last seen (a hint: a miss reads the row)."""
    if not isinstance(admission_id, str):
        raise AuthorityRefusal("not_found")
    if session_id is not None and conn.execute(_LIVE_STATUS, (session_id, admission_id)).fetchone() is not None:
        return None
    found = conn.execute(_RESULT_ROW, (admission_id,)).fetchone()
    if found is not None and found[6] != "terminal":                 # the status column: still live
        return None
    row = TurnRow.of(found) if found is not None else tombstone(conn, admission_id)
    if row is None:
        raise AuthorityRefusal("not_found")
    if row["status"] != "terminal" or not _stored(row):
        return None
    return row, _result(conn, row)


def finish_result(conn: Any, *, epoch: int, admission_id: str, generation: int) -> tuple[TurnRow, Any]:
    """``(row, result)`` of this owner's claim: the result None while the row is not terminal, ``storage_unavailable``
    for a terminal row that stored none."""
    check_epoch(conn, epoch)
    row = admission(conn, admission_id)
    if row["owner_epoch"] != epoch or row["generation"] != generation:
        raise AuthorityRefusal("stale_generation")
    if row["status"] != "terminal":
        return row, None
    if not _stored(row):
        raise AuthorityRefusal("storage_unavailable")
    return row, _result(conn, row)


# ------------------------------------------------------------------ the ledger's state_meta records

def queue_hold(conn: Any, session_id: str) -> frozenset[str]:
    return held_requests(conn, session_id)


def steer_evidence(conn: Any, admission_id: str) -> Any:
    """The delivery evidence an interrupted transfer settled with (``settle_transfers``)."""
    stored = get_meta(conn, STEER_EVIDENCE_PREFIX + admission_id)
    return None if stored is None else json.loads(stored)


def wait(conn: Any, admission_id: str) -> Optional[AdmissionWait]:
    """The recorded wait read against the row's current claim; writes nothing."""
    stored = get_meta(conn, WAIT_PREFIX + admission_id)
    if stored is None:
        return None
    row = live(conn, admission_id)
    return None if row is None else wait_view(admission_id, json.loads(stored), row["status"], row["owner_epoch"],
                                              row["generation"])


# ------------------------------------------------------------------ API payload compaction

def api_compaction_candidates(conn: Any) -> list[str]:
    return [r[0] for r in conn.execute(_API_CANDIDATES, (_INLINE_IMAGE,))]


def compact_api_payloads(conn: Any, ids: Sequence[str]) -> int:
    """Each given row still a candidate, rewritten by ``compacted_api_payload``; the digest is untouched."""
    compacted = 0
    for row_id in ids:
        found = conn.execute(_API_CANDIDATE, (_INLINE_IMAGE, row_id)).fetchone()
        if found is None:
            continue
        payload = compacted_api_payload(json.loads(found[0]), found[1])
        if payload is not None:
            conn.execute(SET_PAYLOAD, (row_id, payload_text(payload), *turn_typed(payload)))
            compacted += 1
    return compacted


# ------------------------------------------------------------------ media

def _held_paths(conn: Any, media_root: str) -> set[str]:
    held: set[str] = set()
    for status, request_id, encoded, prompt in conn.execute(_HELD).fetchall():
        attachments, native, api = json.loads(encoded)
        # The prompt is read as bytes: a lone surrogate escaped in the stored JSON decodes to bytes that are not UTF-8.
        text = None if prompt is None else bytes(prompt).decode("utf-8", "surrogatepass")
        references = list(api or ())
        if status != "terminal":
            references += list(attachments or ()) + list(native or ())
            references += hosted_document_references(request_id, {"text": text}, media_root)
        held.update(reference["path"] for reference in references)
    return held


def _mentions(conn: Any, holder: Any, references: Sequence[Mapping[str, Any]], after_id: int) -> set[str]:
    """The reference paths an entry above ``after_id`` mentions by their ``<sha256>/<name>`` tail, either separator,
    raw or JSON-escaped."""
    needles: dict[str, str] = {}
    for reference in references:
        raw = reference["path"]
        for tail in (reference["sha256"] + sep + Path(raw).name for sep in ("/", "\\")):
            needles[tail] = needles[json.dumps(tail)[1:-1]] = raw
    if not needles:
        return set()
    digests = sorted({reference["sha256"] for reference in references})
    found: set[str] = set()
    spilled: set[str] = set()
    for body, sha in conn.execute(_MENTIONS, (json.dumps(digests), int(after_id))):
        if sha is not None:
            spilled.add(sha)                                 # its inline body is only a preview
        elif body is not None:
            found.update(raw for needle, raw in needles.items() if needle in body)
    names = sorted(spilled)
    for start in range(0, len(names), 16):                   # every large body of the store: a few in memory at a time
        batch = names[start:start + 16]
        with holder.read() as reader:
            fetched = fetch_bodies(reader, batch)
        # A body that cannot be read is no proof the file is unmentioned.
        if fetched.keys() != set(batch):
            raise AuthorityRefusal("storage_unavailable")
        found.update(raw for text in fetched.values() if text for needle, raw in needles.items() if needle in text)
    return found


def history_mentions(holder: Any, references: Sequence[Mapping[str, Any]]) -> tuple[int, set[str]]:
    with holder.read(snapshot=True) as conn:
        high = conn.execute(_LAST_MESSAGE).fetchone()[0]
        return int(high), _mentions(conn, holder, references, 0)


def unheld_media(holder: Any, references: Sequence[Mapping[str, Any]], *, after_id: int, retain_history: bool,
                 media_root: str) -> tuple[list[Mapping[str, Any]], set[str]]:
    """``(candidates, held)`` under the writer: no admission commits while the held set is computed."""
    def collect(conn: Any) -> tuple[list[Mapping[str, Any]], set[str]]:
        held = _held_paths(conn, media_root)
        if retain_history:
            held |= _mentions(conn, holder, references, after_id)
        return [reference for reference in references if reference["path"] not in held], held
    return holder.write(collect)


def settled_media(conn: Any) -> list[list[Any]]:
    out = []
    for (encoded,) in conn.execute(_SETTLED_MEDIA):
        attachments, native = json.loads(encoded)
        out.append(list(attachments or ()) + list(native or ()))
    return out


def record_retired_media(conn: Any, references: Iterable[Mapping[str, Any]]) -> None:
    """Durable candidates keyed by the path's digest; the first write wins."""
    texts = [(reference, json.dumps(reference)) for reference in references]
    rows = [(hashlib.sha256(reference["path"].encode("utf-8", "surrogatepass")).hexdigest(), text,
             *receipt_typed(reference, text)) for reference, text in texts]
    if rows:
        conn.executemany(_RECORD_MEDIA, rows)


def retired_candidates(conn: Any, kind: str) -> list[tuple[str, Any]]:
    prefix = _CONTRACT_KEY[kind]
    return [(prefix + name, json.loads(value)) for name, value in conn.execute(_CANDIDATES[kind])]


def drop_retired_candidates(conn: Any, keys: Sequence[str]) -> None:
    rows = []
    for key in keys:
        for contract, receipt in _RECEIPT_KEY.items():
            if isinstance(key, str) and key.startswith(contract):
                rows.append((receipt + key[len(contract):],))
    if rows:
        conn.executemany(_DROP_CANDIDATE, rows)
