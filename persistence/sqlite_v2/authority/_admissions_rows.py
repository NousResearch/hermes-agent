"""Shared steps of the sqlite-v2 admission ledger: the ``turns`` row and its terminal tombstone, the record shapes, the
fences (epoch, per-session generation and revision on the ``turns`` lease row), the steering transfer, the worker
(``runs``) scope of a turn, the stored-result codec and the refusal translation.

An admission is one ``turns`` row: ``seq`` is its ``ordinal``, allocated store-wide when the turn is admitted, and the
settled result lives inline in ``result_text``. A session's execution generation and runtime revision are the
``generation`` and ``revision`` of its ``leases`` row for resource ``turn`` (upserted; the lease holder columns are the
coordination repository's). A retired session's admissions are ``turn_tombstone`` receipts (payload dropped, digest
kept), keyed ``turn_tombstone:<id>``.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import fields
from typing import Any, Generator, Iterable, Mapping, Optional, get_args, overload

from persistence.authority.admissions import AdmissionRecord, ClaimedAdmission, SteerEvidence, SteerTransfers
from persistence.authority.vocabulary import REPLY_SURFACES, admission_fingerprint, retry_input
from persistence.core.canonical import canonical_dumps, canonical_json
from persistence.core.errors import AuthorityRefusal, FenceStale, ProofRejected, StaleFenceKind, UnknownExecution
from persistence.workers.vocabulary import CHILD_SEPARATOR

from .. import sql_registry
from .._backend import translated
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._local import create_cells, receipt_target
from .._lineage import MAX_DEPTH
from ._shared import _STANDALONE_SOURCES, compression_relatives

__all__ = [
    "COLS",
    "IDENTITY",
    "QUEUE_HOLD_PREFIX",
    "RECORD_COLS",
    "STEER_EVIDENCE_PREFIX",
    "TOMBSTONE_PREFIX",
    "WAIT_PREFIX",
    "TurnRow",
    "admission",
    "admission_digest",
    "bump_revision",
    "check_epoch",
    "claimed_record",
    "digest_of",
    "drop_meta",
    "encode_result",
    "encoded_admission",
    "encoded_payload",
    "execution_rows",
    "fence_epoch",
    "get_meta",
    "ledger_sorted",
    "live",
    "load_result",
    "local_relatives",
    "lookup",
    "payload_text",
    "physical_target",
    "put_meta",
    "record",
    "record_lookup",
    "refused",
    "requeue_transfer",
    "require_session",
    "result_text",
    "retire_workers",
    "runtime_lineage",
    "settle_transfers",
    "settled_row",
    "sqlite_text",
    "sync_turn_clock",
    "text",
    "tombstone",
    "tombstone_row",
]

#: The ``turns`` columns every row read names, in :class:`TurnRow` order.
COLS = ("id, session_id, ordinal, principal_id, request_id, intent, status, outcome, owner_epoch, generation, "
        "payload_json, payload_digest, result_text, result_sha256, admitted_at, started_at")

#: :data:`COLS` for reads whose rows only become contract records (:func:`record`) or are ordered by
#: :func:`ledger_sorted`: the digest and the stored result, which no record carries, read as NULL.
RECORD_COLS = ("id, session_id, ordinal, principal_id, request_id, intent, status, outcome, owner_epoch, generation, "
               "payload_json, NULL, NULL, NULL, admitted_at, started_at")

#: The key prefix of a retired admission's tombstone receipt.
TOMBSTONE_PREFIX = "turn_tombstone:"

#: ``state_meta`` key prefixes (legacy's): a session's queue hold (a sorted JSON list of request ids), a claim's
#: recorded network wait, an interrupted transfer's delivery evidence.
QUEUE_HOLD_PREFIX = "gateway.queue_hold.v1."
WAIT_PREFIX = "gateway.admission.wait.v1."
STEER_EVIDENCE_PREFIX = "gateway.steer_evidence.v1."
_EVIDENCE_STATES = frozenset(get_args(SteerEvidence))

_EPOCH = sql_registry.declare("admissions.epoch", "hot write", "SELECT MAX(epoch) AS current FROM epochs")
_SESSION = sql_registry.declare("admissions.session", "hot write", "SELECT 1 FROM sessions WHERE id = ?1 LIMIT 1")
_ROW = sql_registry.declare("admissions.row", "hot read", f"SELECT {COLS} FROM turns WHERE id = ?1")
_RECORD_ROW = sql_registry.declare("admissions.row.record", "hot read", f"SELECT {RECORD_COLS} FROM turns WHERE id = ?1")
#: The live row at its exact (principal, target, request) identity.
IDENTITY = sql_registry.declare(
    "admissions.identity", "hot write",
    f"SELECT {COLS} FROM turns WHERE principal_id = ?1 AND session_id = ?2 AND request_id = ?3")
_TOMBSTONE = sql_registry.declare(
    "admissions.tombstone", "hot read",
    "SELECT principal_id, session_id, request_id, digest, result_json FROM receipts "
    "WHERE key = 'turn_tombstone:' || ?1 AND kind = 'turn_tombstone'")
_BUMP_REVISION = sql_registry.declare(
    "admissions.revision.bump", "hot write",
    """INSERT INTO leases(session_id, resource, generation, revision) VALUES (?1, 'turn', 0, 1)
ON CONFLICT(session_id, resource) DO UPDATE SET revision = revision + 1""")
_REQUEUE = sql_registry.declare(
    "admissions.transfer.requeue", "hot write",
    """UPDATE turns SET status = 'queued', outcome = NULL, generation = NULL, settled_at = NULL
WHERE id = ?1 AND status = 'terminal' AND outcome = 'steering' AND owner_epoch = ?2 AND generation = ?3""")
_SETTLE_TRANSFER = sql_registry.declare(
    "admissions.transfer.settle", "hot write",
    """UPDATE turns SET outcome = ?2
WHERE id = ?1 AND status = 'terminal' AND outcome = 'steering' AND owner_epoch = ?3 AND generation = ?4""")
_EXECUTION = sql_registry.declare(
    "admissions.execution", "hot write",
    f"""SELECT {COLS} FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status IN ('started', 'unknown')
  AND owner_epoch IS ?2 AND generation = ?3 ORDER BY ordinal""")
# The ledger's records beside its rows, in ``state_meta`` under legacy's keys: a session's queue hold, a claim's
# network wait, an interrupted transfer's delivery evidence.
_META_GET = sql_registry.declare("admissions.meta.get", "hot write", "SELECT value FROM state_meta WHERE key = ?1")
_META_PUT = sql_registry.declare(
    "admissions.meta.put", "hot write",
    "INSERT INTO state_meta(key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value")
_META_DROP = sql_registry.declare(
    "admissions.meta.drop", "hot write", "DELETE FROM state_meta WHERE key IN (SELECT value FROM json_each(?1))",
    reason="the named keys (a JSON array of an execution's members), each a state_meta primary-key seek",
    expect="state_meta")
_ORIGIN_CHAT = sql_registry.declare(
    "admissions.origin_chat", "hot read", "SELECT chat_id FROM session_origins WHERE session_id = ?1 LIMIT 1")
# A turn's workers run on its session and on that session's physical target (a local conversation's current
# transcript, named by its creation receipt); a worker a compression moved to the child keeps the turn that started it
# (``?5``). One statement for both: each arm of the OR is its own index range.
_RETIRE_RUNS = sql_registry.declare(
    "admissions.runs.retire", "hot write",
    """UPDATE runs SET status = 'terminal', ended_at = ?4, updated_at = ?4
WHERE (session_id IN (?1, (SELECT COALESCE(r.r_target, json_extract(r.r_lineage, '$[#-1]'))
                           FROM receipts r WHERE r.key = 'create:' || ?1 AND r.kind = 'create'))
       OR origin_turn_id = ?5)
  AND status IN ('registered', 'running', 'unknown') AND generation = ?2 AND owner_epoch = ?3
RETURNING id, session_id""",
    reason="the turn's session and its physical target (each a runs_session_status range) or the runs the turn "
           "started (the runs_origin_turn partial index), one multi-index OR",
    expect="MULTI-INDEX OR")
# A delegated child never outlives the execution that reserved it: every live descendant id (``<parent>/child:...``,
# a primary-key range) goes terminal with it.
_RETIRE_DESCENDANTS = sql_registry.declare(
    "admissions.runs.retire_descendants", "hot write",
    f"""UPDATE runs SET status = 'terminal', ended_at = ?2, updated_at = ?2
WHERE status != 'terminal' AND id IN (
    SELECT r.id FROM json_each(?1) j CROSS JOIN runs r
    WHERE r.id >= j.value || '{CHILD_SEPARATOR}' AND r.id < j.value || '{CHILD_SEPARATOR[:-1]};')
RETURNING session_id""",
    reason="the retired workers' ids (a JSON array, at most a turn's workers), each a runs primary-key range",
    expect="VIRTUAL TABLE INDEX")
_END_CHILD_SESSIONS = sql_registry.declare(
    "admissions.runs.end_child_sessions", "hot write",
    """UPDATE sessions SET ended_at = ?2, end_reason = 'agent_close'
WHERE id IN (SELECT value FROM json_each(?1)) AND ended_at IS NULL""",
    reason="the retired children's sessions (a JSON array), each a sessions primary-key seek",
    expect="VIRTUAL TABLE INDEX")
# The turn clock (main 6e15c2a9328), legacy's ``sync_turn_clock`` in one statement: the start of the earliest started
# turn on the session (``?2``), its local relatives (``?1``, a JSON array) and its compression ancestors, written on the
# open rows among the session, its local relatives and its compression continuations; a row is written only when its
# clock changes from or to one. The chain edges are those of ``authority.compression_relatives``, one direction each.
_SYNC_CLOCK = sql_registry.declare(
    "admissions.turn_clock.sync", "hot write",
    f"""WITH RECURSIVE up(id, depth) AS (
    SELECT ?2, 0
    UNION
    SELECT l.from_session_id, up.depth + 1 FROM up
      CROSS JOIN links l ON l.session_id = up.id
      CROSS JOIN sessions c ON c.id = l.session_id
      CROSS JOIN sessions p ON p.id = l.from_session_id
    WHERE l.kind = 'continuation' AND p.end_reason = 'compression' AND c.created_via NOT IN {_STANDALONE_SOURCES}
      AND up.depth < {MAX_DEPTH}),
down(id, depth) AS (
    SELECT ?2, 0
    UNION
    SELECT l.session_id, down.depth + 1 FROM down
      CROSS JOIN sessions p ON p.id = down.id
      CROSS JOIN links l ON l.from_session_id = p.id AND l.kind = 'continuation'
      CROSS JOIN sessions c ON c.id = l.session_id
    WHERE p.end_reason = 'compression' AND c.created_via NOT IN {_STANDALONE_SOURCES} AND down.depth < {MAX_DEPTH}),
claim(started_at) AS (
    SELECT MIN(t.started_at) FROM (SELECT j.value AS id FROM json_each(?1) j UNION SELECT id FROM up) k
    CROSS JOIN turns t INDEXED BY p1_turns_live_cover
    WHERE t.session_id = k.id AND t.status != 'terminal' AND t.status = 'started')
INSERT INTO session_runtime(session_id, turn_started_at, updated_at)
SELECT s.id, c.started_at, ?3 FROM claim c
CROSS JOIN (SELECT j.value AS id FROM json_each(?1) j UNION SELECT id FROM down) w
CROSS JOIN sessions s ON s.id = w.id
WHERE s.ended_at IS NULL AND (c.started_at IS NOT NULL OR EXISTS (
    SELECT 1 FROM session_runtime r WHERE r.session_id = s.id AND r.turn_started_at IS NOT NULL))
ON CONFLICT(session_id) DO UPDATE SET turn_started_at = excluded.turn_started_at, updated_at = excluded.updated_at""",
    reason="the session's compression chain each way (at most MAX_DEPTH hops, each a links seek) and its few local "
           "relatives (a JSON array): their live turns by the p1_turns_live_cover partial index, their rows by "
           "primary key",
    expect="p1_turns_live_cover (session_id=?)")


class TurnRow(dict):
    """One ``turns`` row (or a tombstone read as one) keyed by the :data:`COLS` names; ``payload`` decoded."""

    @classmethod
    def of(cls, values: Iterable[Any]) -> TurnRow:
        row = cls(zip(_NAMES, values))
        row["payload"] = json.loads(row["payload_json"])
        return row


_NAMES = tuple(name.strip() for name in COLS.split(","))


@overload
def record(row: Mapping[str, Any]) -> AdmissionRecord: ...


@overload
def record(row: None) -> None: ...


@overload
def record(row: Optional[Mapping[str, Any]]) -> Optional[AdmissionRecord]: ...


def record(row: Optional[Mapping[str, Any]]) -> Optional[AdmissionRecord]:
    """The contract record of ``row`` (``seq`` is the ordinal, the target its session)."""
    if row is None:
        return None
    return AdmissionRecord(seq=row["ordinal"], admission_id=row["id"], request_id=row["request_id"],
                           principal_id=row["principal_id"], target_session_id=row["session_id"],
                           payload=row["payload"], intent=row["intent"], status=row["status"], outcome=row["outcome"],
                           owner_epoch=row["owner_epoch"], generation=row["generation"], started_at=row["started_at"])


def claimed_record(row: Mapping[str, Any], mark: int, queued_owner_epoch: Optional[int],
                   batch: Iterable[ClaimedAdmission] = ()) -> ClaimedAdmission:
    base = record(row)
    return ClaimedAdmission(**{f.name: getattr(base, f.name) for f in fields(AdmissionRecord)},
                            transcript_mark=int(mark), queued_owner_epoch=queued_owner_epoch, batch=tuple(batch))


# ------------------------------------------------------------------ refusals

_FENCE_KINDS = {kind.value: kind for kind in StaleFenceKind}


def _typed(exc: AuthorityRefusal) -> AuthorityRefusal:
    if exc.reason in _FENCE_KINDS:
        typed: AuthorityRefusal = FenceStale(_FENCE_KINDS[exc.reason], "authority", "")
    elif exc.reason == "unknown_execution":
        typed = UnknownExecution("authority", "")
    elif exc.reason == "permission_denied":
        typed = ProofRejected("authority", "")
    else:
        return exc
    typed.field, typed.detail = exc.field, exc.detail
    return typed


@contextmanager
def refused() -> Generator[None, None, None]:
    """The store's failures as the contract's errors; a plain fence, unknown-execution or proof refusal as its typed
    contract subclass."""
    try:
        with translated():
            yield
    except AuthorityRefusal as exc:
        if type(exc) is not AuthorityRefusal:
            raise
        typed = _typed(exc)
        if typed is exc:
            raise
        raise typed from exc


# ------------------------------------------------------------------ inputs and encodings

def text(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise AuthorityRefusal("invalid_params")
    return value


def sqlite_text(value: str) -> str:
    """``value`` bindable as SQLite TEXT: a split surrogate pair re-joined, a lone surrogate replaced."""
    if value.isascii():
        return value
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return value


def encoded_payload(value: Any) -> tuple[str, bool]:
    """``(payload_text(value), canonical)``: ``canonical`` is False when a surrogate forced the ASCII-escaped form."""
    try:
        encoded = canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise AuthorityRefusal("invalid_params") from exc
    if encoded.isascii():
        return encoded, True
    try:
        encoded.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False), False
    return encoded, True


def payload_text(value: Any) -> str:
    """``canonical_json(value)``, bindable by SQLite: with a surrogate in it, every non-ASCII character escaped."""
    return encoded_payload(value)[0]


def result_text(value: Any) -> str:
    """``canonical_json(value)`` as SQLite TEXT: a split surrogate pair re-joined, a lone one replaced."""
    try:
        return sqlite_text(canonical_json(value))
    except (TypeError, ValueError) as exc:
        raise AuthorityRefusal("invalid_params") from exc


def digest_of(session_id: str, stored_payload: str, intent: str) -> str:
    """The admission digest: the target, the stored payload without the owner's client stamp, and the intent."""
    return admission_fingerprint(canonical_target=session_id,
                                 payload={"input": retry_input(json.loads(stored_payload)), "intent": intent})


def _str_keyed(value: Any) -> bool:
    """Whether every object key inside ``value`` is a ``str`` (an encoded payload decodes back to an equal encoding)."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                if type(key) is not str:
                    return False
                if isinstance(child, (dict, list, tuple)):
                    stack.append(child)
        elif isinstance(item, (list, tuple)):
            stack.extend(child for child in item if isinstance(child, (dict, list, tuple)))
    return True


def admission_digest(session_id: str, payload: Any, stored: str, canonical: bool, intent: str) -> str:
    """:func:`digest_of` ``(session_id, stored, intent)`` for ``stored = payload_text(payload)`` without decoding
    ``stored`` again. When ``stored`` is the canonical encoding of a payload whose keys are all strings, decoding and
    re-encoding it gives ``stored`` back, so the fingerprint's text is spliced around it. A payload naming
    ``surface_v1`` (whose client stamp :func:`retry_input` drops) or any other payload takes :func:`digest_of`: the
    fingerprint is always ``stored``'s, never the caller's object's."""
    if not canonical or '"surface_v1":' in stored or not _str_keyed(payload):
        return digest_of(session_id, stored, intent)
    # admission_fingerprint's text: {"payload": {"input": <stored>, "intent": ...}, "target": ...}, keys sorted.
    text = ('{"payload":{"input":' + stored + ',"intent":' + canonical_dumps(intent) + '},"target":'
            + canonical_dumps(session_id) + "}")
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()



def _member_texts(value: Mapping[str, Any], skip: Optional[str] = None) -> list[tuple[str, str, str]]:
    """``value``'s members but ``skip``, each as ``(key, the key's text, the value's canonical text)``."""
    return [(key, canonical_dumps(key), canonical_dumps(member)) for key, member in value.items() if key != skip]


def _object_text(members: Iterable[tuple[str, str, str]]) -> str:
    """The canonical text of an object of ``members``: sorted by key, as ``json.dumps(sort_keys=True)`` sorts."""
    return "{" + ",".join(key + ":" + member for _key, key, member in sorted(members, key=lambda m: m[0])) + "}"


def encoded_admission(session_id: str, payload: Any, intent: str) -> tuple[str, bool, str]:
    """``(stored, canonical, digest)``: :func:`encoded_payload` of ``payload`` and :func:`admission_digest` of it,
    with no decode. A canonical payload whose keys are all strings is encoded member by member from one read of its
    items: the stored text and its retry form (a top-level ``surface_v1`` object's ``client`` stamp left out, and
    ``surface_v1`` too when nothing else is left in it) are joined from the same member texts, so the digest is the
    stored text's whatever the caller's mapping holds by then. Any other payload (a surrogate forces the escaped form,
    or a key is not a string) has a stored value unlike the caller's object and takes :func:`admission_digest`."""
    if isinstance(payload, dict) and _str_keyed(payload):
        items = list(payload.items())
        surface = next((value for key, value in items if key == "surface_v1"), None)
        try:
            top = [(key, canonical_dumps(key), canonical_dumps(value)) for key, value in items
                   if key != "surface_v1" or not isinstance(surface, dict)]
            stamp = _member_texts(surface) if isinstance(surface, dict) else []
        except (TypeError, ValueError) as exc:
            raise AuthorityRefusal("invalid_params") from exc
        key = canonical_dumps("surface_v1")
        whole = [*top, ("surface_v1", key, _object_text(stamp))] if isinstance(surface, dict) else top
        stored = _object_text(whole)
        if stored.isascii() or _utf8(stored):
            rest = [member for member in stamp if member[0] != "client"      # what retry_input leaves out
                    and not (member[0] == "surface" and isinstance(surface, dict)
                             and surface.get("surface") in REPLY_SURFACES)]
            if len(rest) == len(stamp):
                retry = stored
            else:
                retry = _object_text([*top, ("surface_v1", key, _object_text(rest))] if rest else top)
            return stored, True, _spliced_digest(session_id, retry, intent)
    stored, canonical = encoded_payload(payload)
    return stored, canonical, admission_digest(session_id, payload, stored, canonical, intent)


def _utf8(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _spliced_digest(session_id: str, body: str, intent: str) -> str:
    """admission_fingerprint of ``{"input": <body's value>, "intent": intent}`` at ``session_id``, ``body`` the
    canonical text of the input."""
    text = ('{"payload":{"input":' + body + ',"intent":' + canonical_dumps(intent) + '},"target":'
            + canonical_dumps(session_id) + "}")
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


_STORED = "_stored"


def encode_result(result: Any) -> Any:
    """The stored result keeps the reply once: the closing assistant message's content becomes null with a
    ``reply_ref``; a result already carrying ``_stored`` is stored whole with that value escaped."""
    if not isinstance(result, dict):
        return result
    if _STORED in result:
        return {**result, _STORED: {"v": 1, "raw": result[_STORED]}}
    value = result.get("result")
    if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
        return result
    reply, messages = value.get("final_response"), list(value["messages"])
    last = next((i for i in range(len(messages) - 1, -1, -1)
                 if isinstance(messages[i], dict) and messages[i].get("role") == "assistant"), None)
    if not (isinstance(reply, str) and reply and last is not None and messages[last].get("content") == reply):
        return result
    messages[last] = {**messages[last], "content": None}
    return {**result, "result": {**value, "messages": messages}, _STORED: {"v": 1, "reply_ref": last}}


def load_result(stored: str) -> Any:
    """Decode a stored result; only :func:`encode_result`'s exact envelope is decoded."""
    result = json.loads(stored)
    if not isinstance(result, dict) or not isinstance(envelope := result.get(_STORED), dict):
        return result
    if envelope.keys() == {"v", "raw"} and type(envelope["v"]) is int and envelope["v"] == 1:
        result[_STORED] = envelope["raw"]
        return result
    value, ref = result.get("result"), envelope.get("reply_ref")
    messages = value.get("messages") if isinstance(value, dict) else None
    if not (envelope.keys() == {"v", "reply_ref"} and type(envelope["v"]) is int and envelope["v"] == 1
            and type(ref) is int and isinstance(messages, list) and 0 <= ref < len(messages)
            and isinstance(value.get("final_response"), str) and isinstance(messages[ref], dict)
            and messages[ref].get("role") == "assistant" and messages[ref].get("content", 0) is None):
        return result
    messages[ref] = {k: value["final_response"] if k == "content" else v for k, v in messages[ref].items()}
    del result[_STORED]
    return result


# ------------------------------------------------------------------ fences and rows

def fence_epoch(epoch: Any, current: Any) -> None:
    """``stale_epoch`` unless ``epoch`` is ``current``, the newest epoch the caller read."""
    if type(epoch) is not int or current is None or current != epoch:
        raise AuthorityRefusal("stale_epoch")


def check_epoch(conn: Any, epoch: Any) -> None:
    """Read the newest epoch and :func:`fence_epoch` against it."""
    fence_epoch(epoch, conn.execute(_EPOCH).fetchone()[0])


def require_session(conn: Any, session_id: str) -> None:
    if conn.execute(_SESSION, (session_id,)).fetchone() is None:
        raise AuthorityRefusal("not_found")


def tombstone(conn: Any, admission_id: str) -> Optional[TurnRow]:
    """A retired admission's tombstone read as a row: its payload dropped, its owner and generation when it kept
    them."""
    found = conn.execute(_TOMBSTONE, (admission_id,)).fetchone()
    return None if found is None else tombstone_row(admission_id, *found)


def tombstone_row(admission_id: str, principal_id: Any, session_id: Any, request_id: Any, digest: Any,
                  result_json: Any) -> TurnRow:
    try:
        stored = json.loads(result_json) if result_json else {}
    except ValueError:
        stored = {}
    stored = stored if isinstance(stored, dict) else {}
    owner_epoch, generation = (value if type(value) is int else None
                               for value in (stored.get("owner_epoch"), stored.get("generation")))
    row = TurnRow(id=admission_id, session_id=session_id, ordinal=stored.get("ordinal") or 0,
                  principal_id=principal_id, request_id=request_id, intent=stored.get("intent") or "queue",
                  status=stored.get("status") or "terminal", outcome=stored.get("outcome"), owner_epoch=owner_epoch,
                  generation=generation, payload_json="{}", payload_digest=digest, result_text=stored.get("result_text"),
                  result_sha256=stored.get("result_sha256"), admitted_at=stored.get("admitted_at") or 0.0,
                  started_at=None)
    row["payload"] = {}
    return row


def live(conn: Any, admission_id: Any) -> Optional[TurnRow]:
    """The ``turns`` row of ``admission_id``, None when the ledger holds none."""
    if not isinstance(admission_id, str):
        return None
    found = conn.execute(_ROW, (admission_id,)).fetchone()
    return None if found is None else TurnRow.of(found)


def lookup(conn: Any, admission_id: Any) -> Optional[TurnRow]:
    """The live row, else its tombstone, else None."""
    row = live(conn, admission_id)
    if row is None and isinstance(admission_id, str):
        row = tombstone(conn, admission_id)
    return row


def record_lookup(conn: Any, admission_id: Any) -> Optional[TurnRow]:
    """:func:`lookup` for a read that only becomes a contract record: the live row's :data:`RECORD_COLS` (the digest and
    the stored result, which no record carries, unread)."""
    if not isinstance(admission_id, str):
        return None
    found = conn.execute(_RECORD_ROW, (admission_id,)).fetchone()
    return TurnRow.of(found) if found is not None else tombstone(conn, admission_id)


def admission(conn: Any, admission_id: Any) -> TurnRow:
    """The live row, else its tombstone; ``not_found`` for neither."""
    row = lookup(conn, admission_id)
    if row is None:
        raise AuthorityRefusal("not_found")
    return row


def ledger_sorted(rows: Iterable[Mapping[str, Any]]) -> list:
    """``rows`` in ``seq`` order: each session's rows by ordinal, the sessions interleaved by the admission time of
    their next row."""
    queues: dict[str, deque] = {}
    for row in sorted(rows, key=lambda r: (r["ordinal"], r["id"])):
        queues.setdefault(row["session_id"], deque()).append(row)
    # One heap entry per session keyed by its head row (ids are unique, so no two keys tie past the id).
    heads = [((queue[0]["admitted_at"] or 0.0, queue[0]["id"]), sid) for sid, queue in queues.items()]
    heapq.heapify(heads)
    out = []
    while heads:
        _key, sid = heapq.heappop(heads)
        queue = queues[sid]
        out.append(queue.popleft())
        if queue:
            heapq.heappush(heads, ((queue[0]["admitted_at"] or 0.0, queue[0]["id"]), sid))
    return out


def settled_row(row: TurnRow, returned: Iterable[Any], inline: Optional[str], sha: Optional[str]) -> TurnRow:
    """``row`` as ``admissions.settle.terminal`` left it: the ``(status, outcome)`` it returned, the stored result
    columns as its COALESCEs wrote them; the decoded payload is ``row``'s own."""
    status, outcome = returned
    settled = TurnRow(row)
    settled.update(status=status, outcome=outcome,
                   result_text=row["result_text"] if inline is None else inline,
                   result_sha256=row["result_sha256"] if sha is None else sha)
    return settled


def execution_rows(conn: Any, row: TurnRow) -> list[TurnRow]:
    """Every live member of ``row``'s execution in FIFO order: the started or unknown rows on its session at its
    ``(owner_epoch, generation)`` (a grouped claim starts its head and siblings at one generation, the durable group
    key). ``[row]`` for a row with no generation."""
    if row["generation"] is None:
        return [row]
    found = conn.execute(_EXECUTION, (row["session_id"], row["owner_epoch"], row["generation"])).fetchall()
    return [TurnRow.of(values) for values in found] or [row]


def bump_revision(conn: Any, session_id: str) -> None:
    conn.execute(_BUMP_REVISION, (session_id,))


def requeue_transfer(conn: Any, admission_id: str, epoch: int, generation: int) -> bool:
    """A transfer still bound to the claim ``(epoch, generation)`` goes back to its FIFO place (its ordinal)."""
    return conn.execute(_REQUEUE, (admission_id, epoch, generation)).rowcount == 1


def settle_transfers(conn: Any, *, epoch: int, generation: int, transfers: Optional[SteerTransfers],
                     outcome: str) -> None:
    """Each transfer bound to the claim settles ``steered`` only when delivered and the claim completed; a delivered
    one under any other ending is ``interrupted`` and keeps its delivery evidence (``transfers[id]`` when it is a
    state, else ``unknown``) by admission id; an undelivered one is queued again."""
    for admission_id, delivered in (transfers or {}).items():
        if not delivered:
            requeue_transfer(conn, admission_id, epoch, generation)
            continue
        settled = conn.execute(_SETTLE_TRANSFER, (admission_id, "steered" if outcome == "completed" else "interrupted",
                                                  epoch, generation)).rowcount
        if settled and outcome != "completed":
            state = delivered if delivered in _EVIDENCE_STATES else "unknown"
            put_meta(conn, STEER_EVIDENCE_PREFIX + admission_id, json.dumps(state))


# ------------------------------------------------------------------ the ledger's state_meta records

def get_meta(conn: Any, key: str) -> Optional[str]:
    row = conn.execute(_META_GET, (key,)).fetchone()
    return None if row is None else row[0]


def put_meta(conn: Any, key: str, value: str) -> None:
    conn.execute(_META_PUT, (key, value))


def drop_meta(conn: Any, keys: Iterable[str]) -> int:
    """Delete ``keys`` in one statement; how many were stored."""
    return conn.execute(_META_DROP, (json.dumps(list(keys)),)).rowcount


# ------------------------------------------------------------------ the sessions a turn's workers run on

def physical_target(conn: Any, session_id: str) -> str:
    """A local conversation's current transcript (its creation receipt's target), else ``session_id`` itself."""
    cells = create_cells(conn, session_id)
    return session_id if cells is None else receipt_target(cells, session_id)


def runtime_lineage(conn: Any, session_id: str) -> set[str]:
    """The sessions a turn on ``session_id`` may run workers on: its :func:`local_relatives` and every compression
    relative of those."""
    return compression_relatives(conn, local_relatives(conn, session_id))


def local_relatives(conn: Any, session_id: str) -> set[str]:
    """The session, its physical target, and its local owner (and the owner's target) when the owner's receipt
    lineage names it."""
    targets = {session_id, physical_target(conn, session_id)}
    row = conn.execute(_ORIGIN_CHAT, (session_id,)).fetchone()
    owner = row[0] if row else None
    if owner and owner != session_id:
        cells = create_cells(conn, owner)
        # A receipt without a lineage list names the owner alone, never ``session_id``.
        if cells is not None and cells.lineage is not None and session_id in cells.lineage:
            targets |= {owner, receipt_target(cells, owner)}
    return targets


def sync_turn_clock(conn: Any, session_id: str, local: Optional[set[str]] = None) -> None:
    """In every write that moves a turn of ``session_id`` into or out of ``started``: the open rows of its conversation
    (the session, its local relatives and its compression continuations) read the start of the earliest turn started
    on the session, its local relatives or its compression ancestors, or no clock when none is running there.
    ``local`` is the session's :func:`local_relatives` when the caller already read them."""
    ids = local_relatives(conn, session_id) if local is None else local
    conn.execute(_SYNC_CLOCK, (json.dumps(sorted(ids)), session_id, time.time()))


def retire_workers(conn: Any, row: Mapping[str, Any], owner_epoch: Any, detached: bool = True) -> None:
    """The workers the row's generation owns (at ``owner_epoch``) go terminal: those on its session and that
    session's physical target, and those the turn started wherever a compression moved them. The admission's
    detached-worker declaration and hold go first, unless ``detached`` is False (the caller read that it has none)."""
    if detached:
        from ..workers._core import ADMISSION_WORKER_PREFIX
        # ``executions`` is still the stub here; the function lands with the worker repositories, before any caller.
        from ..workers.executions import clear_detached_reservation  # ty: ignore[missing-module-member]
        clear_detached_reservation(conn, ADMISSION_WORKER_PREFIX + row["id"])
    if row["generation"] is None or owner_epoch is None:
        return
    now = time.time()
    retired = conn.execute(_RETIRE_RUNS, (row["session_id"], row["generation"], owner_epoch, now, row["id"])).fetchall()
    if not retired:
        return
    ended = {sid for run_id, sid in retired if sid and CHILD_SEPARATOR in run_id}
    ids = json.dumps(sorted({run_id for run_id, _sid in retired}))
    ended |= {sid for (sid,) in conn.execute(_RETIRE_DESCENDANTS, (ids, now)).fetchall() if sid}
    if ended:
        conn.execute(_END_CHILD_SESSIONS, (json.dumps(sorted(ended)), now))
        bump_session_projection_revision(conn)
