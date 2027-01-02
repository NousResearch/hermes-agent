"""The authority's shared transaction steps: the input checks, the epoch fence, the admission and session row reads,
the row projection, the steering transfer, the queued-replacement binding, the mutation receipt replay, the worker
assignment checks and the terminal tombstone reads.

These steps raise the contract's ``AuthorityRefusal`` with main's reason codes.
Repositories run every verb inside :func:`refused`, which turns the fence codes into the contract's typed refusals, and
the conversation bodies' refusals and the store's SQLite failures into the contract's error family.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any, Generator, Optional, get_args

from persistence.authority.admissions import SteerEvidence, SteerTransfers
from persistence.authority.vocabulary import ADMITTED_REQUEST_CONFLICT, STEERING, admission_fingerprint, retry_input
from persistence.core.canonical import canonical_json
from persistence.core.errors import AuthorityRefusal, FenceStale, ProofRejected, StaleFenceKind, UnknownExecution
from persistence.workers.vocabulary import admission_worker_execution_id
from session_rules.results import compact_result

from .._holder import StoreHolder
from ..conversation._errors import refusals
from ..conversation._store.terminal import (
    ADMISSION_PREFIX, IDENTITY_PREFIX, RESULT_PREFIX, WORKER_PREFIX, encode_result, identity_key, load_result,
    steer_evidence_key,
)

__all__ = [
    "ADMISSION_PREFIX",
    "IDENTITY_PREFIX",
    "REPLACEMENT_PREFIX",
    "RESULT_PREFIX",
    "STEERING",
    "WAIT_PREFIX",
    "WORKER_PREFIX",
    "check_replaced_input",
    "compact_result",
    "encode_result",
    "identity_key",
    "load_result",
    "refused",
    "replacement_binding",
    "replay_mutation_receipt",
    "retire_replaced_input",
    "retry_terminal_admission",
    "settle_steer_transfers",
    "terminal_admission",
    "terminal_api_admissions",
]


_FENCE_KINDS = {kind.value: kind for kind in StaleFenceKind}


def _typed(exc: AuthorityRefusal) -> AuthorityRefusal:
    """The contract subclass for a fence, unknown-execution or proof refusal, ``exc`` itself for any other code."""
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
def refused(holder: Optional[StoreHolder] = None, session_id: Optional[str] = None) -> Generator[None, None, None]:
    """Raise these steps' refusals as the contract's typed refusals, and the conversation bodies' refusals and SQLite
    failures as the contract's errors (``holder`` and ``session_id`` as the conversation family's ``refusals``)."""
    try:
        with refusals(holder, session_id):
            yield
    except AuthorityRefusal as exc:
        if type(exc) is not AuthorityRefusal:
            raise
        typed = _typed(exc)
        if typed is exc:
            raise
        raise typed from exc


def _text(value):
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise AuthorityRefusal('invalid_params')
    return value


# The contract package keeps the one copy.
_json = canonical_json


def _sqlite_text(text: str) -> str:
    """JSON text for a stored result or receipt, bindable by SQLite.

    SQLite binds TEXT strictly as UTF-8, so a lone UTF-16 surrogate (tool output decoded with
    ``surrogateescape``, a provider's split emoji) would fail the settlement write (#144413). A split
    surrogate pair is re-joined into its character and an unpaired surrogate becomes U+FFFD; the
    transcript store replaces both halves of a split pair instead. Text that encodes is returned as is."""
    if text.isascii():
        return text
    try:
        text.encode('utf-8')
    except UnicodeEncodeError:
        return text.encode('utf-16-le', 'surrogatepass').decode('utf-16-le', 'replace')
    return text


def _sqlite_payload_json(value: Mapping[str, Any]) -> str:
    """``canonical_json(value)``, bindable by SQLite: when the canonical text holds a surrogate, the same
    value is stored with every non-ASCII character escaped. ``json.loads`` of the stored row keeps a lone
    surrogate and returns a split pair as its character; admission digests are derived from that decoded
    value, so a pair and its character are one retry identity."""
    encoded = canonical_json(value)
    if encoded.isascii():
        return encoded
    try:
        encoded.encode('utf-8')
    except UnicodeEncodeError:
        return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return encoded


def _epoch(conn, epoch):
    row = conn.execute('SELECT epoch FROM runtime_epoch WHERE singleton=1').fetchone()
    if type(epoch) is not int or row is None or row[0] != epoch:
        raise AuthorityRefusal('stale_epoch')


def _session(conn, session_id):
    row = conn.execute('SELECT * FROM sessions WHERE id=?', (session_id,)).fetchone()
    if row is None:
        raise AuthorityRefusal('not_found')
    return row


def _admission(conn, admission_id):
    row = conn.execute('SELECT * FROM session_admissions WHERE admission_id=?', (admission_id,)).fetchone()
    if row is None:
        row = terminal_admission(conn, admission_id)
    if row is None:
        raise AuthorityRefusal('not_found')
    return row


def _execution_rows(conn, row):
    """Every live member of ``row``'s execution in FIFO order: the started or unknown rows on its target at its
    ``(owner_epoch, generation)``. A grouped claim starts its head and siblings at one generation, and every verb
    moves them together, so the shared generation is the durable group key. ``[row]`` for a row with no generation."""
    if row['generation'] is None:
        return [row]
    return conn.execute("SELECT * FROM session_admissions WHERE target_session_id=? AND status IN ('started','unknown') "
                        "AND owner_epoch IS ? AND generation=? ORDER BY seq",
                        (row['target_session_id'], row['owner_epoch'], row['generation'])).fetchall() or [row]


def _retire_admission_workers(conn, row, owner_epoch):
    """Retire the worker rows this admission's generation owns on BOTH the logical
    FIFO owner and its current physical transcript (reset/compression move the private
    worker assignment to the child while target_session_id stays the logical ID)."""
    lineage = json.loads(row['lineage_json'])
    targets = list({row['target_session_id'], lineage[-1] if lineage else row['target_session_id']})
    scope = f"session_id IN ({','.join('?' * len(targets))}) AND generation=? AND owner_epoch=?"
    # Settlement closes an execution that never wrote execution.finish: its read copies go too.
    from ..workers._runtime_workers import clear_detached_reservation, compact_terminal_receipts
    clear_detached_reservation(conn, admission_worker_execution_id(row['admission_id']))
    for (execution_id,) in conn.execute(f"SELECT execution_id FROM worker_executions WHERE {scope} "
                                        "AND status!='terminal'", (*targets, row['generation'], owner_epoch)).fetchall():
        compact_terminal_receipts(conn, execution_id)
    conn.execute(f"UPDATE worker_executions SET status='terminal' WHERE {scope}",
                 (*targets, row['generation'], owner_epoch))


def _row(row):
    if row is None:
        return None
    result = dict(row)
    result['payload'] = json.loads(result.pop('payload_json'))
    result.pop('payload_digest')
    result.pop('lineage_json')
    result.pop('retired_at', None)  # tombstone retention stamp, not admission state
    result.setdefault('started_at', None)  # a tombstone or an unmigrated store has none
    return result


_CANCEL_QUEUED = "UPDATE session_admissions SET status='terminal',outcome='cancelled' WHERE admission_id=?"


def _requeue_transfer(conn, *, admission_id: str, epoch: int, generation: int) -> bool:
    """A transfer still bound to the claim ``(epoch, generation)`` goes back to its FIFO place (``seq``)."""
    return conn.execute("UPDATE session_admissions SET status='queued',outcome=NULL,generation=NULL "
                        "WHERE admission_id=? AND status='terminal' AND outcome=? AND owner_epoch=? "
                        "AND generation=?", (admission_id, STEERING, epoch, generation)).rowcount == 1


def settle_steer_transfers(conn, *, epoch: int, generation: int, transfers: SteerTransfers | None, outcome: str) -> None:
    """In the receiving claim's terminal write: each admission bound to it settles ``steered`` only if
    its text reached the claim's agent (``transfers[id]``) and the claim completed; a delivered text
    under any other ending is ``interrupted`` (never replayed) and keeps its delivery evidence
    (``transfers[id]`` when it is a state, else ``unknown``) by admission id; an undelivered one is
    queued again."""
    for admission_id, delivered in (transfers or {}).items():
        if not delivered:
            _requeue_transfer(conn, admission_id=admission_id, epoch=epoch, generation=generation)
            continue
        settled = conn.execute("UPDATE session_admissions SET outcome=? WHERE admission_id=? AND status='terminal' "
                               "AND outcome=? AND owner_epoch=? AND generation=?",
                               ('steered' if outcome == 'completed' else 'interrupted', admission_id, STEERING, epoch,
                                generation)).rowcount
        if settled and outcome != 'completed':
            conn.execute('INSERT OR REPLACE INTO state_meta(key,value) VALUES(?,?)',
                         (steer_evidence_key(admission_id), json.dumps(steer_evidence_state(delivered))))


STEER_EVIDENCE_STATES = frozenset(get_args(SteerEvidence))


def steer_evidence_state(delivered) -> str:
    """A delivered transfer's evidence: the agent's per-ticket state, else ``unknown`` (a bare True)."""
    return delivered if delivered in STEER_EVIDENCE_STATES else 'unknown'


REPLACEMENT_PREFIX = 'gateway.queued_replacement.v1.'

#: A claim's recorded network wait (``AdmissionRepository.record_wait``), beside the queued replacement key.
WAIT_PREFIX = 'gateway.admission.wait.v1.'


def replacement_binding(principal_id: str, session_id: str, request_id: str) -> str:
    """The durable key binding a replacement's identity to the admission it retired."""
    return REPLACEMENT_PREFIX + admission_fingerprint(canonical_target=session_id,
                                                      payload={'principal': principal_id, 'request': request_id})


def retire_replaced_input(conn, admission_id: str, binding: str) -> None:
    """Inside the replacement's own admission write: the replaced row, still queued, is cancelled
    in the same transaction that admits its successor at the FIFO tail, which is bound to it."""
    row = _admission(conn, admission_id)
    if row['status'] != 'queued':
        raise AuthorityRefusal('admission_started')
    conn.execute(_CANCEL_QUEUED, (admission_id,))
    conn.execute('INSERT OR REPLACE INTO state_meta(key,value) VALUES(?,?)', (binding, json.dumps(admission_id)))


def check_replaced_input(conn, admission_id: str, binding: str) -> None:
    """The exact replay of a replacement answers only the request that retired ``admission_id``."""
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (binding,)).fetchone()
    if saved is None or json.loads(saved[0]) != admission_id:
        raise AuthorityRefusal('admission_conflict')


def replay_mutation_receipt(conn, key, digest):
    """The stored result of an exact retry, ``None`` when unseen; a different request refuses."""
    old = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
    if old is None:
        return None
    receipt = json.loads(old[0])
    if receipt['digest'] != digest:
        raise AuthorityRefusal('admission_conflict')
    return receipt['result']


def _worker_public(row):
    result = dict(row)
    result.pop('adoption_digest')
    return result


def _worker_assignment(conn, execution_id, session_id, generation):
    row = conn.execute('SELECT * FROM worker_executions WHERE execution_id=?', (execution_id,)).fetchone()
    if row is None:
        raise AuthorityRefusal('not_found')
    if row['session_id'] != session_id:
        raise AuthorityRefusal('permission_denied')
    if (type(generation) is not int or row['generation'] != generation
            or _session(conn, session_id)['runtime_generation'] != generation):
        raise AuthorityRefusal('stale_generation')
    return row


def _linked_worker_execution(conn, session_id, generation, owner_epoch, statuses):
    """The admissions of the one execution linked to the worker's session (target or lineage) at
    ``(owner_epoch, generation)``, in FIFO order; a grouped claim's members share one target. Rows
    of two targets are ``admission_conflict``."""
    placeholders = ','.join('?' for _ in statuses)
    # The partial index of open rows serves only a query that repeats its predicate.
    unsettled = '' if 'terminal' in statuses else "status!='terminal' AND "
    rows = conn.execute(f"""SELECT * FROM session_admissions
        WHERE {unsettled}generation=? AND owner_epoch=? AND status IN ({placeholders})
          AND (target_session_id=? OR EXISTS (
              SELECT 1 FROM json_each(session_admissions.lineage_json) WHERE value=?
          )) ORDER BY seq""",
        (generation, owner_epoch, *statuses, session_id, session_id)).fetchall()
    if len({row['target_session_id'] for row in rows}) > 1:
        raise AuthorityRefusal('admission_conflict')
    return rows


def _secret_digest(secret):
    _text(secret)
    return hashlib.sha256(secret.encode('utf-8')).hexdigest()


def terminal_api_admissions(conn, request_id):
    """Retired API admissions that carried *request_id*: a deleted session's tombstones, kept for
    the exact-retry horizon, still spend its Idempotency-Key for every other target."""
    rows = conn.execute(
        "SELECT value FROM state_meta WHERE key GLOB ? AND json_valid(value) "
        "AND json_extract(value, '$.principal_id')='api' AND json_extract(value, '$.request_id')=?",
        (ADMISSION_PREFIX + '*', request_id)).fetchall()
    admissions = []
    for (value,) in rows:
        try:
            row = json.loads(value)
        except ValueError:
            continue
        if isinstance(row, dict):
            admissions.append(row)
    return admissions


def terminal_admission(conn, admission_id):
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?',
                         (ADMISSION_PREFIX + admission_id,)).fetchone()
    if not saved:
        return None
    try:
        row = json.loads(saved[0])
    except ValueError as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    if not isinstance(row, dict):
        raise AuthorityRefusal('storage_unavailable')
    return row


def retry_terminal_admission(holder, *, epoch, principal_id, session_id, request_id, payload, intent='queue'):
    """None means a live target; a retired miss/conflict is a definitive refusal.

    This is a read-only identity lookup, not authorization to attach, restore a
    route, or write. HTTP authentication/grant checks must precede this query.
    """
    for value in (principal_id, session_id, request_id):
        _text(value)
    digest = admission_fingerprint(canonical_target=session_id,
        payload={'input': retry_input(json.loads(_sqlite_payload_json(payload))), 'intent': intent})
    with holder._read_ctx() as conn:
        _epoch(conn, epoch)
        from ..conversation._store.retirement import RETIRED_PREFIX
        if not conn.execute('SELECT 1 FROM state_meta WHERE key=?', (RETIRED_PREFIX + session_id,)).fetchone():
            return None
        saved = conn.execute('SELECT value FROM state_meta WHERE key=?',
                             (identity_key(principal_id, session_id, request_id),)).fetchone()
        if saved is None:
            raise AuthorityRefusal('not_found')
        try:
            admission_id = json.loads(saved[0])
        except (TypeError, ValueError) as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
        if not isinstance(admission_id, str):
            raise AuthorityRefusal('storage_unavailable')
        row = terminal_admission(conn, admission_id)
        if row is None or 'payload_digest' not in row:
            raise AuthorityRefusal('storage_unavailable')
        if row['payload_digest'] != digest:
            raise AuthorityRefusal('admission_conflict', **ADMITTED_REQUEST_CONFLICT)
        try:
            return _row(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
