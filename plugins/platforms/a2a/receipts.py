"""Negotiated local-job A2A result receipts. This is a journal, not a work queue.

Only the original SendMessage can claim a request. An interrupted claim without a
terminal is settled only after its owning process is proved gone. Neither lookup
nor a duplicate request may dispatch it again. A new job must carry its sender's
issue time and arrive inside the acceptance window, so a copy of an old request is
refused by its age. A finished entry is therefore deleted, in bounded batches, once
its text has expired and no copy of its request could still be accepted. An issue
time that is malformed, out of range or too far ahead is refused before the journal
is written.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from urllib.parse import urlsplit

from hermes_constants import get_hermes_home, mkdir_under_hermes_home
from . import protocol, receipt_owners

EXT = 'urn:hermes:a2a:result-receipt:v1'
WORKING = protocol.STATE_WORKING
FINAL = protocol.TERMINAL_STATES | {protocol.STATE_INPUT_REQUIRED}
ISSUED = EXT + ':issuedAt'  # sender's issue time (integer Unix seconds) beside the receipt reference
ERRORS = (ValueError, OSError, sqlite3.Error)
TRANSIENT = (OSError, sqlite3.Error)  # storage faults worth retrying; a ValueError is a verdict
RETENTION_SECONDS = 7 * 24 * 60 * 60
ACCEPT_SECONDS = 60 * 60  # a new receipt job must arrive within this long of its issue time
MAX_SKEW_SECONDS = 5 * 60  # extra age allowed for a sender clock that runs behind (part of the age limit)
MAX_AHEAD_SECONDS = 10 * 60  # a new job's issue time may be at most this far ahead of the receiver's clock
ISSUED_MIN, ISSUED_MAX = -2 ** 63, 2 ** 63 - 1  # SQLite INTEGER range; anything outside is no issue time
ROUTE_CAP = 4096  # live entries per direction and route: active, still recoverable, or still fencing
RECLAIM_BATCH = 64  # finished entries deleted per journal write; bounds each call's work
EXPIRED = 'resultTextExpired'
INTERRUPTED = 'Receiver interrupted; effects unknown. The job was not replayed; do not resend.'
BUSY = 'Conversation busy; this job was not executed.'
AHEAD = (f'Result receipt issue time is more than {MAX_AHEAD_SECONDS // 60} minutes ahead of this receiver\'s clock; '
         'check that both hosts keep their clocks synchronised. This job was not executed.')
INVALID = 'Result receipt carries no valid issue time; this job was not executed.'
STALE = ('Result receipt request is older than its acceptance window; check that both hosts keep their clocks '
         'synchronised. This job was not executed.')


class NotAccepted(ValueError):
    """A new job refused before any execution. The caller answers with a terminal REJECTED."""


class RouteFull(NotAccepted):
    pass


class ExpiredResult(ValueError):
    def __init__(self, state):
        super().__init__('Result text expired; do not resend.')
        self.state = state


def _now():
    return int(time.time())


def _horizon():
    """Longest span on this receiver's clock in which a copy of one request can still be accepted: from
    MAX_AHEAD_SECONDS before its issue time to ACCEPT_SECONDS + MAX_SKEW_SECONDS after it. Refusal fences and
    deletion are both derived from it, so widening either limit lengthens fences instead of shortening them."""
    return MAX_AHEAD_SECONDS + ACCEPT_SECONDS + MAX_SKEW_SECONDS


def _issue_problem(issued_at, now):
    """Why a new job's issue time is unacceptable, or None. Decided without touching the journal."""
    if type(issued_at) is not int or not ISSUED_MIN <= issued_at <= ISSUED_MAX:
        return INVALID
    if issued_at > now + MAX_AHEAD_SECONDS:
        return AHEAD
    if issued_at < now - ACCEPT_SECONDS - MAX_SKEW_SECONDS:
        return STALE
    return None


def _directory():
    return get_hermes_home() / 'a2a_conversations'


def _view(row):
    result = dict(row)
    deadline = result.get('expires_at') or 0
    result['expired'] = deadline < 0 or 0 < deadline <= _now()
    if result['expired']:
        result['text'] = ''
    return result


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def fingerprint(params):
    """Binding digest of a request. The issue time is checked against the window, not bound."""
    metadata = params.get('metadata') if isinstance(params, dict) else None
    if isinstance(metadata, dict) and ISSUED in metadata:
        params = {**params, 'metadata': {k: v for k, v in metadata.items() if k != ISSUED}}
    return digest(params)


def reference(request, context, message):
    if not all(isinstance(x, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,128}', x) for x in (request, context, message)):
        raise ValueError('invalid result reference')
    return {'requestId': request, 'contextId': context, 'messageId': message,
            'taskId': 'task-r-' + digest([request, context, message])[:32]}


def same_origin(base, endpoint):
    a, b = urlsplit(base), urlsplit(endpoint)
    return (a.scheme in ('http', 'https') and a.scheme == b.scheme and a.netloc == b.netloc and bool(a.hostname)
            and not any((a.username, a.password, a.query, a.fragment, b.username, b.password, b.query, b.fragment)))


@contextmanager
def database(*, create=False):
    path = _directory() / 'result-receipts.sqlite3'
    if not create and not path.exists():
        yield None
        return
    if create:
        mkdir_under_hermes_home(path.parent)
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
    if path.is_symlink() or not path.is_file():
        raise ValueError('unavailable result journal')
    with closing(sqlite3.connect(path.as_uri() + ('?mode=rw' if create else '?mode=ro'), uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        if create:
            # Overwrite purged text and deleted entries in the file instead of leaving them in free pages.
            db.execute('PRAGMA secure_delete=ON')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS receipts (side TEXT, request TEXT, context TEXT, message TEXT, '
                       'route TEXT, fingerprint TEXT, state TEXT, text TEXT, owner_slot INTEGER, incarnation TEXT, '
                       'expires_at INTEGER NOT NULL DEFAULT 0, issued_at INTEGER, PRIMARY KEY (side, request), '
                       'UNIQUE(side, route, context, message))')
            db.execute('CREATE INDEX IF NOT EXISTS receipt_route ON receipts(side,route)')
            db.execute('CREATE INDEX IF NOT EXISTS receipt_expiry ON receipts(expires_at) WHERE expires_at>0')
            db.execute("CREATE INDEX IF NOT EXISTS receipt_work ON receipts(owner_slot,incarnation) "
                       "WHERE side='in' AND state='TASK_STATE_WORKING'")
        yield db


def _purge_text(db):
    # A negative deadline is a permanent tombstone, even if the wall clock is set back; its magnitude
    # records when the text was cleared.
    now = _now()
    return db.execute("UPDATE receipts SET text='',expires_at=? WHERE expires_at>0 AND expires_at<=?", (-now, now)).rowcount


# Deletable: finished, text cleared at least one acceptance horizon ago, and issued (when known) longer ago
# than any copy could still be accepted. An entry without an issue time ages out on its text alone; a copy of
# its request carries no issue time and is refused.
_RECLAIMABLE = 'state != ? AND expires_at < 0 AND -expires_at <= ? AND (issued_at IS NULL OR issued_at < ?)'


def _reclaim_args():
    # Strictly older than one whole horizon, which always exceeds the age limit: a copy is then refused as stale.
    cutoff = _now() - _horizon()
    return (WORKING, cutoff, cutoff)


def _reclaim(db, side=None, route=None):
    scope, args = '', _reclaim_args()
    if side is not None:
        scope, args = ' AND side=? AND route=?', (*args, side, route)
    return db.execute(f'DELETE FROM receipts WHERE rowid IN (SELECT rowid FROM receipts WHERE {_RECLAIMABLE}{scope} '
                      'LIMIT ?)', (*args, RECLAIM_BATCH)).rowcount


def _live(db, side, route):
    return db.execute(f'SELECT count(*) FROM receipts WHERE side=? AND route=? AND NOT ({_RECLAIMABLE})',
                      (side, route, *_reclaim_args())).fetchone()[0]


def _owners(db):
    return list(db.execute("SELECT DISTINCT owner_slot,incarnation FROM receipts WHERE side='in' "
                           "AND state=? AND owner_slot IS NOT NULL", (WORKING,)))


def _settle(db, owners):
    for slot, incarnation in owners:
        if receipt_owners.departed(_directory(), slot, incarnation):
            db.execute("UPDATE receipts SET state=?,text=?,expires_at=? WHERE side='in' AND state=? "
                       "AND owner_slot=? AND incarnation=?",
                       (protocol.STATE_FAILED, INTERRUPTED, _now()+RETENTION_SECONDS, WORKING, slot, incarnation))


def maintain(*, recover=False):
    if not (_directory() / 'result-receipts.sqlite3').exists():
        return  # a plain peer need never create a receipt journal or any owner locks
    with database(create=True) as db:
        assert db is not None
        if recover:
            _settle(db, _owners(db))
        _purge_text(db)
        _reclaim(db)


def _recorded(keys):
    """Read-only: the recorded entry for this request, or None. Never creates or changes the journal."""
    with database() as db:
        row = db and db.execute('SELECT * FROM receipts WHERE side=? AND request=?', keys[:2]).fetchone()
    if not row:
        return None
    if tuple(row[k] for k in ('side', 'request', 'context', 'message', 'route', 'fingerprint')) != keys:
        raise ValueError('request already bound to another exchange')
    return _view(row)


def reserve(side, ref, route, fingerprint, *, issued_at=None, require_issued=False):
    keys = (side, ref['requestId'], ref['contextId'], ref['messageId'], json.dumps(route), fingerprint)
    if require_issued or issued_at is not None:
        problem = _issue_problem(issued_at, _now())
        if problem is not None:
            # Decided before any journal write: nothing is stored, charged, owned or dispatched, and the reply
            # does not repeat the stamp. A copy of a request already recorded still gets its recorded
            # disposition, because the stamp is not part of a request's binding.
            recorded = _recorded(keys)
            if recorded is not None:
                return False, recorded
            raise NotAccepted(problem)
    with database(create=True) as db:
        assert db is not None
        _purge_text(db)
        existing = db.execute('SELECT * FROM receipts WHERE side=? AND request=?', keys[:2]).fetchone()
        if existing is not None:
            if tuple(existing[k] for k in ('side','request','context','message','route','fingerprint')) != keys:
                raise ValueError('request already bound to another exchange')
            return False, _view(existing)
        now, refusal = _now(), None
        _reclaim(db, side, keys[4])
        if _live(db, side, keys[4]) >= ROUTE_CAP:
            raise RouteFull('Result journal at capacity; new job not submitted.')
        slot, incarnation = None, None
        if side == 'in':
            owners = _owners(db)
            slot, incarnation = receipt_owners.acquire(_directory(), {r[0] for r in owners})
            _settle(db, owners)
            if db.execute('SELECT 1 FROM receipts WHERE side=? AND route=? AND context=? AND state=?',
                          (side, keys[4], keys[2], WORKING)).fetchone() is not None:
                # The first accepted job owns its conversation until its terminal, including while its
                # gateway callback is still being scheduled. This job is refused now and never runs.
                refusal = BUSY
        if refusal is not None:
            # A refusal holds no result; it is kept only while a copy of this request could still arrive. Its
            # stamp is at most MAX_AHEAD_SECONDS ahead, so one horizon from now covers every acceptable copy.
            db.execute('INSERT INTO receipts(side,request,context,message,route,fingerprint,state,text,expires_at,issued_at) '
                       'VALUES (?,?,?,?,?,?,?,?,?,?)', (*keys, protocol.STATE_REJECTED, refusal,
                                                         now + _horizon(), issued_at))
            row = db.execute('SELECT * FROM receipts WHERE side=? AND request=?', keys[:2]).fetchone()
            return False, _view(row)
        db.execute('INSERT INTO receipts(side,request,context,message,route,fingerprint,state,text,owner_slot,incarnation,'
                   'issued_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)', (*keys, WORKING, '', slot, incarnation, issued_at))
        row = db.execute('SELECT * FROM receipts WHERE side=? AND request=?', keys[:2]).fetchone()
        return True, _view(row)


def already_claimed(context, message, route):
    with database() as db:
        return db is not None and db.execute(
            "SELECT 1 FROM receipts WHERE side='in' AND route=? AND context=? AND message=?",
            (json.dumps(route), context, message)).fetchone() is not None


def lookup(side, request, context):
    with database() as db:
        row = db and db.execute('SELECT * FROM receipts WHERE side=? AND request=? AND context=?',
                                (side, request, context)).fetchone()
        return _view(row) if row else None


def finish(side, ref, state, text, *, expired=False):
    if state not in FINAL or not isinstance(text, str) or (state == protocol.STATE_COMPLETED and not expired and not text.strip()) or (expired and text):
        raise ValueError('invalid terminal result')
    with database(create=True) as db:
        assert db is not None
        keys = (side, ref['requestId'], ref['contextId'], ref['messageId'])
        keep = _horizon() if state == protocol.STATE_REJECTED else RETENTION_SECONDS
        changed = db.execute('UPDATE receipts SET state=?,text=?,expires_at=? WHERE side=? AND request=? AND context=? AND message=? '
                             'AND state=?', (state, text, -_now() if expired else _now() + keep, *keys, WORKING)).rowcount == 1
        row = db.execute('SELECT state,text FROM receipts WHERE side=? AND request=? AND context=? AND message=?', keys).fetchone()
        if not row or tuple(row) != (state, text):
            raise ValueError('conflicting or missing terminal result')
        return changed


def task(ref, state, text, *, expired=False):
    if expired:
        if state not in FINAL:
            raise ValueError('expired result is not terminal')
        # A tombstone is not a completed answer with an empty or fabricated artifact.
        return {'id': ref['taskId'], 'contextId': ref['contextId'], 'status': {'state': state},
                'metadata': {EXT: ref, EXPIRED: True}}
    result = protocol.build_task(ref['taskId'], ref['contextId'], state, text)
    result['metadata'] = {EXT: ref}
    return result


def read_task(result, ref):
    if not (isinstance(result, dict) and result.get('metadata') in ({EXT: ref}, {EXT: ref, EXPIRED: True}) and result.get('id') == ref['taskId']
            and result.get('contextId') == ref['contextId'] and isinstance(result.get('status'), dict)):
        raise ValueError('unmatched result receipt')
    status = result['status']; state = status.get('state')
    if not isinstance(state, str) or state not in FINAL | {WORKING}:
        raise ValueError('invalid result state')
    if EXPIRED in result['metadata']:
        if (result['metadata'][EXPIRED] is not True or state not in FINAL or 'message' in status
                or result.get('artifacts')):
            raise ValueError('invalid result tombstone')
        raise ExpiredResult(state)
    message = status.get('message')
    if message is None:
        text = ''
    elif (isinstance(message, dict) and message.get('role') == protocol.ROLE_AGENT
          and message.get('contextId') == ref['contextId'] and isinstance(message.get('parts'), list)
          and len(message['parts']) == 1 and isinstance(message['parts'][0], dict)
          and isinstance(message['parts'][0].get('text'), str)):
        text = message['parts'][0]['text']
    else:
        raise ValueError('invalid result message')
    if state == protocol.STATE_COMPLETED:
        artifacts = result.get('artifacts')
        if not (isinstance(message, dict) and text.strip() and isinstance(artifacts, list) and len(artifacts) == 1 and isinstance(artifacts[0], dict)
                and artifacts[0].get('parts') == message['parts']):
            raise ValueError('invalid completed result')
    elif result.get('artifacts'):
        raise ValueError('unexpected result artifact')
    return state, text
