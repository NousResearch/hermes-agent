"""Durable records of the prompts a session owner opened for a person: approvals and clarify questions.

``PendingControls`` (``gateway/session_pending_controls.py``) keeps the live prompt and its native
waiter in memory; this ledger is the durable copy. It keeps one ``state_meta`` value per session (key
``gateway.prompts.v1.<session_id>``) listing the prompts that session's owners opened: ``kind``,
``prompt_id``, ``execution_generation``, the asking owner's epoch, ``choices``, ``created_at`` and
``deadline_at``. No answer value is stored: an answered record keeps only how the answer was
delivered (``live`` to the waiter, or ``restored`` as queued input) and, when restored, who gave it
and whether they skipped it.

- An answer is accepted once. An answer naming another execution generation is ``stale_generation``.
  An answer after ``deadline_at`` is refused (``stale_generation``, ``field='deadline_at'``). Only
  :func:`renew` moves a deadline: a live clarify wait that started over because someone is filling in
  its card.
- An approval never outlives the owner that asked. Answering an approval opened under an earlier epoch
  is ``stale_epoch`` and invalidates it; :func:`reconcile_at_boot` invalidates the rest.
- A clarify question from an earlier epoch can be restored while the turn that asked is still an
  unresolved ``unknown`` admission and its deadline has not passed (:func:`restorable`): the same
  choices, with the time that remains. Resolving that turn retires the question.

Updates over an existing value are compare-and-set (``StateMetaRepository.replace``), so a writer that
read an older value loses and retries; the first write of a session's key is a plain upsert. Ledger
writes carry no epoch fence: the module lock serializes this process's writers, and one gateway owns a
profile's store at a time.
"""
from __future__ import annotations

import json
import threading

from persistence.core.errors import AuthorityRefusal, FenceStale, StaleFenceKind

KEY_PREFIX = 'gateway.prompts.v1.'
OPEN, ANSWERED, SETTLED, EXPIRED, INVALIDATED = 'open', 'answered', 'settled', 'expired', 'invalidated'
LIVE, RESTORED = 'live', 'restored'
# Settled records kept for duplicate rejection; open records are never evicted.
RETAINED_SETTLED = 16
_CAS_ATTEMPTS = 8
_lock = threading.Lock()


def _key(session_id: str) -> str:
    if not isinstance(session_id, str) or not session_id:
        raise ValueError('session_id')
    return KEY_PREFIX + session_id


def _decode(raw):
    try:
        records = json.loads(raw) if raw else []
    except (TypeError, ValueError):
        return []
    return [r for r in records if isinstance(r, dict) and isinstance(r.get('prompt_id'), str)] \
        if isinstance(records, list) else []


def _bounded(records):
    settled = [r for r in records if r.get('state') != OPEN]
    drop = {id(r) for r in settled[:max(0, len(settled) - RETAINED_SETTLED)]}
    return [r for r in records if id(r) not in drop]


def _find(records, prompt_id):
    return next((r for r in records if r['prompt_id'] == prompt_id), None)


def _update(state_meta, session_id, change):
    """Apply ``change(records) -> (records | None, result)`` as one compare-and-set; None writes nothing."""
    key = _key(session_id)
    with _lock:
        for _ in range(_CAS_ATTEMPTS):
            raw = state_meta.get(key)
            records, result = change(_decode(raw))
            if records is None:
                return result
            value = json.dumps(_bounded(records), separators=(',', ':'), sort_keys=True)
            if raw is None:
                state_meta.set(key, value)
                return result
            if state_meta.replace(key, raw, value):
                return result
    raise AuthorityRefusal('storage_unavailable', field='prompt_ledger', detail='the prompt record kept changing')


def record_open(state_meta, *, session_id, kind, prompt_id, generation, epoch, choices, created_at,
                deadline_at=None, question=None, multi_select=None) -> bool:
    """Record a prompt the owner just opened. A prompt id already recorded (answered first, or a repeat)
    keeps its record: False, nothing written."""
    record = {'kind': kind, 'prompt_id': prompt_id, 'session_id': session_id,
              'execution_generation': generation, 'owner_epoch': epoch, 'choices': list(choices or ()),
              'created_at': created_at, 'deadline_at': deadline_at, 'state': OPEN}
    extra = {'question': question, 'multi_select': multi_select}
    record.update({k: v for k, v in extra.items() if v is not None})

    def change(records):
        if _find(records, prompt_id) is not None:
            return None, False
        return [*records, record], True
    return _update(state_meta, session_id, change)


def _tombstone(session_id, prompt_id, state):
    return {'prompt_id': prompt_id, 'session_id': session_id, 'state': state}


def settle(state_meta, session_id, prompt_id, *, state=SETTLED) -> bool:
    """An open prompt's wait ended without an answer through this ledger (a native tap, a timeout, a
    withdrawal). True when an open record changed. An unknown id is recorded settled, so a late
    :func:`record_open` cannot reopen it."""
    def change(records):
        found = _find(records, prompt_id)
        if found is None:
            return [*records, _tombstone(session_id, prompt_id, state)], False
        if found['state'] != OPEN:
            return None, False
        found['state'] = state
        return records, True
    return _update(state_meta, session_id, change)


def renew(state_meta, session_id, prompt_id, *, deadline_at) -> None:
    """The live wait for an open clarify question now ends at *deadline_at*."""
    def change(records):
        found = _find(records, prompt_id)
        if found is None or found['state'] != OPEN or found.get('deadline_at') is None:
            return None, None
        found['deadline_at'] = max(found['deadline_at'], deadline_at)
        return records, None
    _update(state_meta, session_id, change)


def _late(found, now):
    return found.get('deadline_at') is not None and now >= found['deadline_at']


def _check_answer(found, *, kind, generation, epoch, now):
    """The refusal an answer to *found* gets, or the state it moves the record to (None: no write)."""
    if found.get('kind') not in (None, kind):
        raise AuthorityRefusal('invalid_params', field='kind')
    if found.get('execution_generation') not in (None, generation):
        raise AuthorityRefusal('stale_generation', field='execution_generation')
    if found['state'] == INVALIDATED or (
            kind == 'approval' and found['state'] == OPEN and found.get('owner_epoch') != epoch):
        return INVALIDATED  # an approval never outlives the owner that asked: refused stale_epoch
    if found['state'] == EXPIRED or (found['state'] == OPEN and _late(found, now)):
        return EXPIRED
    if found['state'] != OPEN:
        if found['state'] == SETTLED and found.get('owner_epoch') not in (None, epoch):
            raise AuthorityRefusal('stale_generation', field='prompt_id')
        return None
    return ANSWERED


def _raise_refusal(verdict, prompt_id):
    if verdict == INVALIDATED:
        raise FenceStale(StaleFenceKind.STALE_EPOCH, 'prompt', prompt_id)
    if verdict == EXPIRED:
        raise AuthorityRefusal('stale_generation', field='deadline_at', detail='the prompt expired before this answer')


def check_live_answer(state_meta, session_id, prompt_id, *, kind, generation, epoch, now) -> None:
    """A read: refuse an answer to a prompt this owner's waiter still holds when its record says the
    answer is for another generation or past the deadline. The waiter then takes the answer, and
    :func:`record_live_answer` notes it, so an answer the waiter refuses leaves the record open."""
    found = _find(_decode(state_meta.get(_key(session_id))), prompt_id)
    if found is not None:
        _raise_refusal(_check_answer(found, kind=kind, generation=generation, epoch=epoch, now=now), prompt_id)


def record_live_answer(state_meta, session_id, prompt_id, *, now) -> None:
    """This owner's waiter accepted an answer for *prompt_id*: an open record becomes ``answered``
    (``live``), so a later owner neither restores it nor admits a retry of it. An unknown id is
    recorded settled, so a late :func:`record_open` cannot reopen it."""
    def change(records):
        found = _find(records, prompt_id)
        if found is None:
            return [*records, _tombstone(session_id, prompt_id, SETTLED)], None
        if found['state'] != OPEN:
            return None, None
        found.update(state=ANSWERED, settled_at=now, delivery=LIVE)
        return records, None
    _update(state_meta, session_id, change)


def answer(state_meta, session_id, prompt_id, *, kind, generation, epoch, now, principal, lost_generations,
           skipped=False):
    """Accept the one answer to a prompt no live waiter of this owner holds: ``(verdict, record)``.

    ``accepted``: an earlier owner's open clarify question whose turn is still in *lost_generations*
    (the session's ``unknown`` admissions) is now ``answered`` (``restored``) by *principal*; the
    caller admits the answer as that person's input unless *skipped* (a blank answer), which the
    record keeps so a later answer cannot turn the skip into input. ``already_resolved``: an earlier
    answer or settlement decided it. ``untracked``: no record, or this owner's own prompt still open
    in the record; the live path answers it. Refuses ``stale_generation`` for another generation, a
    missed deadline, a resolved turn or an earlier owner's settlement (``field`` names which),
    ``stale_epoch`` for an approval opened under an earlier owner and ``invalid_params`` for a kind
    mismatch."""
    def change(records):
        found = _find(records, prompt_id)
        if found is None:
            return None, ('untracked', None)
        verdict = _check_answer(found, kind=kind, generation=generation, epoch=epoch, now=now)
        if verdict is None:
            return None, ('already_resolved', dict(found))
        if verdict != ANSWERED:
            if found['state'] == verdict:
                return None, (verdict, dict(found))
            found.update(state=verdict, settled_at=now)
            return records, (verdict, dict(found))
        if found.get('owner_epoch') == epoch:
            return None, ('untracked', dict(found))
        if found['execution_generation'] not in lost_generations:
            raise AuthorityRefusal('stale_generation', field='execution_generation',
                                   detail='the turn that asked was resolved')
        found.update(state=ANSWERED, settled_at=now, delivery=RESTORED, principal_id=principal)
        if skipped:
            found['skipped'] = True
        return records, ('accepted', dict(found))
    verdict, record = _update(state_meta, session_id, change)
    _raise_refusal(verdict, prompt_id)
    return verdict, record


def release(state_meta, session_id, prompt_id, *, principal) -> None:
    """*principal*'s restored answer to *prompt_id* was never admitted: the question is open again."""
    def change(records):
        found = _find(records, prompt_id)
        if (found is None or found['state'] != ANSWERED or found.get('delivery') != RESTORED
                or found.get('principal_id') != principal):
            return None, None
        for field in ('settled_at', 'delivery', 'principal_id', 'skipped'):
            found.pop(field, None)
        found['state'] = OPEN
        return records, None
    _update(state_meta, session_id, change)


def _reconcile_records(records, *, epoch, now):
    changed = False
    for found in records:
        if found['state'] != OPEN:
            continue
        if found.get('kind') == 'approval' and found.get('owner_epoch') != epoch:
            found.update(state=INVALIDATED, settled_at=now)
            changed = True
        elif _late(found, now):
            found.update(state=EXPIRED, settled_at=now)
            changed = True
    return changed


def reconcile_at_boot(state_meta, *, epoch, now) -> int:
    """At owner start: every open approval of an earlier epoch becomes ``invalidated`` and every open
    prompt past its deadline ``expired``. Returns how many sessions' records changed."""
    changed = 0
    for entry in state_meta.list_prefix(KEY_PREFIX):
        session_id = entry.key[len(KEY_PREFIX):]
        if not session_id or not entry.key.startswith(KEY_PREFIX):
            continue  # the prefix read matches ASCII letters either case; only this module's keys

        def change(records):
            return (records, True) if _reconcile_records(records, epoch=epoch, now=now) else (None, False)
        changed += bool(_update(state_meta, session_id, change))
    return changed


def restorable(state_meta, session_id, *, epoch, now, lost_generations) -> tuple[dict, ...]:
    """The clarify questions an earlier owner of *session_id* asked that are still open, inside their
    deadline, and asked by a turn still in *lost_generations*: choices, question and the original
    deadline with the seconds left (never reset). A read: nothing is written. Approvals are never
    restorable."""
    views = []
    for found in _decode(state_meta.get(_key(session_id))):
        if (found['state'] != OPEN or found.get('kind') != 'clarify' or found.get('owner_epoch') == epoch
                or found.get('execution_generation') not in lost_generations or _late(found, now)):
            continue
        deadline = found.get('deadline_at')
        views.append({'kind': 'clarify', 'prompt_id': found['prompt_id'],
                      'execution_generation': found['execution_generation'], 'question': found.get('question', ''),
                      'choices': list(found.get('choices', ())), 'multi_select': bool(found.get('multi_select')),
                      'created_at': found.get('created_at'), 'deadline_at': deadline,
                      'remaining_s': None if deadline is None else max(0.0, deadline - now), 'restored': True})
    return tuple(views)
