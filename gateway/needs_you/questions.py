"""Questions that wait for the user after the turn that asked stopped waiting (``agent.clarify_waits``).

With the setting on, a clarify question nobody answered within ``agent.clarify_timeout`` is kept here
instead of being dropped: the agent's tool result says ``waiting``, so it ends its turn or carries on with
other work, and the answer is later admitted to the same chat as the user's next message. The store is one
``state_meta`` value per profile, so a question survives a gateway restart.

A question leaves the list when it is answered or dismissed there, when the person writes in its chat
(the agent reads that message with its question still in view), or when the chat is reset or deleted. The
last two are read from the chat itself each time (:func:`closed_by_chat`), never recorded.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid

from gateway.session_persistence import authority_persistence
from gateway.session_unattended_unknown import is_room_member_turn, is_unattended
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

KEY = 'gateway.questions.v1'
WAITING, ANSWERED, DISMISSED = 'waiting', 'answered', 'dismissed'
REQUEST_PREFIX = 'question:'
# Closed questions kept so that a second answer can be shown the first; waiting ones are never evicted.
RETAINED_CLOSED = 50
NOTICE = ("The user has not answered yet. The question stays open in their Inbox, and the answer will arrive "
          "later as a message from them in this chat. Do not ask it again and do not guess the answer: carry on "
          "with work that does not depend on it, or end your turn.")
_UNANSWERED = frozenset({'timed_out', 'undelivered'})
_CAS_ATTEMPTS = 8
_lock = threading.Lock()


def enabled() -> bool:
    """``agent.clarify_waits`` of the profile in scope."""
    from hermes_cli.config import load_config
    return ((load_config() or {}).get('agent') or {}).get('clarify_waits') is True


def _decode(raw) -> list[dict]:
    return json.loads(raw) if raw else []


def _update(state_meta, change):
    """Apply ``change(records) -> result`` in place as one compare-and-set."""
    with _lock:
        for _ in range(_CAS_ATTEMPTS):
            raw = state_meta.get(KEY)
            records = _decode(raw)
            result = change(records)
            closed = [r for r in records if r['state'] != WAITING]
            dropped = {r['id'] for r in closed[:max(0, len(closed) - RETAINED_CLOSED)]}
            value = json.dumps([r for r in records if r['id'] not in dropped])
            if raw is None:
                state_meta.set(KEY, value)
                return result
            if value == raw or state_meta.replace(KEY, raw, value):
                return result
    raise AuthorityRefusal('storage_unavailable', field='questions')


def records(store) -> list[dict]:
    return _decode(store.state_meta.get(KEY))


def question_id(session_id, text) -> str:
    """The list id of a question: the same while its turn waits for it and after it is kept."""
    return hashlib.sha256(f'{session_id}:{text}'.encode()).hexdigest()[:8]


def add(store, session_id, questions, *, asked_at, authority=None) -> list[dict]:
    """Keep *questions* (the clarify tool's normalized entries) of *session_id* waiting."""
    seqs = [row.seq for row in store.admissions.list(session_id=session_id, pending_only=False)]
    new = [{'id': question_id(session_id, q['question']), 'request_id': REQUEST_PREFIX + uuid.uuid4().hex,
            'session_id': session_id, 'question': q['question'], 'choices': list(q.get('choices') or ()), 'multi_select': bool(q.get('multi_select')),
            'asked_at': asked_at, 'after_seq': max(seqs, default=0), 'authority': authority,
            'state': WAITING, 'answer': None} for q in questions]
    _update(store.state_meta, lambda held: held.extend(new))
    return new


def close(store, question_id, state, answer=None) -> None:
    def change(held):
        for record in held:
            if record['id'] == question_id and record['state'] == WAITING:
                record.update(state=state, answer=answer, closed_at=time.time())
    _update(store.state_meta, change)


def note_answered(store, item_id, session_id, question, answer) -> None:
    """A question its turn still waited for was answered from the list: kept so a second answer is shown
    this one."""
    _update(store.state_meta, lambda held: held.append({
        'id': item_id, 'session_id': session_id, 'question': question, 'state': ANSWERED, 'answer': answer,
        'closed_at': time.time()}))


def _persons_message(row) -> str | None:
    """The text of *row* when a person wrote it in the chat; None for an automation, a command, or an
    answer to another question."""
    from gateway.session_authority import admission_row
    record = admission_row(row)
    text = str((record.get('payload') or {}).get('text') or '').strip()
    if (row.outcome == 'cancelled' or row.request_id.startswith(REQUEST_PREFIX) or text.startswith('/')
            or is_unattended(record) or is_room_member_turn(record)):
        return None
    return text


def closed_by_chat(store, record) -> tuple[bool, str | None]:
    """``(closed, text)``: whether the chat itself ended the wait for *record*, and what the person wrote
    there (None when the chat is gone or was reset)."""
    tip = store.lineage.tip(record['session_id']) or record['session_id']
    chat = store.sessions.get(tip)
    if chat is None or chat.end_reason == 'session_reset':
        return True, None
    for row in store.admissions.list(session_id=record['session_id'], pending_only=False):
        if row.seq <= record['after_seq']:
            continue
        if row.request_id == record['request_id']:  # admitted, and the gateway died before the record said so
            return True, str((row.payload or {}).get('text') or '').split('\n', 1)[-1]
        if (text := _persons_message(row)) is not None:
            return True, text
    return False, None


def waiting(store) -> list[dict]:
    return [r for r in records(store) if r['state'] == WAITING and not closed_by_chat(store, r)[0]]


def keep_unanswered(turn, questions, ask) -> dict:
    """The reply of the clarify callback *ask*, with the questions nobody answered kept waiting when the profile
    asks for it. Runs on the agent thread. A headless run (``chat -q``) has nobody to
    come back to it, so its questions end as before."""
    from gateway.session_finite import finite_turn_required
    asked_at = time.time()
    reply = ask(questions)
    owner = turn._approval_owner
    if reply.get('outcome') not in _UNANSWERED or owner is None or finite_turn_required() is True or not enabled():
        return reply
    from approval.context import prompt_authority
    authority, session_id, _generation = owner
    unanswered = [q for q in questions if q['qid'] not in (reply.get('answers') or {})]
    try:
        add(authority_persistence(authority), session_id, unanswered, asked_at=asked_at,
            authority=prompt_authority())
    except Exception:  # health: allow BLE001 -- the agent then hears what it hears today
        logger.warning('question of session %s could not be kept waiting', session_id, exc_info=True)
        return reply
    return {**reply, 'outcome': WAITING, 'notice': NOTICE}
