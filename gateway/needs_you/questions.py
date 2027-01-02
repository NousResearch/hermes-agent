"""Questions that wait for the user after the turn that asked stopped waiting (``agent.clarify_waits``).

With the setting on, a clarify question nobody answered within ``agent.clarify_timeout`` is kept here
instead of being dropped: the agent's tool result says ``waiting``, so it ends its turn or carries on with
other work, and the answer is later admitted to the same chat as the user's next message. The store is one
``state_meta`` value per profile, so a question survives a gateway restart.

A question leaves the list when it is answered or dismissed there, when the person writes in its chat while
it is the only one waiting there, or when the chat it was asked in is reset or deleted. The last two are read
from the chat itself (:func:`_replay`), so nothing in the message path has to know about this store.
"""
from __future__ import annotations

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
WAITING, ANSWERED, DISMISSED, IN_CHAT, GONE = 'waiting', 'answered', 'dismissed', 'in_chat', 'gone'
REQUEST_PREFIX = 'question:'
# Admissions that answer some question, so never a message that closes another one.
_ANSWER_PREFIXES = (REQUEST_PREFIX, 'clarify-restored:')
# Closed questions kept so that a second answer can be shown the first; waiting ones are never evicted.
RETAINED_CLOSED = 50
NOTICE = ("The user has not answered yet. The question stays open in their Inbox, and the answer will arrive "
          "later as a message from them in this chat. Do not ask it again and do not guess the answer: carry on "
          "with work that does not depend on it, or end your turn.")
_UNANSWERED = frozenset({'timed_out', 'undelivered'})
_CAS_ATTEMPTS = 8
_lock = threading.Lock()
# session id -> {qid: list id} of the questions its turn waits for right now.
_asking: dict[str, dict[str, str]] = {}


def enabled() -> bool:
    """``agent.clarify_waits`` of the profile in scope."""
    from hermes_cli.config import load_config
    return ((load_config() or {}).get('agent') or {}).get('clarify_waits') is True


def _decode(raw) -> list[dict]:
    return json.loads(raw) if raw else []


def segment_of(store, session_id) -> str:
    """The transcript *session_id* writes to now. A reset starts another one under the same chat id."""
    try:
        session_id = store.bindings.receipt(session_id).current_target
    except AuthorityRefusal:  # a messaging chat has no such receipt: a reset gives it a new id
        pass
    return store.lineage.tip(session_id) or session_id


def reply_words(question, answer: list[str]) -> str:
    """The message an answer given from the list becomes; several picks are a list."""
    body = answer[0] if len(answer) == 1 else '\n'.join(f'- {pick}' for pick in answer)
    return f'(Reply to your question: {question})\n{body}'


def shown(reply: list[str]) -> str:
    """An answer as the list shows it back."""
    return ' · '.join(reply)


def _sent_answer(record, row) -> str:
    """The answer to *record* that the admission *row* carries, as :func:`shown` words it."""
    body = str((row.payload or {}).get('text') or '').removeprefix(reply_words(record['question'], ['']))
    lines = body.split('\n')
    several = record['multi_select'] and len(lines) > 1 and all(line.startswith('- ') for line in lines)
    return shown([line.removeprefix('- ') for line in lines]) if several else body


def _persons_text(row) -> str:
    """What a person wrote in the chat with *row*; '' for an automation, a command, a file without words, or
    an answer to some question."""
    from gateway.session_authority import admission_row
    record = admission_row(row)
    text = str((record.get('payload') or {}).get('text') or '').strip()
    if (row.outcome == 'cancelled' or row.request_id.startswith(_ANSWER_PREFIXES) or text.startswith('/')
            or is_unattended(record) or is_room_member_turn(record)):
        return ''
    return text


def _replay(store, held, session_id) -> int:
    """Close in *held* the waiting questions of *session_id* that the chat itself ended; returns its newest
    admission. A message closes a question only when no other one waited there: with several nobody can tell
    which it answers. The set is constant between two writes of this store, so each write replays first."""
    rows = sorted(store.admissions.list(session_id=session_id, pending_only=False), key=lambda row: row.seq)
    waiting_here = [r for r in held if r['session_id'] == session_id and r['state'] == WAITING]
    for record in waiting_here:
        asked_in = store.sessions.get(store.lineage.tip(record['segment']) or record['segment'])
        if asked_in is None or asked_in.end_reason == 'session_reset':
            record['state'] = GONE
    for row in rows if waiting_here else ():
        could = [r for r in waiting_here if r['state'] == WAITING and r['after_seq'] < row.seq]
        own = next((r for r in could if r['request_id'] == row.request_id), None)
        if own is not None:  # admitted, and the gateway died before the record said so
            own.update(state=ANSWERED, answer=_sent_answer(own, row))
        elif len(could) == 1 and session_id not in _asking and _persons_text(row):
            could[0]['state'] = IN_CHAT
    return rows[-1].seq if rows else 0


def _update(store, session_id, change) -> None:
    """Apply ``change(records, newest admission)`` as one compare-and-set, on the chat as it stands now."""
    with _lock:
        for _ in range(_CAS_ATTEMPTS):
            raw = store.state_meta.get(KEY)
            held = _decode(raw)
            newest = _replay(store, held, session_id)
            for record in held:
                if record['session_id'] == session_id and record['state'] == WAITING:
                    record['after_seq'] = newest
            change(held, newest)
            closed = [r for r in held if r['state'] != WAITING]
            dropped = {r['id'] for r in closed[:max(0, len(closed) - RETAINED_CLOSED)]}
            value = json.dumps([r for r in held if r['id'] not in dropped])
            if raw is None:
                store.state_meta.set(KEY, value)
                return
            if value == raw or store.state_meta.replace(KEY, raw, value):
                return
    raise AuthorityRefusal('storage_unavailable', field='questions')


def records(store) -> list[dict]:
    """Every kept question as its chat stands now."""
    held = _decode(store.state_meta.get(KEY))
    for session_id in {r['session_id'] for r in held if r['state'] == WAITING}:
        _replay(store, held, session_id)
    return held


def waiting(store) -> list[dict]:
    return [r for r in records(store) if r['state'] == WAITING]


def live_id(session_id, qid) -> str | None:
    """The list id of question *qid* while the turn of *session_id* waits for it; it keeps it afterwards."""
    return _asking.get(session_id, {}).get(qid)


def add(store, session_id, questions, *, asked_at, authority=None) -> None:
    """Keep *questions* (the clarify tool's normalized entries, each with its ``ask_id``) waiting."""
    segment = segment_of(store, session_id)
    _update(store, session_id, lambda held, newest: held.extend(
        {'id': q['ask_id'], 'request_id': REQUEST_PREFIX + uuid.uuid4().hex, 'session_id': session_id,
         'segment': segment, 'question': q['question'], 'choices': list(q.get('choices') or ()),
         'multi_select': bool(q.get('multi_select')), 'asked_at': asked_at, 'after_seq': newest,
         'authority': authority, 'state': WAITING, 'answer': None} for q in questions))


def is_waiting(store, item_id) -> bool:
    return any(r['id'] == item_id for r in waiting(store))


def close(store, record, state, answer=None) -> str:
    """Close *record* if it still waits; returns the state it is in now. What closed it first stands."""
    now = [GONE]

    def change(held, _newest):
        for entry in held:
            if entry['id'] == record['id']:
                if entry['state'] == WAITING:
                    entry.update(state=state, answer=answer)
                now[0] = entry['state']
    _update(store, record['session_id'], change)
    return now[0]


def note_answered(store, item, answer) -> None:
    """A question its turn still waited for was answered from the list: kept so a second answer is shown
    this one, to whoever could have given it."""
    _update(store, item.session_id, lambda held, _newest: held.append({
        'id': item.id, 'session_id': item.session_id, 'question': item.text, 'authority': item.authority,
        'state': ANSWERED, 'answer': answer}))


def keep_unanswered(turn, questions, ask, *, retire=lambda ask_id, waiting: None) -> dict:
    """The reply of the clarify callback *ask*, with the questions nobody answered kept waiting when the
    profile asks for it. ``retire(ask_id, waiting)`` ends the card of the question that got no answer, once it
    is known whether it still waits. Runs on the agent thread. A headless run (``chat -q``) has nobody to
    come back to it, so its questions end as before."""
    from gateway.session_finite import finite_turn_required
    owner, asked_at = turn._approval_owner, time.time()
    if owner is None or finite_turn_required() is True:
        return ask(questions)
    asked = [{**q, 'ask_id': uuid.uuid4().hex[:10]} for q in questions]
    authority, session_id, _generation = owner
    store = authority_persistence(authority)
    _settle(store, session_id)
    _asking[session_id] = {q['qid']: q['ask_id'] for q in asked}
    try:
        reply = ask(asked)
        unanswered = [q for q in asked if q['qid'] not in (reply.get('answers') or {})]
        if enabled():
            reply = _keep(store, session_id, unanswered, asked_at, reply)
    finally:
        _asking.pop(session_id, None)
    if unanswered:
        retire(unanswered[0]['ask_id'], reply.get('outcome') == WAITING)
    return reply


def _settle(store, session_id) -> None:
    """Close what the chat ended so far and move the other waiting questions past it. Called when another
    question starts and stops waiting there, as that changes what a message may answer."""
    try:
        if any(r['session_id'] == session_id and r['state'] == WAITING for r in _decode(store.state_meta.get(KEY))):
            _update(store, session_id, lambda _held, _newest: None)
    except Exception:  # health: allow BLE001 -- asking goes on without it
        logger.warning('waiting questions of session %s could not be settled', session_id, exc_info=True)


def _keep(store, session_id, unanswered, asked_at, reply) -> dict:
    if reply.get('outcome') not in _UNANSWERED:
        _settle(store, session_id)
        return reply
    from approval.context import prompt_authority
    try:
        add(store, session_id, unanswered, asked_at=asked_at, authority=prompt_authority())
    except Exception:  # health: allow BLE001 -- the agent then hears what it hears today
        logger.warning('question of session %s could not be kept waiting', session_id, exc_info=True)
        return reply
    return {**reply, 'outcome': WAITING, 'notice': NOTICE}
