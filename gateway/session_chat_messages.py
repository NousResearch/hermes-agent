"""``chat_message.send``: one of the user's own chats messages another, and what follows from it.

The sender's request becomes a file in the target chat's mailbox (``bots/chat_mailbox.py``) before it is
acknowledged. From there a running target reads a plain message itself between work steps. This module does what
only the owner of the queue can: start a turn in an idle chat when the sender asked for that, give every question
a turn of its own and send that turn's reply back to the chat that asked, and tell a watching chat once that
another is done. A wake is an ordinary producer admission (``admit_route_wake``), so it waits its turn, survives a
restart and runs once.
"""
import asyncio
import logging
import time

from bots import chat_mailbox as box
from bots.dm_delivery import MESSAGE_MAX_CHARS
from gateway.config import Platform
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal
from session_rules.display_kinds import CHAT_MESSAGE_PRODUCER

logger = logging.getLogger(__name__)

_KINDS = frozenset({'message', 'ask', 'watch'})
_LOOK_AGAIN_SECONDS = 5.0
_LOOKS = {}  # (profile, chat) -> timer of the next look at a watched chat's background work
_FIELDS = {'id': str, 'sender': str, 'to': str, 'kind': str, 'body': str, 'wake': bool, 'hops': int, 'wait_seconds': int}


def _home(authority):
    return authority_persistence(authority).scope.profile_dir


def _private_chat(authority, actor, session_id):
    """``(ref, title)`` of a chat that may send or receive, else a refusal. The stored row and the live route are
    both checked: a chat handed off to a messaging lane keeps its row but is no longer only the user's."""
    from gateway.session_local_migration import resolve_local_target
    from gateway.session_policy import policy_for_source
    store = authority_persistence(authority)
    row = store.sessions.get(store.lineage.tip(session_id) or session_id)
    if row is None:
        raise AuthorityRefusal('not_found', field='session_id', detail='no such chat')
    refusal = AuthorityRefusal('permission_denied', field='session_id', detail='not one of your private chats')
    if not box.is_private_row(row):
        raise refusal
    ref = resolve_local_target(authority, actor, row.session_id)
    authority.authorize(actor, ref, 'session:submit')
    live = authority.sessions[ref.session_id]
    policy = policy_for_source(authority.runner, live.source)
    if (live.source.platform != Platform.LOCAL or live.detached or policy is None
            or policy.source not in box.PRIVATE_SURFACES or policy.kanban_json):
        raise refusal
    return ref, str(row.title or 'untitled')


async def _busy(authority, ref):
    """A turn runs in *ref* or waits in its queue."""
    return bool(await asyncio.to_thread(authority._pending_rows, ref))


def _background_work(authority, ref):
    """Whether *ref* is only between turns: its subagents still work, or a background command or a finished result
    will start its next turn. The same units a restart waits for, plus the commands a start has not watched yet."""
    from gateway.restart_when_idle import background_units
    from terminal_backends.process_registry import process_registry
    owner = {authority.sessions[ref.session_id].route, authority.physical_target(ref)}
    units = [*background_units(authority.runner), *process_registry.pending_watchers]
    return any(unit.get(key) in owner for unit in units
               for key in ('session', 'route', 'parent_session_id', 'session_key'))


def _actor(authority):
    from gateway.owner_identity import host_owner_subject
    return SessionActor(host_owner_subject(), authority.profile_id,
                        frozenset({'session:submit', 'session:read'}), 'chat-message')


def _locked(authority, operation, *args):
    """``operation(base, *args)`` under the mailbox lock, on a worker thread."""
    def run():
        with box.locked(_home(authority)) as base:
            return operation(base, *args)
    return asyncio.to_thread(run)


async def _wake(authority, ref, record):
    """Start a turn in the idle chat *ref* with *record* as its prompt. False leaves it waiting in the mailbox."""
    from agent.peer_messages import message_row
    from gateway.session_automation import admit_route_wake

    def mark(base, status):
        current = next((r for r in box.records(base, record['to']) if r['id'] == record['id']), None)
        if current is None or current['status'] not in (box.QUEUED, box.WOKEN):
            return False  # the chat read it meanwhile
        box.write(base, {**current, 'status': status})
        return True
    # Marked first: the turn this starts reads the mailbox too, and must not find its own prompt there.
    if not await _locked(authority, mark, box.WOKEN):
        return True
    live = authority.sessions[ref.session_id]
    row = message_row(box.peer_message(record))  # the same text and title as when a running turn reads it
    author = {'id': f"chat:{record['from']}", 'name': record['from_title'], 'is_bot': True, 'hops': record['hops']}
    try:
        admitted = await admit_route_wake(
            authority.runner, authority.runner._adapter_for_source(live.source), live.source,
            row['content'], CHAT_MESSAGE_PRODUCER, {
                'turn_author': author, 'display_kind': row['display_kind'],
                'display_text': row['display_metadata']['display_text']}, request_id=record['id'])
    except AuthorityRefusal as exc:
        logger.info('Chat message %s could not start a turn yet: %s', record['id'], exc.reason)
        admitted = False
    if not admitted:
        await _locked(authority, mark, box.QUEUED)
    return admitted


def _answer(ask, body):
    """The reply to *ask*. It wakes: the asking chat asked for it, and may have stopped waiting."""
    return {'id': ask['id'] + '-a', 'kind': 'answer', 'answers': ask['id'], 'question': ask['body'],
            'from': ask['to'], 'from_title': ask['to_title'],
            'to': ask['from'], 'to_title': ask['from_title'], 'body': body, 'wake': True,
            'hops': ask['hops'] + 1, 'sent_at': time.time(), 'status': box.QUEUED}


def _idle_notice(watch):
    return {**_answer(watch, 'This chat has finished and is idle now.'), 'id': watch['id'] + '-n', 'kind': 'notice',
            'question': ''}


def _file(base, record, wait_seconds):
    """The one locked step that accepts a message: waits are checked and the record written together, so two chats
    asking each other at the same moment cannot both start waiting."""
    sender, target = record['from'], record['to']
    if len(box.records(base, target)) >= box.INBOX_MAX:
        raise AuthorityRefusal('queue_full', detail=f'that chat already has {box.INBOX_MAX} unread messages')
    if record['kind'] == 'ask':
        if box.would_deadlock(base, sender, target):
            raise AuthorityRefusal('admission_conflict', detail='wait_cycle')
        box.set_wait(base, sender, {'on': target, 'id': record['id'], 'until': time.time() + wait_seconds})
    box.write(base, record)


def _request(params):
    if set(params) - {'profile'} != set(_FIELDS) or any(type(params[key]) is not kind for key, kind in _FIELDS.items()):
        raise AuthorityRefusal('invalid_params')
    if (params['kind'] not in _KINDS or not params['id'].isalnum() or not 1 <= params['hops'] <= 1000
            or not params['body'].strip() or len(params['body']) > MESSAGE_MAX_CHARS
            or not 0 <= params['wait_seconds'] <= box.WAIT_MAX_SECONDS):
        raise AuthorityRefusal('invalid_params')
    return params


async def _send(authority, actor, params):
    request = _request(params)
    if 'session:submit' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if not box.enabled():
        raise AuthorityRefusal('permission_denied', detail='gateway.chat_messages is off')
    authority._require_admission_open()
    sender, sender_title = _private_chat(authority, actor, request['sender'])
    target, title = _private_chat(authority, actor, request['to'])
    if sender == target:
        raise AuthorityRefusal('invalid_params', field='to', detail='that is this chat')
    record = {'id': request['id'], 'kind': request['kind'], 'from': sender.session_id, 'from_title': sender_title,
              'to': target.session_id, 'to_title': title, 'body': request['body'],
              'wake': request['wake'] or request['kind'] == 'ask', 'hops': request['hops'],
              'sent_at': time.time(), 'status': box.QUEUED}
    from gateway.session_bot_state import bot_chat_state
    answer = {'chat': target.session_id, 'title': title}
    watch = record['kind'] == 'watch'
    if watch and not await _busy(authority, target) and not _background_work(authority, target):
        return {**answer, 'state': 'idle', 'woke': False}
    await _locked(authority, _file, record, request['wait_seconds'])
    woke = (watch or record['wake']) and record['id'] in await _when_idle(authority, target.session_id)
    state = bot_chat_state(authority, target.session_id)
    return {**answer, 'state': 'working' if watch and state == 'idle' else state, 'woke': woke}


async def send(connection, params):
    from gateway.session_runtime_workers import track_mutation
    return await asyncio.shield(track_mutation(
        connection.authority, _send(connection.authority, connection.actor, params)))


async def _when_idle(authority, chat):
    """What waits for *chat* to be idle, done if it is: turns it was asked to start, one question at a time, and
    notices to the chats watching it. Returns the ids that started a turn."""
    if not await _locked(authority, box.records, chat) or not box.enabled():
        return set()
    ref, _title = _private_chat(authority, _actor(authority), chat)
    await _settle(authority, ref)
    pending = [r for r in await _locked(authority, box.records, chat) if r['kind'] == 'watch' or r['wake']]
    if not pending or await _busy(authority, ref):
        return set()
    woken, asking = set(), False
    for record in pending:
        if record['kind'] == 'watch' or asking:
            continue
        if await _wake(authority, ref, record):
            woken.add(record['id'])
            asking = record['kind'] == 'ask'  # the next one waits for the end of this one's turn
    watches = [r for r in pending if r['kind'] == 'watch']
    if watches and not woken:  # else it is about to work again: a watcher hears about the end of that
        if _background_work(authority, ref):
            _look_again(authority, ref)
        else:
            await _reply(authority, [(watch, _idle_notice(watch)) for watch in watches])
    return woken


def _look_again(authority, ref):
    """Background work normally ends in a turn, and that turn's end is looked at. Work that is stopped ends in none."""
    key = (authority.profile_id, ref.session_id)
    if timer := _LOOKS.pop(key, None):
        timer.cancel()
    _LOOKS[key] = asyncio.get_running_loop().call_later(_LOOK_AGAIN_SECONDS, chat_idle, authority, ref)


async def _reply(authority, replies):
    def swap(base, record, reply):
        if not any(r['id'] == record['id'] for r in box.records(base, record['to'])):
            return False  # answered by another path
        box.write(base, reply)
        box.remove(base, record)
        return True
    for record, reply in replies:
        if await _locked(authority, swap, record, reply):
            await _when_idle(authority, reply['to'])


def _reply_text(saved, outcome):
    result = (saved or {}).get('result') or {}
    if not result or outcome == 'failed' or result.get('failed') or result.get('interrupted'):
        return 'That chat stopped before it answered.'
    reply = str(result.get('final_response') or '').strip()
    return reply[:MESSAGE_MAX_CHARS] or 'That chat finished its turn without a reply.'


async def _settle(authority, ref):
    """What the turns of *ref* so far mean for its messages. One its saved history contains is finished. One whose own
    turn has ended without that (cancelled, refused, too long for the model) waits again, for the chat's next turn
    and without starting another. A question goes back with the reply of its own turn, and only that one's."""
    from gateway.session_results import admission_result
    store = authority_persistence(authority)

    def requeue(base, record):
        if any(r['id'] == record['id'] and r['status'] == box.WOKEN for r in box.records(base, record['to'])):
            box.write(base, {**record, 'status': box.QUEUED, 'wake': False})
    answers, read = [], []
    for record in await _locked(authority, box.records, ref.session_id):
        woken = record['status'] == box.WOKEN
        row = _wake_row(authority, ref, record) if woken else None
        if record['kind'] == 'watch' or woken and (row is None or row.status != 'terminal'):
            continue
        if record['kind'] != 'ask':
            read.append(record)
        elif row is not None:
            saved = await asyncio.to_thread(admission_result, store, row.admission_id)
            answers.append((record, _answer(record, _reply_text(saved, row.outcome))))
    present = authority.physical_target(ref)
    for record in await asyncio.to_thread(box.drop_saved, store, present, read):
        if record['status'] == box.WOKEN:
            await _locked(authority, requeue, record)
    await _reply(authority, answers)


async def turn_settled(authority, ref):
    """A turn of *ref* ended: its messages are settled now, not when the queue is dry."""
    base = _mailbox(authority)
    if base is None or not (base / ref.session_id).is_dir():
        return
    from gateway.session_authorities import owner_scope
    try:
        with owner_scope(authority):
            await _settle(authority, ref)
    except Exception:  # health: allow BLE001 -- the turn is settled and delivered; its FIFO must go on
        logger.exception('Chat message replies of %s failed', ref.session_id)


def _wake_row(authority, ref, record):
    """The admission *record* was handed to, or None when a stop came before it was made."""
    from gateway.session_automation import route_wake_identity
    source = authority.sessions[ref.session_id].source
    identity = route_wake_identity(authority.runner, source, CHAT_MESSAGE_PRODUCER, record['id'])
    return next(iter(authority_persistence(authority).admissions.match(request_id=identity)), None)


def _mailbox(authority):
    """The profile's mailbox folder, or None while nobody has sent anything. Its trouble never reaches the caller: a
    queue must go on draining and a profile must still be served."""
    try:
        base = box.root(_home(authority))
        return base if base.is_dir() else None
    except Exception:  # health: allow BLE001 -- see above
        logger.warning('Chat messages are unavailable for this profile', exc_info=True)
        return None


def chat_idle(authority, ref):
    """The chat's queue ran dry (``retire_or_offer_at_idle``), or a queued turn of it was cancelled."""
    base = _mailbox(authority)
    if base is None or not (base / ref.session_id).is_dir():
        return
    from gateway.session_runtime_workers import track_mutation
    track_mutation(authority, _idle(authority, ref.session_id))


async def _idle(authority, chat):
    from gateway.session_authorities import owner_scope
    try:
        with owner_scope(authority):
            await _when_idle(authority, chat)
    except AuthorityRefusal as exc:
        logger.info('Chat messages of %s stay queued: %s', chat, exc.reason)
    except Exception:  # health: allow BLE001 -- the records stay on disk for the next idle moment
        logger.exception('Chat messages of %s were not handled', chat)


async def recover(authority):
    """Owner start: whatever a stopped gateway left behind for chats that are idle now."""
    base = _mailbox(authority)
    for path in sorted(base.glob('*/')) if base else ():
        await _idle(authority, path.name)
