"""``chat_message.send``: one of the user's own chats messages another, and what follows from it.

The sender's request becomes a file in the target chat's mailbox (``bots/chat_mailbox.py``) before it is
acknowledged. From there a running target reads it itself between work steps. This module does what only the
owner of the queue can: start a turn in an idle chat when the sender asked for that, send a finished turn's
reply back to the chat that asked, and tell a watching chat once that another went idle. A wake is an ordinary
producer admission (``admit_route_wake``), so it waits its turn, survives a restart and runs once.
"""
import asyncio
import logging
import time
from functools import partial

from bots import chat_mailbox as box
from bots.dm_delivery import MESSAGE_MAX_CHARS
from gateway.config import Platform
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

WAKE_PRODUCER = 'chat-message'
_KINDS = frozenset({'message', 'ask', 'watch'})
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
    return bool(await asyncio.to_thread(authority._pending_rows, ref))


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
    from agent.peer_messages import render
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
    author = {'id': f"chat:{record['from']}", 'name': record['from_title'], 'is_bot': True, 'hops': record['hops']}
    try:
        admitted = await admit_route_wake(
            authority.runner, authority.runner._adapter_for_source(live.source), live.source,
            render(box.peer_message(record)), WAKE_PRODUCER, {'turn_author': author}, request_id=record['id'])
    except AuthorityRefusal as exc:
        logger.info('Chat message %s could not start a turn yet: %s', record['id'], exc.reason)
        admitted = False
    if not admitted:
        await _locked(authority, mark, box.QUEUED)
    return admitted


def _answer(ask, body):
    """The reply to *ask*. It wakes: the asking chat asked for it, and may have stopped waiting."""
    return {'id': ask['id'] + '-a', 'kind': 'answer', 'from': ask['to'], 'from_title': ask['to_title'],
            'to': ask['from'], 'to_title': ask['from_title'], 'body': body, 'wake': True,
            'hops': ask['hops'] + 1, 'sent_at': time.time(), 'status': box.QUEUED}


def _idle_notice(watch):
    return {**_answer(watch, 'This chat has finished and is idle now.'), 'id': watch['id'] + '-n', 'kind': 'notice'}


def _file(base, record, wait_seconds):
    """The one locked step that accepts a message: waits are checked and the record written together, so two chats
    asking each other at the same moment cannot both start waiting. Returns the kind it was filed as."""
    sender, target = record['from'], record['to']
    unread = [r for r in box.records(base, target) if r['status'] != box.READ]
    if len(unread) >= box.INBOX_MAX:
        raise AuthorityRefusal('queue_full', detail=f'that chat already has {box.INBOX_MAX} unread messages')
    asked = next((r for r in box.records(base, sender)
                  if r['from'] == target and r['kind'] == 'ask' and r['status'] in (box.READ, box.WOKEN)), None)
    if record['kind'] != 'watch' and asked is not None:
        # The target is owed a reply and this is it: its final reply is not sent on top.
        box.remove(base, asked)
        box.write(base, {**record, 'kind': 'answer', 'wake': True})
        return 'answer'
    if record['kind'] == 'ask':
        if box.would_deadlock(base, sender, target):
            raise AuthorityRefusal('admission_conflict', detail='wait_cycle')
        box.set_wait(base, sender, {'on': target, 'id': record['id'], 'until': time.time() + wait_seconds})
    box.write(base, record)
    return record['kind']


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
    if record['kind'] == 'watch' and not await _busy(authority, target):
        return {**answer, 'filed_as': 'watch', 'state': 'idle', 'woke': False}
    filed = await _locked(authority, _file, record, request['wait_seconds'])
    woke = False
    if record['kind'] == 'watch' or record['wake'] or filed == 'answer':
        woke = record['id'] in await _when_idle(authority, target.session_id)
    return {**answer, 'filed_as': filed, 'state': bot_chat_state(authority, target.session_id), 'woke': woke}


async def send(connection, _ref, params):
    from gateway.session_runtime_workers import track_mutation
    return await asyncio.shield(track_mutation(
        connection.authority, _send(connection.authority, connection.actor, params)))


def handlers(connection):
    return {'chat_message.send': partial(send, connection)}


async def _when_idle(authority, chat):
    """What waits for *chat* to be idle, done if it is: turns it was asked to start, notices to the chats watching
    it, and the truth to a chat whose question no turn answered. Returns the ids that started a turn."""
    def gather(base):
        return box.records(base, chat)
    pending = [r for r in await _locked(authority, gather)
               if r['kind'] == 'watch' or r['status'] != box.QUEUED or r['wake']]
    if not pending or not box.enabled():
        return set()
    ref, _title = _private_chat(authority, _actor(authority), chat)
    if await _busy(authority, ref):
        return set()
    from agent.subagents.background import has_live_for_session
    from gateway.session_results import admission_result
    live = authority.sessions[ref.session_id]
    still_working = has_live_for_session(session_key=live.route, parent_session_id=authority.physical_target(ref))
    woken, replies = set(), []
    for record in pending:
        if record['kind'] == 'watch':
            if not still_working:
                replies.append((record, _idle_notice(record)))
        elif record['status'] == box.READ:
            replies.append((record, _answer(record, 'That chat stopped before it answered.')))
        elif record['status'] == box.WOKEN and (row := _wake_row(authority, ref, record)) is not None:
            # Its turn ended with a gateway that stopped before it could pass the reply on.
            if record['kind'] == 'ask':
                saved = admission_result(authority_persistence(authority), row.admission_id)
                text = _reply_text(saved, ((saved or {}).get('result') or {}).get('final_response'), row.outcome)
                replies.append((record, _answer(record, text)))
            else:
                await _locked(authority, box.remove, record)
        elif await _wake(authority, ref, record):
            woken.add(record['id'])
    if woken:  # it is about to work again: a watcher hears about the end of that, not of this pause
        replies = [(record, reply) for record, reply in replies if record['kind'] != 'watch']
    await _reply(authority, replies)
    return woken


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


def _reply_text(captured, response, outcome):
    result = (captured or {}).get('result') or {}
    if outcome == 'failed' or result.get('failed') or result.get('interrupted'):
        return 'That chat stopped before it answered.'
    return str(response or '').strip()[:MESSAGE_MAX_CHARS] or 'That chat finished its turn without a reply.'


async def turn_settled(authority, ref, captured, response, outcome):
    """A turn of *ref* ended: its final reply answers every question it read."""
    if _mailbox(authority) is None:
        return
    from gateway.session_authorities import owner_scope
    try:
        def owed(base):
            owed = []
            for record in box.records(base, ref.session_id):
                if record['status'] == box.WOKEN:
                    row = _wake_row(authority, ref, record)
                    if row is None or row.status != 'terminal':
                        continue
                    if record['kind'] != 'ask':
                        box.remove(base, record)
                        continue
                elif record['status'] != box.READ:
                    continue
                owed.append(record)
            return owed
        asks = await _locked(authority, owed)
        with owner_scope(authority):
            await _reply(authority, [(ask, _answer(ask, _reply_text(captured, response, outcome))) for ask in asks])
    except Exception:  # health: allow BLE001 -- the turn is settled and delivered; its FIFO must go on
        logger.exception('Chat message replies of %s failed', ref.session_id)


def _wake_row(authority, ref, record):
    """The admission *record* was handed to, or None when a stop came before it was made."""
    from gateway.session_automation import route_wake_identity
    source = authority.sessions[ref.session_id].source
    identity = route_wake_identity(authority.runner, source, WAKE_PRODUCER, record['id'])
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
    """The chat's queue ran dry (``retire_or_offer_at_idle``)."""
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
