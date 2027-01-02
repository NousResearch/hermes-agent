"""Answering an item of the waiting list: each kind through the path its own card uses.

An approval stays what it is on its card: the same choices, resolved by the same waiter under the same
generation and deadline checks, and gone from the list once that wait ends. Nothing here grants one later.
"""
from __future__ import annotations

import asyncio

from approval.clarify_gateway import read_answer
from gateway.needs_you import questions
from gateway.needs_you.listing import APPROVAL, items
from gateway.session_contract import SessionRef, Submission
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal
from tools.clarify_tool import strip_recommended

# Result statuses. ``already``: an earlier answer stands and is returned; ``gone``: it stopped waiting.
ANSWERED, DISMISSED, ALREADY, GONE, INVALID = 'answered', 'dismissed', 'already_answered', 'gone', 'invalid'
_turns: dict = {}


async def _kept(authority, actor, item, text):
    record = item.target['record']
    words = f"(Reply to your question: {record['question']})\n{text}"
    await authority.submit(actor, Submission(
        request_id=record['request_id'], ref=SessionRef(authority.profile_id, item.session_id),
        payload={'text': words}, intent='queue'))
    await asyncio.to_thread(questions.close, authority_persistence(authority), record['id'], questions.ANSWERED, text)
    return True


async def _prompt(authority, actor, item, text):
    from gateway.session_prompt_restore import gate_answer
    approval = item.kind == APPROVAL
    ref = SessionRef(authority.profile_id, item.session_id)
    authority.authorize(actor, ref, 'session:approve' if approval else 'session:respond')
    prompt_id, generation = item.target['prompt_id'], item.target['generation']
    kind, response = ('approval', {'choice': text}) if approval else ('clarify', {'answer': text})

    def respond():
        return authority.sessions[item.session_id].controls.respond(
            item.session_id, generation, prompt_id, response, kind=kind)
    receipt = await gate_answer(
        authority, actor, ref, generation, prompt_id, response, kind,
        lambda: authority.with_running_generation_async(item.session_id, generation, respond))
    return receipt['status'] == 'resolved'


async def _batch(authority, actor, item, text):
    from gateway.session_server_requests import lock_answer, owned_by
    authority.authorize(actor, SessionRef(authority.profile_id, item.session_id), 'session:respond')
    remaining = lock_answer(item.target['request_id'], item.target['qid'], text,
                            session_ok=lambda session_id, events: owned_by(authority, session_id, events))
    return remaining is not None


async def _lost(authority, actor, item, _text):
    await authority.resolve_unknown(actor, SessionRef(authority.profile_id, item.session_id),
                                    item.target['admission_id'], item.target['generation'])
    return True


async def _card(authority, actor, item, text):
    """The answer is a comment on the card, which then runs again."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing
    if 'session:control' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')

    def unblock():
        with connect_closing(board=item.target['board']) as conn:
            task = kb.get_task(conn, item.target['task_id'])
            if task is None or task.status != 'blocked':
                return False
            kb.add_comment(conn, task.id, 'user', text)
            return kb.unblock_task(conn, task.id, allow_loop_parked=True)
    return await asyncio.to_thread(unblock)


_ANSWER = {'kept': _kept, 'prompt': _prompt, 'batch': _batch, 'lost': _lost, 'card': _card}
# Sources whose answer is one of the offered choices and nothing else.
_CLOSED_CHOICES = frozenset({APPROVAL, 'lost_turn'})


def _read(item, text):
    """*text* as the answer to *item*, or None when it is none of its choices."""
    if item.kind in _CLOSED_CHOICES:
        return text.lower() if text.lower() in item.choices else None
    if not item.choices:
        return text
    picked = read_answer(list(item.choices), item.multi_select, text)
    return None if picked is None else ', '.join(strip_recommended(pick) for pick in picked)


def _ended(store, item_id):
    """What became of an id the list no longer shows."""
    record = next((r for r in reversed(questions.records(store)) if r['id'] == item_id), None)
    if record is None or record['state'] == questions.DISMISSED:
        return {'status': GONE}
    answer = record['answer']
    if record['state'] == questions.WAITING:
        answer = questions.closed_by_chat(store, record)[1]
    return {'status': ALREADY, 'answer': answer} if answer else {'status': GONE}


async def find(authority, item_id):
    listed = await asyncio.to_thread(items, authority)
    return next((item for item in listed if item.id == item_id), None)


async def answer(authority, actor, item_id, text, *, refusal=None) -> dict:
    """Give *text* as the answer to the item *item_id*: ``{status, answer?, choices?}``. *refusal*
    ``(item, text)`` may raise when this person may not answer it. One answer at a time per item, so of two
    people answering together the second is shown the first answer."""
    from gateway.session_authority import keyed_turn
    store = authority_persistence(authority)
    async with keyed_turn(_turns, (authority.profile_id, item_id)):
        item = await find(authority, item_id)
        if item is None:
            return await asyncio.to_thread(_ended, store, item_id)
        text = text.strip()
        value = _read(item, text) if text else None
        if value is None:
            return {'status': INVALID, 'choices': list(item.choices)}
        if refusal is not None:
            refusal(item, value)
        if not await _ANSWER[item.source](authority, actor, item, value):
            return {'status': GONE}
        if item.source in ('prompt', 'batch') and item.kind != APPROVAL:
            await asyncio.to_thread(questions.note_answered, store, item.id, item.session_id, item.text, value)
        return {'status': ANSWERED, 'answer': value}


async def dismiss(authority, actor, item_id, *, refusal=None) -> dict:
    """Drop a kept question without answering it: its chat is told nothing. Everything else is answered on
    its own terms (an approval has ``deny``, a lost turn ``discard``)."""
    from gateway.session_authority import keyed_turn
    store = authority_persistence(authority)
    async with keyed_turn(_turns, (authority.profile_id, item_id)):
        item = await find(authority, item_id)
        if item is None:
            return await asyncio.to_thread(_ended, store, item_id)
        if item.source != 'kept':
            return {'status': INVALID, 'choices': list(item.choices)}
        authority.authorize(actor, SessionRef(authority.profile_id, item.session_id), 'session:respond')
        if refusal is not None:
            refusal(item, '')
        await asyncio.to_thread(questions.close, store, item_id, questions.DISMISSED)
        return {'status': DISMISSED}
