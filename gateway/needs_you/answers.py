"""Answering an item of the waiting list: each kind through the path its own card uses.

An approval stays what it is on its card: the same choices, resolved by the same waiter under the same
generation and deadline checks, and gone from the list once that wait ends. Nothing here grants one later.
"""
from __future__ import annotations

import asyncio
import json
import re

from gateway.needs_you import questions
from gateway.needs_you.listing import APPROVAL, LOST_TURN, closed_item, current_block, items
from gateway.session_contract import SessionRef, Submission
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal
from tools.clarify_tool import strip_recommended

# Result statuses. ``already``: an earlier answer stands and is returned; ``gone``: it stopped waiting.
# ``in_chat``: the person wrote in its chat since, so that is where an answer belongs.
# ``see_chat``: an approval whose details only its card shows, so it is allowed there.
ANSWERED, DISMISSED, ALREADY, GONE, INVALID, IN_CHAT, SEE_CHAT = (
    'answered', 'dismissed', 'already_answered', 'gone', 'invalid', 'in_chat', 'see_chat')
_turns: dict = {}


class NotYours(Exception):
    """The caller may not answer this item; the text says so."""


def _on_card(item, reply):
    """*reply* as the question's own card sends it: several-choice answers are a list."""
    return json.dumps(reply, ensure_ascii=False) if item.multi_select else reply[0]


async def _kept(authority, actor, item, reply):
    record, store = item.target['record'], authority_persistence(authority)

    def still_waits():
        # In the admission's own ordered write, so a message admitted before it has closed the question.
        if not questions.is_waiting(store, record['id']):
            raise AuthorityRefusal('question_closed')
    try:
        await authority.submit(actor, Submission(
            request_id=record['request_id'], ref=SessionRef(authority.profile_id, item.session_id),
            payload={'text': questions.reply_words(record['question'], reply)}, intent='queue'), check=still_waits)
    except AuthorityRefusal:  # also a chat deleted meanwhile, whose questions are gone with it
        if await asyncio.to_thread(questions.is_waiting, store, record['id']):
            raise
        return False
    await asyncio.to_thread(questions.close, store, record, questions.ANSWERED, questions.shown(reply))
    return True


async def _prompt(authority, actor, item, reply):
    from gateway.session_prompt_restore import gate_answer
    approval = item.kind == APPROVAL
    ref = SessionRef(authority.profile_id, item.session_id)
    authority.authorize(actor, ref, 'session:approve' if approval else 'session:respond')
    prompt_id, generation = item.target['prompt_id'], item.target['generation']
    kind, response = ('approval', {'choice': reply[0]}) if approval else ('clarify', {'answer': _on_card(item, reply)})

    def respond():
        return authority.sessions[item.session_id].controls.respond(
            item.session_id, generation, prompt_id, response, kind=kind)
    receipt = await gate_answer(
        authority, actor, ref, generation, prompt_id, response, kind,
        lambda: authority.with_running_generation_async(item.session_id, generation, respond))
    return receipt['status'] == 'resolved'


async def _batch(authority, actor, item, reply):
    from gateway.session_server_requests import lock_answer, owned_by
    authority.authorize(actor, SessionRef(authority.profile_id, item.session_id), 'session:respond')
    remaining = lock_answer(item.target['request_id'], item.target['qid'], _on_card(item, reply),
                            session_ok=lambda session_id, events: owned_by(authority, session_id, events))
    return remaining is not None


async def _lost(authority, actor, item, _reply):
    await authority.resolve_unknown(actor, SessionRef(authority.profile_id, item.session_id),
                                    item.target['admission_id'], item.target['generation'])
    return True


async def _card(authority, actor, item, reply):
    """The answer is a comment on the card, which then runs again."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing, write_txn
    if 'session:control' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')

    def unblock():
        # One write: the card still asks this question, and nobody runs it before the answer is on it.
        with connect_closing(board=item.target['board']) as conn, write_txn(conn):
            task = kb.get_task(conn, item.target['task_id'])
            block = current_block(conn, item.target['task_id'])
            if (task is None or task.status != 'blocked' or (block.id if block else None) != item.target['block_id']
                    or not kb.unblock_task(conn, task.id, allow_loop_parked=True)):
                return False
            kb.add_comment(conn, task.id, 'user', reply[0])
            return True
    return await asyncio.to_thread(unblock)


_ANSWER = {'kept': _kept, 'prompt': _prompt, 'batch': _batch, 'lost': _lost, 'card': _card}
# Kinds whose answer is one of the offered choices and nothing else.
_CLOSED_CHOICES = frozenset({APPROVAL, LOST_TURN})


def _typed(choices: list[str], multi_select: bool, text: str) -> list[str] | None:
    """What *text* typed after a command means as the answer to a question: the options it names by number or
    label, else the text itself. None when it is only numbers and they name no option."""
    picked = _named_choices([str(c).strip() for c in choices], text)
    if picked and (multi_select or len(picked) == 1):
        return picked
    stripped = str(text).strip()
    return None if choices and re.fullmatch(r"-?\d+(?:[\s,]+-?\d+)*", stripped) else [stripped]


def _named_choices(choices: list[str], text: str) -> list[str]:
    """The choices *text* lists, by number or label, apart by commas or spaces; [] when any part is neither.
    A label may hold commas itself, and a number is the option's number before it is a label."""
    names = [(strip_recommended(c).casefold(), c) for c in choices]
    names = sorted((n for n in names if not n[0].isdigit()), key=lambda n: -len(n[0])) + \
        [(str(at), c) for at, c in enumerate(choices, 1)] + [n for n in names if n[0].isdigit()]
    rest, picked = strip_recommended(text).casefold(), []
    while rest:
        found = next(((name, c) for name, c in names if name and re.match(re.escape(name) + r"(?=[\s,]|$)", rest)), None)
        if found is None:
            return []
        rest = rest[len(found[0]):].lstrip(" ,\t\r\n")
        if found[1] not in picked:
            picked.append(found[1])
    return picked


def _read(item, typed, picks, text) -> list[str] | None:
    """The answer to *item*, or None when it is none it takes. *typed* followed a command, so a number means
    that option; *picks* are options as listed and *text* is the person's own words, both as they are."""
    picks, text = list(picks or ()), (text or '').strip()
    if typed is not None:
        typed = typed.strip()
        if item.kind in _CLOSED_CHOICES:
            picks = [typed.lower()]
        else:
            reply = _typed(list(item.choices), item.multi_select, typed) if typed else None
            return reply and [strip_recommended(part) for part in reply]
    if any(pick not in item.choices for pick in picks) or (item.kind in _CLOSED_CHOICES and text):
        return None
    reply = [strip_recommended(choice) for choice in item.choices if choice in picks] + ([text] if text else [])
    return reply if len(reply) == 1 or (reply and item.multi_select) else None


def _ended(store, item_id, refusal):
    """What became of an id the list no longer shows. Someone who could not have answered it is not told."""
    record = next((r for r in questions.records(store) if r['id'] == item_id), None)
    if record is None:
        return {'status': GONE}
    if refusal is not None:
        try:
            refusal(closed_item(record), None)
        except NotYours:
            return {'status': GONE}
    if record['state'] == questions.ANSWERED:
        return {'status': ALREADY, 'answer': record['answer']}
    return {'status': IN_CHAT if record['state'] == questions.IN_CHAT else GONE}


async def find(authority, item_id):
    listed = await asyncio.to_thread(items, authority)
    return next((item for item in listed if item.id == item_id), None)


async def answer(authority, actor, item_id, typed=None, *, picks=None, text=None, refusal=None) -> dict:
    """Answer the item *item_id* (:func:`_read`): ``{status, answer?, choices?}``. *refusal*
    ``(item, answer)`` raises :class:`NotYours` when this person may not answer it. One answer at a time per item, so of two
    people answering together the second is shown the first answer."""
    from gateway.session_authority import keyed_turn
    store = authority_persistence(authority)
    async with keyed_turn(_turns, (authority.profile_id, item_id)):
        item = await find(authority, item_id)
        if item is None:
            return await asyncio.to_thread(_ended, store, item_id, refusal)
        reply = _read(item, typed, picks, text)
        if refusal is not None:
            refusal(item, reply[0] if reply else None)
        if not reply:
            return {'status': SEE_CHAT if item.see_chat else INVALID, 'choices': list(item.choices)}
        if not await _ANSWER[item.source](authority, actor, item, reply):
            return await asyncio.to_thread(_ended, store, item_id, refusal)
        if item.source in ('prompt', 'batch') and item.kind != APPROVAL:
            await asyncio.to_thread(questions.note_answered, store, item, questions.shown(reply))
        return {'status': ANSWERED, 'answer': questions.shown(reply)}


async def dismiss(authority, actor, item_id, *, refusal=None) -> dict:
    """Drop a kept question without answering it: its chat is told nothing. Everything else is answered on
    its own terms (an approval has ``deny``, a lost turn ``discard``)."""
    from gateway.session_authority import keyed_turn
    store = authority_persistence(authority)
    async with keyed_turn(_turns, (authority.profile_id, item_id)):
        item = await find(authority, item_id)
        if item is None:
            return await asyncio.to_thread(_ended, store, item_id, refusal)
        if refusal is not None:
            refusal(item, None)
        if item.source != 'kept':
            return {'status': INVALID, 'choices': list(item.choices)}
        authority.authorize(actor, SessionRef(authority.profile_id, item.session_id), 'session:respond')
        state = await asyncio.to_thread(questions.close, store, item.target['record'], questions.DISMISSED)
        if state != questions.DISMISSED:
            return await asyncio.to_thread(_ended, store, item_id, refusal)
        return {'status': DISMISSED}
