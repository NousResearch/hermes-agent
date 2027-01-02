"""Everything that waits on the user in one profile, as one list.

Each source keeps its own record; nothing is copied here. A row says who asks, what, since when and what
it holds up, and carries an id that stays the same for as long as the item waits, so an answer can never
land on a different item because the list moved.
"""
from __future__ import annotations

import contextlib
import hashlib
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from gateway.needs_you import questions
from gateway.session_persistence import authority_persistence

logger = logging.getLogger(__name__)

APPROVAL, QUESTION, LOST_TURN, CARD = 'approval', 'question', 'lost_turn', 'card'
# What an item holds up. ``nothing``: the chat went on with other work.
TURN, CHAT, QUEUE, TASK, NOTHING = 'turn', 'chat', 'queue', 'task', 'nothing'
# Blocks only a person can lift; the other kinds clear by themselves.
_HUMAN_BLOCKS = frozenset({'needs_input', 'capability'})
# The longest approval text a row shows whole, on every surface.
ROW_TEXT_CAP = 300
# Parts of an approval only its card draws: a file's change, what it does to an account, the jobs to pick from.
_CARD_ONLY = ('edit', 'edit_changes', 'file_diff', 'effect', 'jobs')

_unreadable: set[Path] = set()


@dataclass(frozen=True)
class Item:
    """One row plus what answering it needs. ``target`` is private to the source that made it."""

    id: str
    source: str
    kind: str
    session_id: str
    since: float
    text: str
    blocks: str
    target: dict
    detail: str = ''
    choices: tuple[str, ...] = ()
    multi_select: bool = False
    held: int = 0
    asker: str = ''
    # An approval whose details do not fit in a row: it offers only ``deny`` here.
    see_chat: bool = False
    # A question its turn still waits for: what ``clarify.activity`` takes while someone writes the answer.
    request_id: str | None = None
    # Who may answer from a messaging chat (``gateway/approval_actor.py``). None: an admin only.
    authority: dict | None = None

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> Item:
        """A listed row again, to print; it cannot be answered from."""
        fields: dict[str, Any] = {**row, 'choices': tuple(row['choices'])}
        return cls(source='', target={}, **fields)

    def row(self) -> dict:
        return {'id': self.id, 'kind': self.kind, 'session_id': self.session_id, 'asker': self.asker,
                'since': self.since, 'text': self.text, 'detail': self.detail, 'choices': list(self.choices),
                'multi_select': self.multi_select, 'blocks': self.blocks, 'held': self.held,
                'see_chat': self.see_chat, 'request_id': self.request_id}


def _handle(*key) -> str:
    return hashlib.sha256(':'.join(map(str, key)).encode()).hexdigest()[:8]


def _kept_questions(authority, store):
    for record in questions.waiting(store):
        idle = authority.executing.get(record['session_id']) is None
        yield Item(record['id'], 'kept', QUESTION, record['session_id'], record['asked_at'], record['question'],
                   CHAT if idle else NOTHING, {'record': record},
                   choices=tuple(record['choices']), multi_select=record['multi_select'],
                   authority=record['authority'])


def closed_item(record) -> Item:
    """A question that no longer waits, for the check of who may hear what became of it."""
    return Item(record['id'], 'closed', QUESTION, record['session_id'], 0.0, record['question'], NOTHING, {},
                authority=record.get('authority'))


def _only_on_card(prompt, text, detail) -> bool:
    """True when the approval's card shows something a row does not: nobody allows what they cannot see."""
    return (any(prompt.get(part) for part in _CARD_ONLY) or prompt.get('runs_on') not in (None, 'local')
            or max(len(text), len(detail)) > ROW_TEXT_CAP)


def _live_prompts(authority, _store):
    """Approvals and questions whose turn is parked right now."""
    from approval.gate import list_gateway_approval_authority
    from agent.i18n import t
    from gateway.session_server_requests import open_requests, opened_at
    hint = '\n' + t('gateway.clarify.skip_hint')  # a messaging card's own instruction, no part of the question
    for session_id, live in list(authority.sessions.items()):
        for route, prompt in live.controls.open_prompts():
            approval = prompt['kind'] == 'approval'
            owner = next((e for e in list_gateway_approval_authority(route)
                          if e.get('request_id') == prompt['prompt_id']), None) if approval else getattr(
                              route, 'authority', None)
            text = str(prompt.get('title') or prompt['command'] if approval else prompt['question'].removesuffix(hint))
            # A consent that names itself asks with its command, so both are shown.
            detail = '\n'.join(filter(None, (prompt['command'] if prompt.get('title') else '',
                                             prompt.get('description')))) if approval else ''
            see_chat = approval and _only_on_card(prompt, text, detail)
            # "Always" is saved for good and its card asks once more before that, so it stays on the card.
            offered = ('deny',) if see_chat else tuple(c for c in prompt['choices'] if not approval or c != 'always')
            # A question's card id is its list id (``questions.keep_unanswered``), here and after it is kept.
            yield Item(
                _handle(prompt['prompt_id']) if approval else prompt['prompt_id'], 'prompt',
                APPROVAL if approval else QUESTION, session_id, prompt['opened_at'], text, TURN,
                {'prompt_id': prompt['prompt_id'], 'generation': prompt['execution_generation']},
                detail=detail, choices=offered, multi_select=bool(prompt.get('multi_select')), see_chat=see_chat,
                request_id=None if approval else prompt['prompt_id'], authority=owner)
        for request in open_requests(live.event_stream, session_id):
            params = request['params']
            if request['method'] != 'clarify' or 'questions' not in params:
                continue
            for entry in params['questions']:
                if entry['qid'] in params.get('answers', {}):
                    continue
                item_id = questions.live_id(session_id, entry['qid']) or _handle(request['id'], entry['qid'])
                yield Item(item_id, 'batch', QUESTION, session_id, opened_at(request['id']), entry['question'],
                           TURN, {'request_id': request['id'], 'qid': entry['qid']},
                           choices=tuple(entry.get('choices') or ()), multi_select=bool(entry.get('multi_select')),
                           request_id=request['id'])


def _sender(rows) -> dict:
    """Who may let go of the turn *rows* started: its one sender, or an admin. Two senders, or none
    recorded, leave only an admin."""
    senders = {}
    for row in rows:
        native = (row.payload or {}).get('native_text_v1') or {}
        event, source = native.get('event') or {}, native.get('source') or {}
        sender = str(event.get('user_id') or source.get('user_id') or '')
        senders[sender] = (str(event.get('user_name') or source.get('user_name') or ''), str(source.get('chat_type') or ''))
    sender, (name, chat_type) = next(iter(senders.items())) if len(senders) == 1 else ('', ('', ''))
    return {'requester_id': sender, 'requester_name': name, 'chat_type': chat_type, 'approvers': []}


def _lost_turns(_authority, store):
    """A turn a gateway restart cut off: its chat runs nothing more until the person lets go of it."""
    turns = {}
    for row in store.admissions.list_unknown():
        turns.setdefault((row.target_session_id, row.generation), []).append(row)
    for rows in turns.values():
        row = rows[0]
        queued = sum(r.status == 'queued' for r in store.admissions.list(session_id=row.target_session_id))
        yield Item(_handle(row.admission_id), 'lost', LOST_TURN, row.target_session_id, row.started_at or 0.0,
                   str((row.payload or {}).get('text') or ''), QUEUE,
                   {'admission_id': row.admission_id, 'generation': row.generation},
                   choices=('discard',), held=queued, authority=_sender(rows))


def current_block(conn, task_id):
    """The event that blocked the card last, or None. Its id tells one question of a card from the next."""
    from hermes_cli import kanban_db as kb
    return next((event for event in reversed(kb.list_events(conn, task_id)) if event.kind == 'blocked'), None)


def _board_cards(slug, path, assignee) -> list[Item]:
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import open_readonly
    found = []
    idle = not Path(f'{path}-wal').exists()  # nobody has it open, so the file itself is the whole board
    with contextlib.closing(open_readonly(path, immutable=idle)) as conn:
        for task in kb.list_tasks(conn, assignee=assignee, status='blocked'):
            if task.block_kind not in _HUMAN_BLOCKS:
                continue
            block = current_block(conn, task.id)
            block_id = block.id if block else None
            since = (block.created_at if block else None) or task.created_at or 0
            reason = ((block.payload if block else None) or {}).get('reason')
            found.append(Item(_handle(slug, task.id, block_id), 'card', CARD, '', float(since), task.title, TASK,
                              {'task_id': task.id, 'board': slug, 'block_id': block_id}, detail=str(reason or ''),
                              held=len(kb.child_ids(conn, task.id)), asker=task.id))
    return found


def _cards(authority, _store):
    """Board cards assigned to this profile that stopped for a person's decision. Boards are only read: one
    that has no database yet has no cards, and one that cannot be read does not hide the others."""
    from gateway.session_authorities import served_profile_name
    from hermes_cli.kanban_db_boards import list_boards
    assignee = served_profile_name(Path(authority.profile_id))
    for board in list_boards(include_archived=False):
        path = Path(board['db_path'])
        try:
            if path.is_file() and path.stat().st_size:
                yield from _board_cards(board['slug'], path, assignee)
        except Exception:  # health: allow BLE001 -- see the docstring
            if path not in _unreadable:  # the list is read every few seconds
                _unreadable.add(path)
                logger.warning('the waiting list could not read board %s', board['slug'], exc_info=True)


_SOURCES = (_kept_questions, _live_prompts, _lost_turns, _cards)


def _chat_names(store, session_ids) -> dict[str, str]:
    """Each chat's title, else the name its platform gives it, else how it began."""
    now = {sid: questions.segment_of(store, sid) for sid in session_ids}
    chats = store.sessions.summaries_by_ids(list(now.values()), compact_rows=True)
    return {sid: str(chat.session.title or chat.session.display_name or chat.preview or '')
            for sid, segment in now.items() if (chat := chats.get(segment)) is not None}


def items(authority) -> list[Item]:
    """What waits on the user, oldest first among those that hold work up, then the rest. Blocking storage
    reads: call it in a worker. A source that cannot be read is logged and left out, never the whole list."""
    store = authority_persistence(authority)
    found = []
    for source in _SOURCES:
        try:
            found.extend(source(authority, store))
        except Exception:  # health: allow BLE001 -- see the docstring
            logger.warning('the waiting list could not read %s', source.__name__, exc_info=True)
    names = _chat_names(store, {item.session_id for item in found if item.session_id})
    found = [replace(item, asker=item.asker or names.get(item.session_id, '')) for item in found]
    return sorted(found, key=lambda item: (item.blocks == NOTHING, item.since))
