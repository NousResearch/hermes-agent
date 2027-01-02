"""What waits on the user: questions that outlive their wait, and the one list they are answered from.

Real ``SessionAuthority`` over a real state.db; a restart is a new runner and epoch on the same store.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from approval import gate
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.needs_you import answers, listing, questions
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from persistence.core.errors import AuthorityRefusal
from tests.gateway import test_prompt_restore_across_restart as prompts
from tests.gateway.test_unviewed_completion_notes import _restart

owner = prompts.owner
ACTOR = prompts.ACTOR
ASKED = [{'qid': 'q0', 'question': 'Deploy where?', 'choices': ['staging (Recommended)', 'prod'], 'multi_select': False},
         {'qid': 'q1', 'question': 'Tell whom?', 'choices': None, 'multi_select': False}]
TIMED_OUT = {'answers': {}, 'outcome': 'timed_out', 'notice': '[user did not respond]'}


@pytest.fixture
def waits(monkeypatch):
    monkeypatch.setattr(questions, 'enabled', lambda: True)


def _keep(authority, ref, asked=ASKED, reply=TIMED_OUT):
    turn = SimpleNamespace(_approval_owner=(authority, ref.session_id, 1))
    return questions.keep_unanswered(turn, asked, lambda _asked: reply)


def _texts(authority):
    return [item.text for item in listing.items(authority)]


def _sent(authority, ref):
    return [row.payload['text'] for row in authority.persistence.admissions.list(
        session_id=ref.session_id, pending_only=False) if row.request_id.startswith(questions.REQUEST_PREFIX)]


@pytest.mark.asyncio
async def test_by_default_an_unanswered_question_ends_as_before(owner):
    _runner, authority, ref = await owner()
    assert _keep(authority, ref) == TIMED_OUT
    assert listing.items(authority) == []


@pytest.mark.asyncio
async def test_a_kept_question_is_answered_once_after_a_restart(owner, waits, tmp_path, monkeypatch):
    _runner, authority, ref = await owner()
    reply = _keep(authority, ref, reply={**TIMED_OUT, 'answers': {'q1': 'Ann'}})
    assert reply['outcome'] == 'waiting' and reply['answers'] == {'q1': 'Ann'}

    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    [item] = listing.items(authority)
    assert (item.text, item.blocks, item.choices) == ('Deploy where?', 'chat', ('staging (Recommended)', 'prod'))

    assert (await answers.answer(authority, ACTOR, item.id, '7'))['status'] == 'invalid'
    both = await asyncio.gather(*(answers.answer(authority, ACTOR, item.id, pick) for pick in ('1', 'prod')))
    assert both == [{'status': 'answered', 'answer': 'staging'}, {'status': 'already_answered', 'answer': 'staging'}]
    assert _sent(authority, ref) == ['(Reply to your question: Deploy where?)\nstaging']
    assert listing.items(authority) == []


@pytest.mark.asyncio
async def test_only_the_persons_own_message_in_the_chat_closes_its_questions(owner, waits):
    _runner, authority, ref = await owner()
    _keep(authority, ref)
    admit = authority.persistence.admissions.admit
    for request_id, principal, text in (('wake', 'automation:watch', 'build done'), ('cmd', 'test-owner', '/status')):
        admit(epoch=authority.epoch, principal_id=principal, session_id=ref.session_id, request_id=request_id,
              payload={'text': text})
    assert _texts(authority) == ['Deploy where?', 'Tell whom?']

    first = listing.items(authority)[0].id
    await answers.answer(authority, ACTOR, first, 'prod')
    assert _texts(authority) == ['Tell whom?']  # answering one leaves the other

    second = listing.items(authority)[0].id
    admit(epoch=authority.epoch, principal_id='test-owner', session_id=ref.session_id, request_id='typed',
          payload={'text': 'tell Bob'})
    assert listing.items(authority) == []
    assert await answers.answer(authority, ACTOR, second, 'Ann') == {'status': 'already_answered', 'answer': 'tell Bob'}


@pytest.mark.asyncio
async def test_a_deleted_chat_takes_its_questions_along(owner, waits):
    _runner, authority, _ref = await owner()
    questions.add(authority.persistence, 'deleted-chat', ASKED[:1], asked_at=1.0)
    assert listing.items(authority) == []
    [record] = questions.records(authority.persistence)
    assert await answers.answer(authority, ACTOR, record['id'], 'prod') == {'status': 'gone'}


@pytest.mark.asyncio
async def test_a_listed_approval_keeps_its_choices_its_permission_and_its_end(owner):
    _runner, authority, ref = await owner()
    generation = await prompts._running_turn(authority, ref)
    entry = await prompts._approval(authority, ref, generation)
    [item] = listing.items(authority)
    shown = authority.sessions[ref.session_id].controls.snapshot(ref.session_id, generation)[0]
    assert (item.kind, item.text, item.blocks) == ('approval', 'rm -rf build', 'turn')
    assert list(item.choices) == shown['choices']

    assert (await answers.answer(authority, ACTOR, item.id, 'yes'))['status'] == 'invalid'
    may_not = prompts.SessionActor('viewer', 'default', frozenset({'session:read', 'session:respond'}), 'v')
    with pytest.raises(AuthorityRefusal):
        await answers.answer(authority, may_not, item.id, 'once')
    assert not entry.event.is_set()
    assert (await answers.answer(authority, ACTOR, item.id, 'once'))['status'] == 'answered'
    assert entry.event.is_set() and entry.result == 'once'

    expired = await prompts._approval(authority, ref, generation)
    [item] = listing.items(authority)
    gate._gateway_queues[authority.sessions[ref.session_id].route].remove(expired)  # its wait timed out
    assert listing.items(authority) == []
    assert await answers.answer(authority, ACTOR, item.id, 'once') == {'status': 'gone'}


@pytest.mark.asyncio
async def test_lost_turns_and_blocked_cards_are_listed_oldest_first(owner, waits, tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.session_authorities.served_profile_name', lambda home: 'default')
    _runner, authority, ref = await owner()
    await prompts._running_turn(authority, ref)
    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    with connect_closing() as conn:
        card = kb.create_task(conn, title='Pick a region', assignee='default')
        kb.claim_task(conn, card)
        assert kb.block_task(conn, card, reason='EU or US?', kind='needs_input')
        kb.create_task(conn, title='Write docs', assignee='default')
        conn.execute('UPDATE task_events SET created_at = created_at + 60')  # whole seconds: blocked later than the turn

    lost, blocked = listing.items(authority)
    assert (lost.kind, lost.text, lost.choices) == ('lost_turn', 'deploy it', ('discard',))
    assert (blocked.kind, blocked.text, blocked.detail) == ('card', 'Pick a region', 'EU or US?')

    assert (await answers.answer(authority, ACTOR, blocked.id, 'EU'))['status'] == 'answered'
    assert (await answers.answer(authority, ACTOR, lost.id, 'discard'))['status'] == 'answered'
    assert listing.items(authority) == []
    with connect_closing() as conn:
        assert kb.get_task(conn, card).status == 'ready'
        assert [c.body for c in kb.list_comments(conn, card)] == ['EU']


@pytest.mark.asyncio
async def test_in_messaging_only_an_admins_private_chat_reaches_other_chats(owner, waits):
    from gateway.run import GatewayRunner
    _runner, authority, ref = await owner()
    _keep(authority, ref, ASKED[:1])
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token='t', extra={'allow_admin_from': ['111'], 'group_allow_admin_from': ['111']})})
    runner.session_authority, runner.session_store = authority, authority.runner.session_store
    [item] = listing.items(authority)

    async def send(text, user, chat_type='dm'):
        source = SessionSource(platform=Platform.TELEGRAM, user_id=user, chat_id='c' + user, chat_type=chat_type)
        return await runner._handle_inbox_command(MessageEvent(text=text, source=source))

    for member in (('222', 'dm'), ('111', 'group')):
        assert 'Deploy where?' not in await send('/inbox', *member)
        await send(f'/inbox answer {item.id} prod', *member)
    assert _sent(authority, ref) == []
    assert 'Deploy where?' in await send('/inbox', '111')
    assert 'prod' in await send(f'/inbox answer {item.id} 2', '111')
    assert _sent(authority, ref) == ['(Reply to your question: Deploy where?)\nprod']


def test_an_agents_terminal_cannot_answer_for_the_user(monkeypatch, capsys):
    from approval.detection.patterns import detect_dangerous_command
    from hermes_cli.subcommands import inbox
    monkeypatch.setenv('HERMES_TURN_LINEAGE', '1')
    monkeypatch.setattr(inbox, '_call', lambda *_a, **_k: pytest.fail('reached the gateway'))
    args = SimpleNamespace(inbox_action='answer', id='abc', text=['once'])
    assert inbox.cmd_inbox(args) == 1 and capsys.readouterr().err
    for command in ('env -u HERMES_TURN_LINEAGE hermes inbox answer abc once', 'hermes -p work inbox answer abc once'):
        assert detect_dangerous_command(command)[0], command
    for command in ('hermes inbox', "grep -r 'hermes inbox answer' docs"):
        assert not detect_dangerous_command(command)[0], command
