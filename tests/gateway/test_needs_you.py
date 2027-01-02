"""What waits on the user: questions that outlive their wait, and the one list they are answered from.

Real ``SessionAuthority`` over a real state.db; a restart is a new runner and epoch on the same store.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from approval import gate
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.needs_you import answers, chat_command, listing, questions
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from persistence.core.errors import AuthorityRefusal
from tests.gateway import test_prompt_restore_across_restart as prompts
from tests.gateway.test_unviewed_completion_notes import _restart
from tests.waiting import async_wait_until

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


def _admit(authority, ref, text, principal='test-owner', **payload):
    """A message that reached the chat; returns its request id."""
    request_id = f'typed-{len(authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False))}'
    authority.persistence.admissions.admit(epoch=authority.epoch, principal_id=principal, session_id=ref.session_id,
                                           request_id=request_id, payload={'text': text, **payload})


async def _wire(authority, **params):
    """``inbox.answer`` as a client sends it."""
    from gateway.session_inbox import answer_waiting
    return await answer_waiting(SimpleNamespace(authority=authority, actor=ACTOR), None, params)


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
async def test_a_message_closes_the_only_waiting_question_and_none_of_several(owner, waits):
    _runner, authority, ref = await owner()
    _keep(authority, ref)
    _admit(authority, ref, 'make it green')  # two wait: nobody can tell which one this answers
    assert _texts(authority) == ['Deploy where?', 'Tell whom?']
    first, second = (item.id for item in listing.items(authority))
    assert (await answers.answer(authority, ACTOR, first, 'prod'))['status'] == 'answered'
    assert _texts(authority) == ['Tell whom?'], 'what was written while two waited closes neither later'

    _admit(authority, ref, 'build done', principal='automation:watch')
    _admit(authority, ref, '/status')
    _admit(authority, ref, '', attachments=[{'path': '/x.png', 'mime': 'image/png'}])
    assert _texts(authority) == ['Tell whom?']

    _admit(authority, ref, 'tell Bob')
    assert listing.items(authority) == []
    assert await answers.answer(authority, ACTOR, second, 'Ann') == {'status': 'in_chat'}
    assert _sent(authority, ref) == ['(Reply to your question: Deploy where?)\nprod']


@pytest.mark.asyncio
async def test_what_is_said_to_a_live_question_does_not_close_an_older_one(owner, waits):
    _runner, authority, ref = await owner()
    _keep(authority, ref, ASKED[:1])
    turn = SimpleNamespace(_approval_owner=(authority, ref.session_id, 1))

    def cancelled_by_a_message(_asked):
        _admit(authority, ref, 'never mind, tell Ann')
        assert _texts(authority) == ['Deploy where?']
        return {'answers': {}, 'outcome': 'cancelled'}
    questions.keep_unanswered(turn, ASKED[1:], cancelled_by_a_message)
    assert _texts(authority) == ['Deploy where?']

    _admit(authority, ref, 'prod it is')  # this one came while it was the only one, and its turn asks again
    _keep(authority, ref, ASKED[1:])
    assert _texts(authority) == ['Tell whom?']


@pytest.mark.asyncio
async def test_a_reset_closes_what_was_asked_before_it_and_nothing_asked_after(owner, waits):
    _runner, authority, ref = await owner()
    _keep(authority, ref, ASKED[:1])
    [before] = listing.items(authority)
    db = authority.persistence
    root = db.bindings.receipt(ref.session_id).current_target
    db.bindings.reset_target(epoch=authority.epoch, parent_session_id=root,
                             entry=dict(db.bindings.receipt(ref.session_id).entry, session_id='after-reset'))
    assert listing.items(authority) == []

    _keep(authority, ref, ASKED[:1])  # the same words again, in the new transcript
    [after] = listing.items(authority)
    assert await answers.answer(authority, ACTOR, before.id, 'prod') == {'status': 'gone'}
    assert (await answers.answer(authority, ACTOR, after.id, 'prod'))['status'] == 'answered'


@pytest.mark.asyncio
async def test_questions_with_the_same_words_are_told_apart(owner, waits, monkeypatch):
    _runner, authority, ref = await owner()
    same = [{'qid': f'q{n}', 'question': 'Which region?', 'choices': choices, 'multi_select': False}
            for n, choices in enumerate((['Paris', 'Berlin'], ['Tokyo', 'Seoul']))]
    live = []

    def ask(_asked):
        frame = {'id': 'srq-1', 'method': 'clarify', 'params': {'questions': same}}
        with monkeypatch.context() as patch:
            patch.setattr('gateway.session_server_requests.open_requests', lambda *_a: [frame])
            live.extend(item.id for item in listing.items(authority))
        return TIMED_OUT
    questions.keep_unanswered(SimpleNamespace(_approval_owner=(authority, ref.session_id, 1)), same, ask)
    kept = listing.items(authority)
    assert [item.id for item in kept] == live and len(set(live)) == 2

    assert await answers.answer(authority, ACTOR, live[1], '2') == {'status': 'answered', 'answer': 'Seoul'}
    [left] = listing.items(authority)
    assert left.choices == ('Paris', 'Berlin')
    _keep(authority, ref, same[:1])  # asked again later
    assert len({item.id for item in listing.items(authority)} | {live[1]}) == 3


@pytest.mark.asyncio
async def test_picks_and_own_words_arrive_as_they_were_given(owner, waits):
    _runner, authority, ref = await owner()
    days = {'qid': 'q0', 'question': 'Days?', 'choices': ['7', '30', '90'], 'multi_select': False}
    cities = {'qid': 'q0', 'question': 'Cities?', 'choices': ['New York, NY (Recommended)', 'Portland, OR', 'Boston, MA'],
              'multi_select': True}

    async def given(question, **reply):
        _keep(authority, ref, [question])
        [item] = listing.items(authority)
        assert (await _wire(authority, id=item.id, **reply))['status'] == 'answered', reply
        return _sent(authority, ref)[-1].split('\n', 1)[1]
    assert await given(days, text='1') == '1'
    assert await given(days, picks=['30']) == '30'
    assert await given(days, answer='1') == '7'  # after a command a number is the option's number
    both = '- New York, NY\n- Boston, MA'
    assert await given(cities, picks=['New York, NY (Recommended)', 'Boston, MA']) == both
    assert await given(cities, picks=['Boston, MA'], text='Rome, IT') == '- Boston, MA\n- Rome, IT'
    for typed in ('1, 3', '1 3', 'New York, NY, Boston, MA', 'new york, ny Boston, MA'):
        assert await given(cities, answer=typed) == both, typed
    assert await given(cities, answer='none of them, really') == 'none of them, really'


@pytest.mark.asyncio
async def test_a_live_question_gets_what_its_card_would_send(owner, monkeypatch):
    _runner, authority, _ref = await owner()
    cities = {'qid': 'q0', 'question': 'Cities?', 'choices': ['New York, NY', 'Boston, MA'], 'multi_select': True}
    locked = []
    monkeypatch.setattr('gateway.session_server_requests.open_requests', lambda *_a: [
        {'id': 'srq-1', 'method': 'clarify', 'params': {'questions': [cities]}}])
    monkeypatch.setattr('gateway.session_server_requests.lock_answer',
                        lambda _request, _qid, answer, **_k: locked.append(answer) or [])
    for reply in ({'picks': ['New York, NY', 'Boston, MA']}, {'text': '1'}):
        [item] = listing.items(authority)
        assert (await _wire(authority, id=item.id, **reply))['status'] == 'answered'
    assert locked == ['["New York, NY", "Boston, MA"]', '["1"]']


@pytest.mark.asyncio
async def test_a_deleted_chat_takes_its_questions_along(owner, waits):
    _runner, authority, _ref = await owner()
    questions.add(authority.persistence, 'deleted-chat', [{**ASKED[0], 'ask_id': 'gone-1'}], asked_at=1.0)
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
    assert list(item.choices) == [c for c in shown['choices'] if c != 'always'], 'saving it for good stays on the card'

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
@pytest.mark.parametrize('extra', [
    {'edit': {'path': 'a.py'}, 'edit_changes': [['a.py', 'x', 'y']]}, {'file_diff': {'path': 'AGENTS.md', 'diff': '-a\n+b'}},
    {'runs_on': 'device'}, {'command': 'echo ' + 'a' * 300}])
async def test_an_approval_a_row_cannot_show_in_full_is_only_denied_from_it(owner, extra):
    _runner, authority, ref = await owner()
    generation = await prompts._running_turn(authority, ref)
    live = authority.sessions[ref.session_id]
    data = {'command': 'Edit a.py', 'description': 'Approve proposed file change', 'request_id': 'r1', **extra}
    entry = prompts._ApprovalEntry(data)
    gate._gateway_queues.setdefault(live.route, []).append(entry)
    live.controls.register(ref.session_id, live.route, generation, entry.data)
    [item] = listing.items(authority)
    assert item.choices == ('deny',) and item.row()['see_chat'] is True
    assert 'Allow it in its chat' in chat_command.render([item])

    told = await answers.answer(authority, ACTOR, item.id, 'once')
    assert told == {'status': 'see_chat', 'choices': ['deny']} and 'Allow it in its chat' in chat_command.outcome_text(told)
    assert not entry.event.is_set()
    assert (await answers.answer(authority, ACTOR, item.id, 'deny'))['status'] == 'answered'
    assert entry.result == 'deny'


@pytest.mark.asyncio
async def test_a_consent_shows_what_it_asks_and_not_only_its_title(owner):
    _runner, authority, ref = await owner()
    generation = await prompts._running_turn(authority, ref)
    live = authority.sessions[ref.session_id]
    entry = prompts._ApprovalEntry({'command': 'Send the report to ann@example.com?', 'description': 'mail server',
                                    'title': 'A server asks', 'request_id': 'r1'})
    gate._gateway_queues.setdefault(live.route, []).append(entry)
    live.controls.register(ref.session_id, live.route, generation, entry.data)
    [item] = listing.items(authority)
    assert (item.text, item.detail) == ('A server asks', 'Send the report to ann@example.com?\nmail server')
    assert 'once' in item.choices


@pytest.fixture
def board(monkeypatch, tmp_path):
    """Blocks a card of the default profile; returns ``block(reason, card=None)``."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.session_authorities.served_profile_name', lambda home: 'default')

    def block(reason, card=None, slug=None, kind='needs_input'):
        with connect_closing(board=slug) as conn:
            card = card or kb.create_task(conn, title='Pick a region', assignee='default')
            kb.claim_task(conn, card)
            assert kb.block_task(conn, card, reason=reason, kind=kind)
        return card
    return block


@pytest.mark.asyncio
async def test_an_old_answer_does_not_land_on_a_cards_next_question(owner, board, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing
    _runner, authority, _ref = await owner()
    card = board('EU or US?')
    [first] = listing.items(authority)
    assert (await answers.answer(authority, ACTOR, first.id, 'EU'))['status'] == 'answered'
    board('May I use the admin account?', card, kind='capability')
    [second] = listing.items(authority)
    assert await answers.answer(authority, ACTOR, first.id, 'EU') == {'status': 'gone'}

    # It was listed before the card moved on: the write itself sees that the question changed.
    async def stale(_authority, _item_id):
        return first
    monkeypatch.setattr(answers, 'find', stale)
    assert await answers.answer(authority, ACTOR, first.id, 'EU') == {'status': 'gone'}
    with connect_closing() as conn:
        assert kb.get_task(conn, card).status == 'blocked'
        assert [c.body for c in kb.list_comments(conn, card)] == ['EU']
    assert [item.id for item in listing.items(authority)] == [second.id]


@pytest.mark.asyncio
async def test_listing_writes_nothing_and_one_broken_board_hides_no_other(owner, board, tmp_path):
    from hermes_cli.kanban_db_boards import create_board
    _runner, authority, _ref = await owner()
    assert listing.items(authority) == [] and not (tmp_path / 'kanban.db').exists()

    create_board('zoo')
    board('Which animal?', slug='zoo')
    (tmp_path / 'kanban.db').write_bytes(b'not a database' * 100)

    def files():
        return {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file() and 'kanban' in str(path)}
    before = files()
    assert [item.detail for item in listing.items(authority)] == ['Which animal?']
    assert files() == before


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
async def test_a_message_admitted_first_keeps_the_inbox_answer_out(owner, waits, monkeypatch):
    _runner, authority, ref = await owner()
    _keep(authority, ref, ASKED[:1])
    [item] = listing.items(authority)

    async def found_just_before(_authority, _item_id):
        _admit(authority, ref, 'staging')
        return item
    with monkeypatch.context() as patch:
        patch.setattr(answers, 'find', found_just_before)
        assert await answers.answer(authority, ACTOR, item.id, 'prod') == {'status': 'in_chat'}
        assert await answers.dismiss(authority, ACTOR, item.id) == {'status': 'in_chat'}
    assert await answers.answer(authority, ACTOR, item.id, 'prod') == {'status': 'in_chat'}
    assert _sent(authority, ref) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('live', [False, True], ids=['kept', 'its turn still waited'])
async def test_a_closed_answer_is_told_only_to_who_could_have_given_it(owner, waits, monkeypatch, live):
    _runner, authority, ref = await owner()
    questions.add(authority.persistence, ref.session_id, [{**ASKED[0], 'ask_id': 'q-alice'}], asked_at=1.0,
                  authority={'requester_id': '222', 'requester_name': 'Alice', 'chat_type': 'group', 'approvers': []})
    _bot, send = _messaging(authority, ref.session_id)
    if live:
        [item] = listing.items(authority)
        questions.close(authority.persistence, item.target['record'], questions.DISMISSED)
        questions.note_answered(authority.persistence, replace(item, id='q-live'), 'prod')
    else:
        assert 'prod' in await send('/inbox answer q-alice prod', '222', 'group')
    name = 'q-live' if live else 'q-alice'
    for verb in (f'answer {name} x', f'dismiss {name}'):
        for outsider in (('333', 'group'), ('333', 'dm')):
            told = await send(f'/inbox {verb}', *outsider)
            assert told == chat_command.outcome_text({'status': 'gone'}), (verb, outsider)
        for insider in ('222', '111'):
            assert 'Already answered: prod' in await send(f'/inbox {verb}', insider, 'group')


@pytest.mark.asyncio
@pytest.mark.parametrize(('outcome', 'notice'), [('timed_out', 'waiting'), ('cancelled', 'expired')])
async def test_only_a_question_that_was_kept_says_it_is_still_open(owner, waits, outcome, notice):
    from agent.i18n import t
    from gateway.run_turn_runner import TurnRunner
    shown = []

    class Cards:
        async def retire_clarify_card(self, _clarify_id, text):
            shown.append(text)
    _runner, authority, ref = await owner()
    turn = object.__new__(TurnRunner)
    turn._approval_owner = (authority, ref.session_id, 1)
    turn._ctx = SimpleNamespace(_status_adapter=Cards())
    retired = []
    turn._schedule = lambda coro, _label: retired.append(coro)
    questions.keep_unanswered(turn, ASKED[:1], lambda _asked: {**TIMED_OUT, 'outcome': outcome},
                              retire=turn._retire_clarify_card)
    await retired[0]
    assert shown == [t(f'gateway.clarify.{notice}')]


@pytest.mark.asyncio
async def test_the_setting_is_read_from_the_config_of_the_profile_that_asks(owner, tmp_path):
    from gateway.run import _profile_runtime_scope
    _runner, authority, ref = await owner()
    work, home = tmp_path / 'profiles' / 'work', tmp_path / 'profiles' / 'home'
    for path, text in ((work, 'agent:\n  clarify_waits: true\n'), (home, 'agent:\n  clarify_timeout: 30\n')):
        path.mkdir(parents=True)
        (path / 'config.yaml').write_text(text, encoding='utf-8')
    with _profile_runtime_scope(home, hydrate_secrets=False):
        assert _keep(authority, ref, ASKED[:1])['outcome'] == 'timed_out'
    assert listing.items(authority) == []
    with _profile_runtime_scope(work, hydrate_secrets=False):
        assert _keep(authority, ref, ASKED[:1])['outcome'] == 'waiting'
    assert _texts(authority) == ['Deploy where?']


@pytest.mark.asyncio
async def test_writing_an_answer_in_the_inbox_renews_the_wait_with_the_chat_closed(owner):
    from approval import clarify_gateway
    from gateway.session_clarify_lock import clarify_activity
    _runner, authority, ref = await owner()
    generation = await prompts._running_turn(authority, ref)
    live = authority.sessions[ref.session_id]
    entry = clarify_gateway.register('ask-1', live.route, 'Deploy where?', ['staging', 'prod'])
    worker = asyncio.create_task(asyncio.to_thread(clarify_gateway.wait_for_response, 'ask-1', 60))
    await async_wait_until(lambda: entry.wait_window is not None, timeout=10)
    live.controls.register_clarify(ref.session_id, generation, entry, timeout_s=60)
    try:
        [item] = listing.items(authority)
        before = entry.wait_window[1]
        assert ACTOR not in live.subscribers.values()
        connection = SimpleNamespace(authority=authority, actor=ACTOR)
        assert await clarify_activity(connection, ref, {'request_id': item.request_id}) == {'status': 'ok'}
        assert entry.wait_window[1] > before
        connection.actor = prompts.SessionActor('reader', 'default', frozenset({'session:read'}), 'r')
        assert await clarify_activity(connection, ref, {'request_id': item.request_id}) == {'status': 'expired'}
    finally:
        clarify_gateway.resolve_gateway_clarify('ask-1', 'prod')
        await worker


def test_the_command_names_its_profile_to_a_gateway_reached_by_url(monkeypatch, tmp_path):
    from contextlib import asynccontextmanager

    from hermes_cli import gateway_client
    from hermes_cli.subcommands.inbox import _call
    asked = []

    @asynccontextmanager
    async def connect():
        async def rpc(method, **params):
            asked.append((method, params.get('profile')))
        yield SimpleNamespace(rpc=rpc)
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / '.hermes' / 'profiles' / 'work'))
    (tmp_path / '.hermes' / 'profiles' / 'work').mkdir(parents=True)
    asyncio.run(_call('inbox.list'))
    monkeypatch.setenv('HERMES_TUI_GATEWAY_URL', 'ws://127.0.0.1:1/api/ws')
    for params in ({}, {'id': 'a', 'answer': '1'}, {'id': 'a', 'dismiss': True}):
        asyncio.run(_call('inbox.answer' if params else 'inbox.list', **params))
    assert asked == [('inbox.list', None), ('inbox.list', 'work'), ('inbox.answer', 'work'), ('inbox.answer', 'work')]


def _messaging(authority, own=None):
    """``/inbox`` from Telegram: 111 is the admin everywhere, and every group chat is the chat *own*."""
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token='t', extra={'allow_admin_from': ['111'], 'group_allow_admin_from': ['111']})})
    runner.session_authority = authority
    runner.session_store = SimpleNamespace(peek_session_id=lambda key: own)
    runner._session_key_for_source = lambda source: 'telegram:group'

    async def send(text, user, chat_type='dm'):
        source = SessionSource(platform=Platform.TELEGRAM, user_id=user, chat_id='c' + user, chat_type=chat_type)
        return await runner._handle_inbox_command(MessageEvent(text=text, source=source))
    return runner, send


@pytest.mark.asyncio
async def test_in_messaging_only_an_admins_private_chat_reaches_other_chats(owner, waits):
    _runner, authority, ref = await owner()
    _keep(authority, ref, ASKED[:1])
    _bot, send = _messaging(authority)
    [item] = listing.items(authority)
    for member in (('222', 'dm'), ('111', 'group')):
        assert 'Deploy where?' not in await send('/inbox', *member)
        await send(f'/inbox answer {item.id} prod', *member)
    assert _sent(authority, ref) == []
    assert 'Deploy where?' in await send('/inbox', '111')
    assert 'prod' in await send(f'/inbox answer {item.id} 2', '111')
    assert _sent(authority, ref) == ['(Reply to your question: Deploy where?)\nprod']


@pytest.mark.asyncio
@pytest.mark.parametrize(('recorded', 'allowed'), [('222', {'222', '111'}), (None, {'111'})])
async def test_a_cut_off_turn_is_let_go_by_its_sender_or_an_admin(owner, waits, tmp_path, monkeypatch, recorded, allowed):
    for user in ('333', '222', '111'):
        home = tmp_path / user
        home.mkdir()
        _runner, authority, ref, _actor = await prompts._local(home, monkeypatch)
        native = {'native_text_v1': {'event': {'user_id': recorded}, 'source': {'chat_type': 'group'}}} if recorded else {}
        _admit(authority, ref, 'deploy it', **native)
        authority.persistence.admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
        _runner, authority = await _restart(home, monkeypatch, authority)
        [item] = listing.items(authority)
        _bot, send = _messaging(authority, ref.session_id)
        await send(f'/inbox answer {item.id} discard', user, 'group')
        assert (listing.items(authority) == []) is (user in allowed), user


@pytest.mark.asyncio
async def test_an_item_that_records_nobody_is_an_admins_to_answer(owner, waits):
    _runner, authority, ref = await owner()
    questions.add(authority.persistence, ref.session_id, [{**ASKED[0], 'ask_id': 'nobody'}], asked_at=1.0)
    _bot, send = _messaging(authority, ref.session_id)
    [item] = listing.items(authority)
    await send(f'/inbox answer {item.id} prod', '333', 'group')
    assert _sent(authority, ref) == []
    await send(f'/inbox answer {item.id} prod', '111', 'group')
    assert len(_sent(authority, ref)) == 1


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
