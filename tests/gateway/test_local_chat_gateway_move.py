"""A named profile's local chats continue when the profile moves between its own gateway and the host's.

Alone, a gateway keys every chat ``agent:main:...``; the host's multiplexing gateway keys the same
profile's ``agent:<profile>:...``. Both serve the profile's one ``state.db``, one after the other.
"""
import asyncio
import json
import queue
import sqlite3

import pytest

from gateway.session_contract import SessionRef
from gateway.session_controls import AuthorityConnection
from persistence import SessionId
from persistence_assembly import close_stores_under
from tests.fixtures.storage_holder import policy_key, raw_holder
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
from tests.waiting import async_wait_until


class _Moves:
    """One profile served in turn by a long-lived host gateway and by gateways of its own."""

    def __init__(self, root, homes, monkeypatch):
        self.root, self.homes, self.env = root, homes, monkeypatch
        self.home, self.host, self.alone = homes[1][1], None, None

    async def to_host(self):
        from gateway.run_runtime import initialize_gateway_runtime, reserve_profile_home, serve_profile_runtime
        from gateway.runtime_ownership import process_ownership
        await self._leave_standalone()
        self.env.setenv('HERMES_HOME', str(self.root))
        if self.host is None:
            process_ownership.reserve([home for _, home in self.homes])
            self.host = _runner(self.root, self.homes)
            await initialize_gateway_runtime(self.host)
        elif self.host.session_authorities.for_home(self.home) is None:
            reserve_profile_home(self.host, self.homes[1][0], self.home)
            await serve_profile_runtime(self.host, self.homes[1][0], self.home)
        return self.host.session_authorities.for_home(self.home)

    async def to_standalone(self):
        from gateway.config import GatewayConfig
        from gateway.run import GatewayRunner
        from gateway.run_runtime import initialize_gateway_runtime
        from gateway.runtime_ownership import process_ownership
        await self.leave()
        self.env.setenv('HERMES_HOME', str(self.home))
        process_ownership.reserve([self.home])
        config = GatewayConfig()
        config.multiplex_profiles = False
        self.alone = GatewayRunner(config)
        await initialize_gateway_runtime(self.alone)
        return self.alone.session_authority

    async def leave(self):
        """Nobody serves the profile. The host's gateway goes on without it."""
        from gateway.run_runtime import release_profile_home, unserve_profile_runtime
        await self._leave_standalone()
        if self.host is not None and self.host.session_authorities.for_home(self.home) is not None:
            assert await unserve_profile_runtime(self.host, self.home)
            close_stores_under(self.home)
            release_profile_home(self.host, self.home)

    async def _leave_standalone(self):
        from gateway.run_runtime import _retire_profile_authority
        from gateway.runtime_ownership import process_ownership
        if self.alone is not None:
            assert await _retire_profile_authority(self.alone.session_authority)
            close_stores_under(self.home)
            process_ownership.release(self.home)
            self.alone = None

    async def to(self, side):
        return await (self.to_host() if side == 'host' else self.to_standalone())


@pytest.fixture
def moves(tmp_path, monkeypatch):
    from gateway import run
    from gateway.runtime_ownership import process_ownership
    root, homes = _reserve_homes(tmp_path, monkeypatch, names=('work',))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})

    async def answer(authority, ref, row):
        """A turn without a model: the prompt and its reply land in the chat's current transcript."""
        target = authority.persistence.bindings.receipt(ref.session_id).current_target
        text = row['payload']['text'] if isinstance(row, dict) else row.payload['text']
        seed_messages(authority.persistence, target, {'role': 'user', 'content': text},
                      {'role': 'assistant', 'content': f'reply to {text}'})
        return f'reply to {text}'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', answer)
    yield _Moves(root, homes, monkeypatch)
    close_stores_under(root)
    for _, home in homes:
        close_stores_under(home)
        process_ownership.release(home)


def _connect(authority):
    return AuthorityConnection(authority, object(), {'user_id': 'owner'})


def _create(authority, request_id='chat', **extra):
    from gateway.run import _profile_runtime_scope
    from gateway.session_local import create_local_session
    actor, home = _connect(authority).actor, authority.persistence.scope.profile_dir
    with _profile_runtime_scope(home, {}):
        return create_local_session(authority, actor, {'request_id': request_id, 'source': 'gui', 'cwd': str(home),
                                                       'model': 'frozen', 'toolsets': [], **extra}).session_id


async def _say(authority, sid, text):
    """Open the chat as a client does, send one message and return the whole history it then shows."""
    connection = _connect(authority)
    try:
        opened = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
        assert 'result' in opened, opened
        sent = await connection.dispatch({'id': 2, 'method': 'prompt.submit', 'params': {
            'session_id': sid, 'input_id': text, 'text': text}})
        assert 'result' in sent, sent
        task = authority.sessions[sid].task
        if task is not None:
            await task
        rows = {row.request_id: row.status for row in authority.persistence.admissions.list(
            session_id=sid, pending_only=False)}
        assert rows[text] == 'terminal', rows
        shown = await connection.dispatch({'id': 3, 'method': 'session.resume', 'params': {'session_id': sid}})
        return [row['content'] for row in shown['result']['messages']]
    finally:
        await connection.close()


def _turns(*texts):
    return [line for text in texts for line in (text, f'reply to {text}')]


@pytest.mark.asyncio
@pytest.mark.parametrize('first, second', [('host', 'standalone'), ('standalone', 'host')])
async def test_a_local_chat_continues_across_every_move(moves, first, second):
    authority = await moves.to(first)
    sid = _create(authority)
    said = []
    for step, side in enumerate((first, second, first, second, first)):
        authority = await moves.to(side)
        said.append(f'message {step}')
        assert await _say(authority, sid, said[-1]) == _turns(*said)


async def _reset(authority, sid, request_id):
    """``/new`` in the chat."""
    from gateway.session_mutations import mutate_session
    row = session_row(authority.persistence, sid)
    await mutate_session(authority, _connect(authority).actor, SessionRef(authority.profile_id, sid), {
        'session_id': sid, 'request_id': request_id, 'expected_revision': row['runtime_revision'],
        'expected_generation': row['runtime_generation'], 'operation': 'reset', 'payload': {}})


@pytest.mark.asyncio
@pytest.mark.parametrize('first, second', [('host', 'standalone'), ('standalone', 'host')])
async def test_a_chat_reset_on_one_side_continues_from_there_on_the_other(moves, first, second):
    """``/new`` moves a chat to a new transcript. The gateway that served it before still remembers
    the old one, and must follow the stored chat, not its own memory."""
    authority = await moves.to(first)
    sid = _create(authority)
    await _say(authority, sid, 'before')
    for step, side in enumerate((second, first, second)):
        authority = await moves.to(side)
        await _say(authority, sid, f'old {step}')
        await _reset(authority, sid, f'reset-{step}')
        authority = await moves.to(first if side == second else second)
        assert await _say(authority, sid, f'new {step}') == _turns(f'new {step}')


@pytest.mark.asyncio
@pytest.mark.parametrize('first, second', [('host', 'standalone'), ('standalone', 'host')])
async def test_an_ended_chat_reopens_after_a_move(moves, first, second):
    """A closed chat is not restored at start: it opens on first use, after the move as before it."""
    authority = await moves.to(first)
    sid = _create(authority)
    await _say(authority, sid, 'one')
    authority.persistence.sessions.end(SessionId(sid), 'tui_shutdown')
    assert await _say(await moves.to(second), sid, 'two') == _turns('one', 'two')


@pytest.mark.asyncio
@pytest.mark.parametrize('first, second', [('host', 'standalone'), ('standalone', 'host')])
async def test_no_conversation_number_returns_after_a_reset_and_a_move(moves, first, second):
    """``/new`` counts up the number the prompt cache tells a chat's conversations apart by. The count goes
    on across moves, so a later conversation never takes an earlier one's number on either key."""
    from persistence.conversation.messages import ConversationPeer
    authority = await moves.to(first)
    sid, seen = _create(authority), []
    for turn, side in enumerate([first, second, first, second]):
        authority = await moves.to(side)
        await _say(authority, sid, f'turn {turn}')
        await _reset(authority, sid, f'reset-{turn}')
        peer = ConversationPeer(authority.sessions[sid].route, 'gui')
        seen.append(authority.persistence.messages.latest_conversation_boundary(peer))
    assert seen == [1, 2, 3, 4]


def _stored(authority, sid):
    """Everything the store keeps about *sid*'s route: its receipt, its rows and its routing entries."""
    def read(conn):
        return ([tuple(row) for row in conn.execute('SELECT value FROM state_meta WHERE key=?', (policy_key(sid),))],
                [tuple(row) for row in conn.execute('SELECT session_key,origin_json FROM sessions WHERE chat_id=?', (sid,))],
                [tuple(row) for row in conn.execute(
                    "SELECT session_key,entry_json FROM gateway_routing WHERE scope='' AND session_key LIKE ?", (f'%{sid}',))])
    with raw_holder(authority.persistence)._read_ctx() as conn:
        return read(conn)


@pytest.mark.asyncio
@pytest.mark.parametrize('side', ['host', 'standalone'])
@pytest.mark.parametrize('foreign', ['route', 'origin'])
async def test_another_profiles_chat_stays_refused_and_untouched(moves, side, foreign):
    """A chat in this store that names another profile, by its route or only by its origin, is not ours."""
    other = 'standalone' if side == 'host' else 'host'
    authority = await moves.to(other)
    sid = _create(authority)
    receipt = json.loads(authority.persistence.state_meta.get(policy_key(sid)))
    route = receipt['route']
    theirs = f'agent:beta:local:dm:{sid}' if foreign == 'route' else route
    entry = receipt['entry']
    entry['session_key'], entry['origin']['profile'] = theirs, 'beta'

    def rewrite(conn):
        conn.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(dict(receipt, route=theirs)), policy_key(sid)))
        conn.execute('UPDATE sessions SET session_key=?,origin_json=? WHERE id=?', (theirs, json.dumps(entry['origin']), sid))
        conn.execute("UPDATE gateway_routing SET session_key=?,entry_json=? WHERE scope='' AND session_key=?",
                     (theirs, json.dumps(entry), route))
    raw_holder(authority.persistence)._execute_write(rewrite)
    before = _stored(authority, sid)

    authority = await moves.to(side)
    connection = _connect(authority)
    reply = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
    await connection.close()
    assert reply['error']['data']['reason'] == 'storage_unavailable', reply
    assert _stored(authority, sid) == before


@pytest.mark.asyncio
async def test_a_move_changes_only_local_chats_of_the_moved_profile(moves):
    """Messaging chats keep the key their platform's adapter uses, and the default profile's chats
    keep theirs byte for byte."""
    authority = await moves.to_host()
    default = moves.host.session_authorities.launch
    kept = _create(default, 'default chat')
    before = _stored(default, kept)
    assert before[1][0][0] == f'agent:main:local:dm:{kept}'
    seed_session(authority.persistence, 'tg', 'telegram')
    raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET session_key='agent:work:telegram:dm:42',chat_id='42' WHERE id='tg'"))
    for side in ('standalone', 'host', 'standalone'):
        authority = await moves.to(side)
        assert session_row(authority.persistence, 'tg')['session_key'] == 'agent:work:telegram:dm:42'
        assert _stored(default, kept) == before


SIDES = pytest.mark.parametrize('first, second', [('host', 'standalone'), ('standalone', 'host')])


async def _start_queues(authority):
    """What a gateway's boot does once its adapters are connected."""
    from gateway.session_authorities import owner_scope
    from gateway.session_local_startup import recover_local_sessions_async
    with owner_scope(authority):
        await recover_local_sessions_async(authority, schedule=True)


def _transcript(authority, sid):
    target = authority.persistence.bindings.receipt(sid).current_target
    return '\n'.join(str(row['content']) for row in transcript_rows(authority.persistence, target))


async def _finish_process(authority, sid, name):
    """A background process of the chat ended; the gateway admits its result."""
    from gateway.platforms.event import MessageEvent
    live = authority.sessions[sid]
    event = MessageEvent(text=f'RESULT_{name}', source=live.source, internal=True, metadata={
        'gateway_session_key': live.route, 'gateway_session_id': authority.persistence.bindings.receipt(sid).current_target,
        'display_kind': 'process_complete', 'display_text': f'Finished: {name}'})
    await authority.admit_automation(authority.runner._adapter_for_source(live.source), event,
                                     json.dumps(['completion', name, 1.0]))


@pytest.mark.asyncio
@SIDES
async def test_a_waiting_background_result_runs_once_after_a_move(moves, monkeypatch, first, second):
    """A result still in the chat's queue when the profile moves runs in its place, the prompts behind it
    run too, and its producer offering it again does not run it twice."""
    from gateway.session_authority import SessionAuthority
    authority = await moves.to(first)
    sid = _create(authority)
    await _say(authority, sid, 'one')
    with monkeypatch.context() as held:
        held.setattr(SessionAuthority, '_schedule', lambda self, ref: None)
        await _finish_process(authority, sid, 'a')
    authority = await moves.to(second)
    await _start_queues(authority)
    await _finish_process(authority, sid, 'a')
    await async_wait_until(lambda: not authority.persistence.admissions.list(session_id=sid), timeout=20, what='an empty queue')
    await _say(authority, sid, 'two')
    said = _transcript(authority, sid)
    assert said.count('RESULT_a') == 2, said  # the result and the reply that quotes it
    assert said.index('RESULT_a') < said.index('two')


@pytest.mark.asyncio
@SIDES
async def test_a_result_admitted_under_another_key_stays_refused(moves, first, second):
    """Only this chat's own key moves: a waiting entry that names another profile's or another chat's stays as it is."""
    from gateway.session_automation import check_local_automation
    from persistence import AuthorityRefusal
    authority = await moves.to(first)
    sid, other = _create(authority), _create(authority, 'other')
    db, target = authority.persistence, authority.persistence.bindings.receipt(sid).current_target
    keys = {'profile': f'agent:beta:local:dm:{sid}', 'chat': authority.sessions[other].route}
    for name, key in keys.items():
        db.admissions.admit(epoch=authority.epoch, principal_id='automation:' + key, session_id=sid, request_id=name, payload={
            'text': 'theirs', 'local_automation_v1': {'identity': name, 'owner': sid, 'route': key, 'target': target}})
    authority = await moves.to(second)
    rows = {row.request_id: row for row in authority.persistence.admissions.list(session_id=sid)}
    for name, key in keys.items():
        row = rows[name]
        assert (row.principal_id, row.payload['local_automation_v1']['route']) == ('automation:' + key, key)
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            check_local_automation(authority, SessionRef(authority.profile_id, sid), {
                'payload': row.payload, 'principal_id': row.principal_id, 'request_id': row.request_id})


@pytest.mark.asyncio
@SIDES
async def test_a_finished_delegation_reports_into_the_moved_chat(moves, first, second):
    from agent.subagents import background
    from gateway.run import _profile_runtime_scope
    background._reset_for_tests()
    authority = await moves.to(first)
    sid = _create(authority)
    await _say(authority, sid, 'one')
    event = {'type': 'async_delegation', 'session_key': authority.sessions[sid].route, 'delegation_id': 'deleg_x',
             'summary': 'RESULT_x', 'status': 'completed', 'dispatched_at': 1.0,
             'parent_session_id': authority.persistence.bindings.receipt(sid).current_target}
    with _profile_runtime_scope(moves.home, {}):
        background._persist_dispatch(event)
        background._persist_completion(event, {'status': 'completed', 'summary': 'RESULT_x'})
    background._reset_for_tests()
    authority, offered = await moves.to(second), queue.Queue()
    await _start_queues(authority)
    with _profile_runtime_scope(moves.home, {}):
        background.restore_undelivered_completions(offered)
    await asyncio.wait_for(authority.runner._deliver_async_delegation_group([offered.get_nowait()]), 20)
    await async_wait_until(lambda: 'RESULT_x' in _transcript(authority, sid), timeout=20, what='the result in the chat')


async def _yolo(authority, sid, value=None):
    """The chat's approval bypass as a client reads it, or sets it."""
    connection = _connect(authority)
    try:
        opened = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
        assert 'result' in opened, opened
        reply = await connection.dispatch({'id': 2, 'method': 'config.get' if value is None else 'config.set', 'params': {
            'session_id': sid, 'key': 'yolo', **({} if value is None else {'value': value})}})
        return {'1': 'on', '0': 'off'}[reply['result']['value']]
    finally:
        await connection.close()


async def _arrive(moves, side, sid):
    """The profile on *side*. A gateway of its own is a new process each time; the host's lives on and
    still has in memory what it last knew of the chat."""
    from approval.gate import clear_session
    if side == 'standalone':
        clear_session(f'agent:main:local:dm:{sid}')
    return await moves.to(side)


@pytest.mark.asyncio
@SIDES
@pytest.mark.parametrize('launch', [True, False])
async def test_the_last_yolo_choice_travels_with_the_chat(moves, first, second, launch):
    authority = await moves.to(first)
    sid = _create(authority, yolo=launch)
    choices = ('off', None, None, 'on', None, 'off', None, 'on', 'off', None, None)
    last = None
    for step, choice in enumerate(choices):
        if step:
            authority = await _arrive(moves, second if step % 2 else first, sid)
            assert await _yolo(authority, sid) == last, step
        if choice is not None:
            last = await _yolo(authority, sid, choice)
            assert last == choice


@pytest.mark.asyncio
@SIDES
async def test_yolo_turned_off_stays_off_over_a_compression_and_a_move(moves, first, second):
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    authority = await moves.to(first)
    sid = _create(authority, yolo=True)
    await _say(authority, sid, 'one')
    assert await _yolo(authority, sid, 'off') == 'off'
    authority.persistence.lineage.publish_compression_child(
        sid, CompressionChild(session_id=SessionId('tail'), source='gui'),
        [NewMessage.from_live({'role': 'user', 'content': 'summary'})], require_compression_lease=False)
    authority.runner.session_store.advance_compression_session(authority.sessions[sid].route, sid, 'tail')
    authority = await _arrive(moves, second, sid)
    assert authority.persistence.bindings.receipt(sid).current_target == 'tail'
    assert await _yolo(authority, sid) == 'off'


@pytest.mark.asyncio
@SIDES
@pytest.mark.parametrize('remembered', ['off', 'on'])
async def test_a_moved_chat_whose_choice_was_not_recorded_asks(moves, first, second, remembered):
    """A choice an earlier build kept only in one gateway's own index: the other cannot know it, so the
    chat asks there, and still asks when it comes back to the gateway that remembers an ON."""
    authority = await moves.to(first)
    sid = _create(authority, yolo=True)
    assert await _yolo(authority, sid, remembered) == remembered
    raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
        "UPDATE state_meta SET value=json_remove(value,'$.yolo') WHERE key=?", (policy_key(sid),)))
    for side in (second, first):
        authority = await _arrive(moves, side, sid)
        assert await _yolo(authority, sid) == 'off'


@pytest.mark.asyncio
@SIDES
@pytest.mark.parametrize('moved', [False, True], ids=['restarted', 'moved'])
async def test_yolo_turned_off_outranks_an_older_on_in_the_receipt(moves, first, second, moved):
    """A compression by an earlier build copied the route's entry into the receipt, so the receipt can hold an ON
    from before the user turned it off. That copy never turns it on again, on a restart or on a move."""
    authority = await moves.to(first)
    sid = _create(authority)
    assert await _yolo(authority, sid, 'on') == 'on'
    assert await _yolo(authority, sid, 'off') == 'off'
    raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
        "UPDATE state_meta SET value=json_remove(json_set(value,'$.entry.yolo',json('true'),"
        "'$.entry.yolo_toggle',json('true')),'$.yolo') WHERE key=?", (policy_key(sid),)))
    if not moved:
        await moves.leave()
    authority = await _arrive(moves, second if moved else first, sid)
    assert await _yolo(authority, sid) == 'off'


@pytest.mark.asyncio
@SIDES
@pytest.mark.parametrize('moved', [False, True], ids=['restarted', 'moved'])
async def test_yolo_turned_off_again_after_a_failed_write_stays_off(moves, monkeypatch, first, second, moved):
    authority = await moves.to(first)
    sid = _create(authority)
    assert await _yolo(authority, sid, 'on') == 'on'
    with monkeypatch.context() as broken:
        def fail(*_args, **_kwargs):
            raise OSError('disk full')
        broken.setattr(type(authority.persistence.bindings), 'record_yolo', fail)
        assert await _yolo(authority, sid, 'off') == 'off'
        assert await _yolo(authority, sid) == 'off'
    assert await _yolo(authority, sid, 'off') == 'off'
    if not moved:
        await moves.leave()
    authority = await _arrive(moves, second if moved else first, sid)
    assert await _yolo(authority, sid) == 'off'


@pytest.mark.asyncio
async def test_two_yolo_choices_at_once_leave_one_answer(moves, monkeypatch):
    """Two clients of one chat: the receipt and the route's entry end with the same choice."""
    import threading
    authority = await moves.to('host')
    sid = _create(authority)
    store, route = authority.runner.session_store, authority.sessions[sid].route
    bindings, second_done = type(authority.persistence.bindings), threading.Event()
    record, recorded = bindings.record_yolo, threading.Event()

    def slow(self, *, enabled, **kwargs):
        record(self, enabled=enabled, **kwargs)
        if enabled is False:
            recorded.set()
            second_done.wait(1)  # the other choice gets every chance to come in between

    monkeypatch.setattr(bindings, 'record_yolo', slow)

    def second():
        recorded.wait(10)
        store.set_session_yolo(route, True)
        second_done.set()

    await asyncio.gather(asyncio.to_thread(store.set_session_yolo, route, False), asyncio.to_thread(second))
    assert store.lookup_by_session_key(route).yolo is authority.persistence.bindings.receipt(sid).yolo


@pytest.mark.asyncio
@SIDES
async def test_one_unreadable_chat_does_not_keep_the_others_from_moving(moves, caplog, first, second):
    authority = await moves.to(first)
    bad, good = _create(authority, 'bad'), _create(authority, 'good')
    await _say(authority, good, 'one')
    receipt = json.loads(authority.persistence.state_meta.get(policy_key(bad)))
    raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
        'UPDATE state_meta SET value=? WHERE key=?', (json.dumps({**receipt, 'extra': float('nan')}), policy_key(bad))))
    before = _stored(authority, bad)
    authority = await moves.to(second)
    assert await _say(authority, good, 'two') == _turns('one', 'two')
    assert _stored(authority, bad) == before
    assert any(bad in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
@SIDES
async def test_a_failed_move_leaves_the_chats_and_serves_the_profile(moves, monkeypatch, caplog, first, second):
    from persistence.sqlite.authority import _local
    authority = await moves.to(first)
    sid = _create(authority)
    await _say(authority, sid, 'one')
    before = _stored(authority, sid)

    def full(*_args, **_kwargs):
        raise sqlite3.OperationalError('database or disk is full')
    with monkeypatch.context() as broken:
        broken.setattr(_local, 'move_local_routes', full)
        authority = await moves.to(second)
    assert await _say(authority, _create(authority, 'fresh'), 'hello') == _turns('hello')
    assert _stored(authority, sid) == before
    assert any('were not moved' in record.getMessage() for record in caplog.records)
    await moves.to(first)
    assert await _say(await moves.to(second), sid, 'two') == _turns('one', 'two')  # the next start moves them
