"""The owner runs a session's end-of-conversation lifecycle when its last viewer closes it.

Regression for #134889 LC-1/LC-2/LC-6. Main's classic CLI and TUI ran the memory providers'
``on_session_end`` commit and plugin ``on_session_finalize`` (which closes the Relay scope) in their own
process at exit and ``/new``. Under the gateway the client is a viewer with no memory manager, so
nothing ran until idle eviction; and a close sent while a turn was live left ``ended_at`` unset for good.
"""
import asyncio
import contextvars
import queue
import threading
from types import MethodType, SimpleNamespace

import pytest

from tests.waiting import async_wait_until, wait_until
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


async def _owner(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.run_shutdown_session_end import GatewaySessionEndMixin
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    calls = []

    async def finalize(**kwargs):
        calls.append(('finalize', kwargs))
        return []

    async def housekeeping(func, *args):
        return func(*args)

    monkeypatch.setattr('hermes_cli.lifecycle.invoke_hook', lambda name, **kwargs: calls.append((name, kwargs)))
    runner = SimpleNamespace(session_store=store, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None,
                             _evict_cached_agent_at_boundary=lambda key: calls.append(('commit', key)),
                             _finalize_session_off_loop=finalize, _FINALIZE_TIMEOUT_S=10.0,
                             _run_housekeeping_in_executor=housekeeping,
                             _run_release_in_profile_scope=lambda target, args, key: target(*args))
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    runner._reset_session_off_loop = MethodType(GatewaySessionEndMixin._reset_session_off_loop, runner)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    return store.persistence, authority, calls


def _viewer(authority, tmp_path):
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None), {
        'provider': 'local', 'user_id': 'native', 'profile_id': str(tmp_path), 'instance_id': 'owner'})


async def _call(conn, method, **params):
    reply = await conn.dispatch({'id': 1, 'method': method, 'params': params})
    assert 'result' in reply, reply
    return reply['result']


async def _open(db, authority, tmp_path):
    seed_session(db, 'chat', 'cli', model='fake-model', cwd=str(tmp_path))
    seed_messages(db, 'chat', {'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'})
    viewer = _viewer(authority, tmp_path)
    resumed = await _call(viewer, 'session.resume', session_id='chat')
    db.sessions.reopen('chat')
    return viewer, resumed['subscription_id']


@pytest.mark.asyncio
async def test_last_viewer_close_commits_memory_and_finalizes_on_the_owner(tmp_path, monkeypatch):
    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    other = _viewer(authority, tmp_path)
    second = await _call(other, 'session.resume', session_id='chat')
    route = authority.sessions['chat'].route

    # Another viewer still has the conversation open: nothing ends.
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='new_session')
    assert calls == []
    # A plain detach (a viewer leaving, not closing) never ends it either.
    await _call(other, 'session.detach', session_id='chat', subscription_id=second['subscription_id'])
    assert calls == [] and session_row(db, 'chat')['end_reason'] is None

    again = await _call(other, 'session.resume', session_id='chat')
    await _call(other, 'session.detach', session_id='chat', subscription_id=again['subscription_id'],
                end_reason='cli_close')
    assert session_row(db, 'chat')['end_reason'] == 'cli_close'
    assert calls == [('commit', route), ('finalize', {
        'session_id': 'chat', 'platform': 'cli', 'reason': 'cli_close', 'session_key': route})]


@pytest.fixture
def sudo_asks(monkeypatch):
    """``sudo_asks(route)`` prepares one sudo command in that session: whether it asked for the password."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from terminal_backends import sudo
    from tools import terminal_tool
    monkeypatch.delenv('SUDO_PASSWORD', raising=False)
    monkeypatch.delenv('HERMES_INTERACTIVE', raising=False)
    monkeypatch.setattr(sudo, '_sudo_password_cache', {})
    asked = []
    terminal_tool.set_sudo_password_callback(lambda: asked.append(1) or 'typed-sudo-TEST')

    def run(route):
        asked.clear()
        tokens = set_session_vars(session_key=route)
        try:
            sudo._transform_sudo_command('sudo true')
        finally:
            clear_session_vars(tokens)
        return bool(asked)

    yield run
    terminal_tool.set_sudo_password_callback(None)


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['cli_close', 'new_session', 'tui_close', 'ws_orphan_reap'])
async def test_the_last_close_forgets_the_typed_sudo_password(tmp_path, monkeypatch, sudo_asks, reason):
    from approval.gate import enable_session_yolo, is_session_yolo_enabled
    monkeypatch.setattr('approval.gate._session_yolo', set())
    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    other = _viewer(authority, tmp_path)
    second = await _call(other, 'session.resume', session_id='chat')
    route = authority.sessions['chat'].route
    assert [sudo_asks(route), sudo_asks('another-session')] == [True, True]
    enable_session_yolo(route)

    # Another viewer still has it open, then a viewer leaves without closing: the conversation goes on.
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason=reason)
    assert not sudo_asks(route)
    await _call(other, 'session.detach', session_id='chat', subscription_id=second['subscription_id'])
    assert not sudo_asks(route)

    again = await _call(other, 'session.resume', session_id='chat')
    await _call(other, 'session.detach', session_id='chat', subscription_id=again['subscription_id'], end_reason=reason)
    assert session_row(db, 'chat')['end_reason'] == reason
    await _call(other, 'session.resume', session_id='chat')
    assert authority.sessions['chat'].route == route
    assert sudo_asks(route) and not sudo_asks('another-session')
    assert is_session_yolo_enabled(route)  # only the password goes: the session stays resumable as it was


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['reset', 'delete'])
async def test_reset_and_delete_forget_the_typed_sudo_password(tmp_path, monkeypatch, sudo_asks, operation):
    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    authority.runner._evict_cached_agent = lambda route, **kwargs: None
    viewer, _subscription = await _open(db, authority, tmp_path)
    route = authority.sessions['chat'].route
    assert [sudo_asks(route), sudo_asks('another-session')] == [True, True]
    row = session_row(db, 'chat')
    await _call(viewer, 'session.mutate', session_id='chat', request_id=operation, operation=operation, payload={},
                expected_revision=row['runtime_revision'], expected_generation=row['runtime_generation'])
    assert sudo_asks(route) and not sudo_asks('another-session')


@pytest.fixture
def background_child(monkeypatch):
    """``background_child(route)`` starts a background subagent there and returns its ``sudo()`` (the line piped
    to sudo, or None), ``reject()`` (sudo refuses the password) and ``finish()``."""
    from agent.delegation_context import delegated_child_context
    from agent.subagents import background
    from gateway.session_context import clear_session_vars, set_session_vars
    from terminal_backends import sudo
    background._reset_for_tests()
    monkeypatch.setattr(background, '_push_completion_event', lambda *args: None)
    monkeypatch.setattr(background, '_persist_dispatch', lambda *records: None)
    finishers = []

    def pipe():
        return sudo._transform_sudo_command('sudo true')[1]

    def reject():
        return sudo._invalidate_cached_sudo_on_auth_failure('sudo true', 'sudo: 1 incorrect password attempt')

    def under(route, step):
        """*step* in the child, or in a run inside it that has a session key of its own (a cron run)."""
        if route:
            context = contextvars.copy_context()
            context.run(set_session_vars, session_key=route)
            return context.run(step)
        return step()

    def start(route):
        asks, answers = queue.Queue(), queue.Queue()

        def runner():
            with delegated_child_context('child'):
                while (step := asks.get(timeout=30)) is not None:
                    answers.put(step())
            return {'status': 'completed'}

        tokens = set_session_vars(session_key=route)
        try:  # the record names the durable session id, as for a TUI session
            handle = background.dispatch_async_delegation(
                goal='g', context=None, toolsets=None, role='leaf', model=None, session_key='durable-id', runner=runner)
        finally:
            clear_session_vars(tokens)
        record = background._records[handle['delegation_id']]

        def call(step):
            asks.put(step)
            return answers.get(timeout=30)

        def finish():
            asks.put(None)
            wait_until(lambda: record['status'] == 'completed')

        finishers.append(finish)
        return SimpleNamespace(
            record=record, finish=finish, sudo=lambda route=None: call(lambda: under(route, pipe)),
            reject=lambda route=None: call(lambda: under(route, reject)))

    yield start
    for finish in finishers:
        finish()
    background._reset_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize('end', ['ws_orphan_reap', 'reset', 'delete'])
async def test_a_running_background_subagent_keeps_the_sudo_password_its_session_forgets(
        tmp_path, monkeypatch, sudo_asks, background_child, end):
    from gateway.session_viewer_close import _fire_orphan_close
    db, authority, calls = await _owner(tmp_path, monkeypatch)
    authority.runner._evict_cached_agent = lambda route, **kwargs: None
    viewer, subscription = await _open(db, authority, tmp_path)
    route = authority.sessions['chat'].route
    child, stranger = background_child(route), background_child('another-session')
    assert child.sudo() is None
    assert sudo_asks(route)
    assert child.sudo() == 'typed-sudo-TEST\n'

    if end == 'ws_orphan_reap':
        await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription)
        _fire_orphan_close(authority, 'chat', end)
        await async_wait_until(lambda: any(name == 'finalize' for name, _ in calls))
    else:
        row = session_row(db, 'chat')
        await _call(viewer, 'session.mutate', session_id='chat', request_id=end, operation=end, payload={},
                    expected_revision=row['runtime_revision'], expected_generation=row['runtime_generation'])

    # The running child still has it; the session, another session's child and a child started later do not.
    assert child.sudo() == 'typed-sudo-TEST\n'
    assert stranger.sudo() is None and background_child(route).sudo() is None
    assert '_sudo_password' not in stranger.record and child.sudo('cron-run') is None
    child.finish()
    assert '_sudo_password' not in child.record
    assert sudo_asks(route)


def test_a_rejected_sudo_password_is_not_kept_by_a_running_subagent(monkeypatch, sudo_asks, background_child):
    from terminal_backends import sudo
    child = background_child('chat-route')
    assert sudo_asks('chat-route')
    sudo.forget_session_sudo_password('chat-route')
    monkeypatch.setitem(sudo._sudo_password_cache, 'session:chat-route', 'typed-later')  # the session is open again
    monkeypatch.setitem(sudo._sudo_password_cache, 'session:cron-run', 'of-the-cron-run')
    assert child.reject('cron-run') and child.sudo('cron-run') is None
    assert child.sudo() == 'typed-sudo-TEST\n'
    assert child.reject()
    assert '_sudo_password' not in child.record
    assert child.sudo() == 'typed-later\n'  # only the rejected one went
    assert child.reject()
    assert child.sudo() is None


@pytest.mark.asyncio
async def test_closing_a_session_whose_row_already_ended_forgets_the_sudo_password(tmp_path, monkeypatch, sudo_asks):
    from gateway.session_viewer_close import _PendingClose, _requeue_if_busy
    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    route = authority.sessions['chat'].route
    assert sudo_asks(route)
    db.sessions.end('chat', 'ended_elsewhere')
    live, close = authority.sessions['chat'], _PendingClose('cli_close')
    await _requeue_if_busy(authority, 'chat', live, 'chat', close)  # a viewer came back during the close
    assert not sudo_asks(route)
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    assert session_row(db, 'chat')['end_reason'] == 'ended_elsewhere'
    assert sudo_asks(route)


@pytest.mark.asyncio
async def test_pruning_a_retired_session_forgets_the_sudo_password_typed_after_its_resume(
        tmp_path, monkeypatch, sudo_asks):
    from gateway.session_mutations import retire_live_sessions
    from gateway.session_retirement import _retire_restored
    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    assert 'chat' not in authority.sessions
    again = await _call(viewer, 'session.resume', session_id='chat')
    live = authority.sessions['chat']
    assert sudo_asks(live.route)
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=again['subscription_id'])
    live.retire_timer.cancel()
    _retire_restored(authority, 'chat', live)  # what the timer runs
    assert 'chat' not in authority.sessions
    assert not sudo_asks(live.route)  # out of memory, not ended

    retire_live_sessions(authority, ['chat'])
    assert sudo_asks(live.route)


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['new_session', 'tui_close'])  # classic CLI /new; Ink resume switch or close
async def test_a_viewer_new_resets_the_session_on_the_owner_after_finalize(tmp_path, monkeypatch, reason):
    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    route = authority.sessions['chat'].route

    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason=reason)

    ended = [('commit', route),
             ('finalize', {'session_id': 'chat', 'platform': 'cli', 'reason': reason, 'session_key': route})]
    if reason == 'tui_close':
        # Ink stamps a bare tui_close on a resume switch or the switcher's close: the row ends, but
        # nothing was reset (Ink's /new names its replacement; see the explicit-replacement test).
        assert calls == ended
        return
    # The classic CLI's /new: once, after finalize, with the gateway's own /new arguments (the next
    # session is not open yet).
    assert calls == [*ended, ('on_session_reset', {'session_id': None, 'reason': 'new_session', 'platform': 'cli',
                                                   'old_session_id': 'chat', 'new_session_id': None})]


@pytest.mark.asyncio
async def test_ink_new_names_its_held_replacement_and_the_reset_carries_it(tmp_path, monkeypatch):
    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    route = authority.sessions['chat'].route
    seed_session(db, 'next', 'cli', model='fake-model', cwd=str(tmp_path))
    held = await _call(viewer, 'session.resume', session_id='next')

    # Refused before anything detaches: a replacement this connection does not hold, the closing
    # session itself, an empty id, or a replacement on a detach that is not a close.
    for bad in ({'end_reason': 'tui_close', 'reset_to_session_id': 'someone-elses'},
                {'end_reason': 'tui_close', 'reset_to_session_id': 'chat'},
                {'end_reason': 'tui_close', 'reset_to_session_id': ''},
                {'reset_to_session_id': 'next'}):
        refused = await viewer.dispatch({'id': 2, 'method': 'session.detach', 'params': {
            'session_id': 'chat', 'subscription_id': subscription, **bad}})
        assert 'error' in refused, bad
    assert calls == [] and subscription in authority.sessions['chat'].subscribers

    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription,
                end_reason='tui_close', reset_to_session_id='next')
    assert calls == [('commit', route),
                     ('finalize', {'session_id': 'chat', 'platform': 'cli', 'reason': 'tui_close', 'session_key': route}),
                     ('on_session_reset', {'session_id': 'next', 'reason': 'new_session', 'platform': 'cli',
                                           'old_session_id': 'chat', 'new_session_id': 'next'})]
    assert held['subscription_id'] in authority.sessions['next'].subscribers


@pytest.mark.asyncio
async def test_close_while_a_turn_is_queued_completes_when_the_fifo_goes_idle(tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef

    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id='native', session_id='chat',
                                 request_id='r1', payload={'text': 'still running'})

    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    assert session_row(db, 'chat')['ended_at'] is None and calls == []

    # The turn ends (here: cancelled) and the drain reaches its idle point.
    db.admissions.cancel(epoch=authority.epoch, admission_id=row.admission_id)
    authority._schedule(SessionRef(authority.profile_id, 'chat'))
    await async_wait_until(lambda: len(calls) == 2)
    assert session_row(db, 'chat')['end_reason'] == 'cli_close'
    assert [name for name, _ in calls] == ['commit', 'finalize']



@pytest.mark.asyncio
async def test_a_turn_queued_during_a_slow_finalize_starts_after_it(tmp_path, monkeypatch):
    from gateway import session_finite
    from gateway.session_contract import SessionRef

    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    executed, finalizing, release = [], asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        executed.append(row['payload']['text'])
        return 'done'

    async def slow_finalize(**kwargs):
        finalizing.set()
        await release.wait()  # a plugin's on_session_finalize, up to the finalize timeout
        return []

    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    authority.runner._finalize_session_off_loop = slow_finalize
    ref = SessionRef(authority.profile_id, 'chat')
    user = authority.sessions['chat'].source.user_id  # the session's own operator may run turns
    db.admissions.admit(epoch=authority.epoch, principal_id=user, session_id='chat',
                        request_id='r1', payload={'text': 'mid-turn'})
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    authority._schedule(ref)
    # The turn ends, the drain's idle point completes the close and blocks in finalize.
    await asyncio.wait_for(finalizing.wait(), 10)

    db.admissions.admit(epoch=authority.epoch, principal_id=user, session_id='chat',
                        request_id='r2', payload={'text': 'automation'})
    authority._schedule(ref)
    assert executed == ['mid-turn']  # it waits for the plugins, as the review notes
    release.set()
    await async_wait_until(lambda: executed == ['mid-turn', 'automation'])


def _gate_busy_check(monkeypatch):
    """Hold every settler inside its off-loop idle check until the test releases it."""
    import gateway.session_viewer_close as viewer_close
    entered, release = [], threading.Event()

    def busy(*args):
        entered.append(args)
        release.wait(timeout=30)
        return False

    monkeypatch.setattr(viewer_close, '_busy', busy)
    return entered, release


@pytest.mark.asyncio
async def test_a_viewer_reattaching_during_the_idle_check_cancels_the_close(tmp_path, monkeypatch):
    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    entered, release = _gate_busy_check(monkeypatch)

    closing = asyncio.create_task(_call(viewer, 'session.detach', session_id='chat',
                                        subscription_id=subscription, end_reason='cli_close'))
    await async_wait_until(lambda: len(entered) == 1)
    await _call(_viewer(authority, tmp_path), 'session.resume', session_id='chat')
    release.set()
    await closing

    # The conversation is being watched again: its agent stays cached, nothing is finalized and
    # the row is not left ended under the attached viewer.
    assert calls == [] and authority.pending_closes == {}
    row = session_row(db, 'chat')
    assert row['ended_at'] is None and row['end_reason'] is None


@pytest.mark.asyncio
async def test_a_close_stamps_the_row_only_once_it_is_claimed(tmp_path, monkeypatch):
    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    entered, release = _gate_busy_check(monkeypatch)

    closing = asyncio.create_task(_call(viewer, 'session.detach', session_id='chat',
                                        subscription_id=subscription, end_reason='cli_close'))
    await async_wait_until(lambda: len(entered) == 1)
    # Still cancellable: a viewer may yet reattach, so nothing is stamped.
    assert session_row(db, 'chat')['ended_at'] is None
    release.set()
    await closing

    row = session_row(db, 'chat')
    assert row['ended_at'] is not None and row['end_reason'] == 'cli_close'
    assert [name for name, _ in calls] == ['commit', 'finalize']


def _gate_stamp(monkeypatch):
    """Hold the stamp's write (past its viewer check) until the test releases it."""
    from tests.fixtures.storage_holder import idle_local_session_end
    stamp, entered, release = idle_local_session_end(), [], threading.Event()

    def gated(*args, **kwargs):
        entered.append(kwargs)
        release.wait(timeout=30)
        return stamp(*args, **kwargs)

    monkeypatch.setattr('persistence.sqlite.authority._local.end_idle_local_session', gated)
    return entered, release


@pytest.mark.asyncio
async def test_a_viewer_reattaching_during_the_stamp_keeps_the_session_live(tmp_path, monkeypatch):
    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    entered, release = _gate_stamp(monkeypatch)

    closing = asyncio.create_task(_call(viewer, 'session.detach', session_id='chat',
                                        subscription_id=subscription, end_reason='cli_close'))
    await async_wait_until(lambda: len(entered) == 1)
    await _call(_viewer(authority, tmp_path), 'session.resume', session_id='chat')
    release.set()
    await closing

    # The row is reopened under the new viewer, and its agent and Relay scope are left alone.
    assert len(authority.sessions['chat'].subscribers) == 1
    assert calls == [] and authority.pending_closes == {}
    assert session_row(db, 'chat')['ended_at'] is None


@pytest.mark.asyncio
async def test_input_admitted_during_the_stamp_defers_the_close_to_the_idle_point(tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef

    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    entered, release = _gate_stamp(monkeypatch)

    closing = asyncio.create_task(_call(viewer, 'session.detach', session_id='chat',
                                        subscription_id=subscription, end_reason='cli_close'))
    await async_wait_until(lambda: len(entered) == 1)
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id='native', session_id='chat',
                                 request_id='r1', payload={'text': 'automation'})
    release.set()
    await closing

    # The busy FIFO refused the stamp: nothing ran yet and the close waits for the idle point.
    assert calls == [] and 'chat' in authority.pending_closes
    assert session_row(db, 'chat')['ended_at'] is None

    db.admissions.cancel(epoch=authority.epoch, admission_id=row.admission_id)
    authority._schedule(SessionRef(authority.profile_id, 'chat'))
    await async_wait_until(lambda: len(calls) == 2)
    assert session_row(db, 'chat')['end_reason'] == 'cli_close'
    assert [name for name, _ in calls] == ['commit', 'finalize']


@pytest.mark.asyncio
async def test_concurrent_settlers_run_the_close_lifecycle_once(tmp_path, monkeypatch):
    from gateway.session_viewer_close import settle_viewer_close

    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    entered, release = _gate_busy_check(monkeypatch)

    # The detach's own settle and a drain idle point both reach the idle check.
    closing = asyncio.create_task(_call(viewer, 'session.detach', session_id='chat',
                                        subscription_id=subscription, end_reason='cli_close'))
    await async_wait_until(lambda: len(entered) == 1)
    drain_idle = asyncio.create_task(settle_viewer_close(authority, 'chat'))
    await async_wait_until(lambda: len(entered) == 2)
    release.set()
    await asyncio.gather(closing, drain_idle)

    assert [name for name, _ in calls] == ['commit', 'finalize']
    assert session_row(db, 'chat')['end_reason'] == 'cli_close'


def _stored(db):
    import json
    record = db.runtime.viewer_close('chat')
    if record is None:
        return None
    try:
        return json.loads(record)
    except ValueError:
        return {'reason': record}  # a bare-reason record (before operation ids)


async def _restarted_owner(tmp_path, monkeypatch, db):
    """The next gateway process on the same state.db: a new authority whose memory starts empty."""
    db2, authority, calls = await _owner(tmp_path, monkeypatch)
    assert authority.pending_closes == {}
    return db2, authority, calls


@pytest.mark.asyncio
async def test_a_close_pending_at_gateway_stop_completes_after_restart(tmp_path, monkeypatch):
    """#134889 LC-6b, independent review P2-4: Ctrl+D mid-turn, then the gateway stops before the
    turn's idle point. The deferred close lived only in memory, so the row stayed open forever."""
    from gateway.session_local_recovery import recover_local_sessions

    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id='native', session_id='chat',
                                 request_id='r1', payload={'text': 'mid-turn'})
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    assert session_row(db, 'chat')['ended_at'] is None and 'chat' in authority.pending_closes
    # The shutdown settles the turn (interrupted) without reaching the drain's idle point.
    db.admissions.cancel(epoch=authority.epoch, admission_id=row.admission_id)

    db2, restarted, calls2 = await _restarted_owner(tmp_path, monkeypatch, db)
    recover_local_sessions(restarted, schedule=True)
    await async_wait_until(lambda: len(calls2) == 2, timeout=10)
    assert session_row(db2, 'chat')['end_reason'] == 'cli_close'
    assert [name for name, _ in calls2] == ['commit', 'finalize']
    assert db2.runtime.viewer_close('chat') is None  # settled: nothing left to re-arm


@pytest.mark.asyncio
async def test_a_viewer_reattaching_cancels_the_persisted_close(tmp_path, monkeypatch):
    from gateway.session_local_recovery import recover_local_sessions

    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id='native', session_id='chat',
                                 request_id='r1', payload={'text': 'mid-turn'})
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    assert _stored(db)['reason'] == 'cli_close'

    # Re-attach before settlement (same process): the stored close goes with the in-memory one.
    await _call(_viewer(authority, tmp_path), 'session.resume', session_id='chat')
    assert authority.pending_closes == {} and db.runtime.viewer_close('chat') is None

    # And after a restart (the turn settled meanwhile) nothing re-arms it.
    db.admissions.cancel(epoch=authority.epoch, admission_id=row.admission_id)
    db2, restarted, calls2 = await _restarted_owner(tmp_path, monkeypatch, db)
    recover_local_sessions(restarted, schedule=True)
    assert restarted.sessions['chat'].task is None  # no queued turn and no close: no drain at all
    assert restarted.pending_closes == {} and calls2 == []
    assert session_row(db2, 'chat')['ended_at'] is None


def _gate_persist(monkeypatch, reason):
    """Hold *reason*'s close after its real SQLite commit, before its off-loop write returns."""
    import gateway.session_viewer_close as close
    original = close._persist_close
    entered, release = threading.Event(), threading.Event()

    def gated(authority, session_id, record):
        original(authority, session_id, record)
        if reason in record:
            entered.set()
            assert release.wait(10)
    monkeypatch.setattr(close, '_persist_close', gated)
    return entered, release


@pytest.mark.asyncio
async def test_a_cancelled_older_close_keeps_the_newer_close_durable(tmp_path, monkeypatch):
    """#134889 LC-6b, independent review round 2: close A commits, a viewer reattaches (cancelling A)
    and closes again as B; A's late continuation deleted B's stored close by key, so a restart
    before the idle point left the row open for good."""
    from gateway.session_local_recovery import recover_local_sessions

    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id='native', session_id='chat',
                                 request_id='r1', payload={'text': 'mid-turn'})
    entered, release = _gate_persist(monkeypatch, 'close_a')
    old = asyncio.create_task(_call(viewer, 'session.detach', session_id='chat',
                                    subscription_id=subscription, end_reason='close_a'))
    await async_wait_until(entered.is_set)
    newcomer = _viewer(authority, tmp_path)
    resumed = await _call(newcomer, 'session.resume', session_id='chat')
    await _call(newcomer, 'session.detach', session_id='chat', subscription_id=resumed['subscription_id'],
                end_reason='close_b')
    stored_b = _stored(db)
    assert stored_b['reason'] == 'close_b'
    release.set()
    await old

    # A's continuation sees it lost and removes only its own record: B's stays, op id and all.
    assert _stored(db) == stored_b
    assert authority.pending_closes['chat'].reason == 'close_b'

    # The old owner's memory is gone; the next authority recovers B and ends the row.
    db.admissions.cancel(epoch=authority.epoch, admission_id=row.admission_id)
    db2, restarted, calls2 = await _restarted_owner(tmp_path, monkeypatch, db)
    recover_local_sessions(restarted, schedule=True)
    await async_wait_until(lambda: len(calls2) == 2, timeout=10)
    assert session_row(db2, 'chat')['end_reason'] == 'close_b'
    assert session_row(db2, 'chat')['ended_at'] is not None
    assert [name for name, _ in calls2] == ['commit', 'finalize'] and _stored(db2) is None


@pytest.mark.asyncio
async def test_the_newer_close_settles_and_the_older_one_leaves_no_trace(tmp_path, monkeypatch):
    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    entered, release = _gate_persist(monkeypatch, 'close_a')
    old = asyncio.create_task(_call(viewer, 'session.detach', session_id='chat',
                                    subscription_id=subscription, end_reason='close_a'))
    await async_wait_until(entered.is_set)
    newcomer = _viewer(authority, tmp_path)
    resumed = await _call(newcomer, 'session.resume', session_id='chat')
    # Idle FIFO: B settles immediately, while A is still parked after its commit.
    await _call(newcomer, 'session.detach', session_id='chat', subscription_id=resumed['subscription_id'],
                end_reason='close_b')
    assert session_row(db, 'chat')['end_reason'] == 'close_b' and _stored(db) is None
    release.set()
    await old
    assert [name for name, _ in calls] == ['commit', 'finalize']  # once, for B only
    assert session_row(db, 'chat')['end_reason'] == 'close_b'
    assert authority.pending_closes == {} and _stored(db) is None


@pytest.mark.asyncio
async def test_a_reattach_during_the_close_write_cancels_it_durably(tmp_path, monkeypatch):
    from gateway.session_local_recovery import recover_local_sessions

    db, authority, calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id='native', session_id='chat',
                                 request_id='r1', payload={'text': 'mid-turn'})
    entered, release = _gate_persist(monkeypatch, 'close_a')
    old = asyncio.create_task(_call(viewer, 'session.detach', session_id='chat',
                                    subscription_id=subscription, end_reason='close_a'))
    await async_wait_until(entered.is_set)
    await _call(_viewer(authority, tmp_path), 'session.resume', session_id='chat')
    release.set()
    await old
    assert authority.pending_closes == {} and _stored(db) is None and calls == []

    db.admissions.cancel(epoch=authority.epoch, admission_id=row.admission_id)
    db2, restarted, calls2 = await _restarted_owner(tmp_path, monkeypatch, db)
    recover_local_sessions(restarted, schedule=True)
    assert restarted.pending_closes == {} and calls2 == []
    assert session_row(db2, 'chat')['ended_at'] is None


@pytest.mark.asyncio
async def test_a_stale_owner_cannot_delete_a_stored_close(tmp_path, monkeypatch):
    """Compare-and-delete is epoch-fenced: an owner that lost the store leaves its successor's close."""
    import json
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_close import forget_persisted_close

    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    record = json.dumps({'op': 'x', 'reason': 'cli_close'})
    db.runtime.store_viewer_close(authority.epoch, session_id='chat', record=record)
    stale = SimpleNamespace(persistence=authority_persistence(authority), epoch=authority.epoch - 1)
    assert forget_persisted_close(stale, 'chat', record) is False
    assert forget_persisted_close(authority, 'chat', 'another close') is False
    assert db.runtime.viewer_close('chat') == record
    assert forget_persisted_close(authority, 'chat', record) is True
    assert db.runtime.viewer_close('chat') is None


async def _hard_killed_mid_turn(tmp_path, monkeypatch):
    """Ctrl+D mid-turn, then the owner dies with no shutdown code (SIGKILL): the started admission
    and the stored close are all that is left; the next owner recovers the admission ``unknown``."""

    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    db.admissions.admit(epoch=authority.epoch, principal_id='native', session_id='chat',
                        request_id='r1', payload={'text': 'mid-turn'})
    row = db.admissions.claim(epoch=authority.epoch, session_id='chat')
    assert row.status == 'started'
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    assert _stored(db)['reason'] == 'cli_close' and session_row(db, 'chat')['ended_at'] is None
    db2, restarted, calls2 = await _restarted_owner(tmp_path, monkeypatch, db)
    assert db2.admissions.get(admission_id=row.admission_id).status == 'unknown'
    return db2, restarted, calls2, row


@pytest.mark.asyncio
async def test_a_close_stored_before_a_hard_kill_ends_the_row_past_the_unknown_turn(tmp_path, monkeypatch):
    """#134889 LC-6b, @alt-glitch warning 1 on #140489: after SIGKILL the in-flight turn recovers
    ``unknown``, the drain pauses on ``unknown_execution`` before the idle point, and the stored close
    never applied: the row stayed open forever. Nobody is left to Discard the turn (the viewer closed
    the session), so the owner resolves it as interrupted (never replayed) and the close completes."""
    from gateway.session_local_recovery import recover_local_sessions

    db2, restarted, calls2, row = await _hard_killed_mid_turn(tmp_path, monkeypatch)
    recover_local_sessions(restarted, schedule=True)
    await async_wait_until(lambda: len(calls2) == 2, timeout=10)
    assert session_row(db2, 'chat')['end_reason'] == 'cli_close'
    assert session_row(db2, 'chat')['ended_at'] is not None
    settled = db2.admissions.get(admission_id=row.admission_id)
    assert (settled.status, settled.outcome) == ('terminal', 'interrupted')
    assert [name for name, _ in calls2] == ['commit', 'finalize'] and _stored(db2) is None


@pytest.mark.asyncio
async def test_a_viewer_back_before_the_unknown_is_resolved_keeps_the_turn_for_its_own_discard(tmp_path, monkeypatch):
    """The owner only resolves an unknown turn for a close nobody cancelled: a viewer that attached
    after the restart cancels the close and decides about the turn itself (Discard)."""
    from gateway.session_viewer_close import rearm_persisted_closes

    db2, restarted, calls2, row = await _hard_killed_mid_turn(tmp_path, monkeypatch)
    from gateway.session_local_recovery import restore_local_session
    restore_local_session(restarted, 'chat')
    await _call(_viewer(restarted, tmp_path), 'session.resume', session_id='chat')
    assert rearm_persisted_closes(restarted) == [] and restarted.pending_closes == {}
    from gateway.session_contract import SessionRef
    restarted._schedule(SessionRef(restarted.profile_id, 'chat'))
    await asyncio.wait_for(restarted.sessions['chat'].task, 10)  # the drain pauses on the unknown turn
    assert db2.admissions.get(admission_id=row.admission_id).status == 'unknown'
    assert session_row(db2, 'chat')['ended_at'] is None and calls2 == [] and _stored(db2) is None


@pytest.mark.asyncio
async def test_attaching_a_session_restored_on_demand_cancels_its_stored_close(tmp_path, monkeypatch):
    """Why attach reads the store instead of trusting ``pending_closes.pop``: a stored close is only
    re-armed by the scheduled boot recovery, for sessions it could restore. One mounted any other
    way (here the authority's own unscheduled mount; in production a session paused at boot and
    restored by ``authorize`` on first use) has a stored close that never reached memory. Left in
    place, the next boot would close a session its viewer came back to."""
    import json

    db, authority, _calls = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription)
    db.runtime.store_viewer_close(authority.epoch, session_id='chat', record=json.dumps({'op': 'x', 'reason': 'cli_close'}))
    db2, restarted, calls2 = await _restarted_owner(tmp_path, monkeypatch, db)
    assert restarted.pending_closes == {} and db2.runtime.viewer_close('chat') is not None
    await _call(_viewer(restarted, tmp_path), 'session.resume', session_id='chat')
    assert db2.runtime.viewer_close('chat') is None and calls2 == []
