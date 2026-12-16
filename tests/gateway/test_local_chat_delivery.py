"""Producers that target a local (Desktop/TUI/CLI) chat reach its owner's FIFO (#143547 KB-22, RT-90, CRON-11).

``LocalSessionAdapter`` has no message handler and its ``send()`` only acknowledges (a turn's output
rides the event stream), so a Kanban wake, a due heartbeat or a cron result that took the messaging
adapter path was refused or silently dropped.
"""
import asyncio
import json
import threading
import time

import pytest

from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_session_end_delegations import _local


def _admissions(authority, ref, needle):
    rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
    return [row for row in rows if needle in str(row.payload)]


@pytest.mark.asyncio
async def test_kanban_wake_is_admitted_into_a_local_chat(tmp_path, monkeypatch):
    from gateway.wake import deliver_wake
    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    adapter = runner._delivery_adapter_for(live.source)
    await deliver_wake(adapter, text='card t1 done', session_id=ref.session_id, source=live.source)
    assert len(_admissions(authority, ref, 'card t1 done')) == 1


async def _kanban_wakes_into_a_local_chat(tmp_path, monkeypatch, *extra_events):
    import queue
    from types import SimpleNamespace
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli.gateway_connection import SessionState
    from hermes_cli.gateway_tools_notify import queue_admitted_turn
    from tests.gateway.test_kanban_wake_scope import _completed_subscription, _one_notifier_tick
    from tests.gateway.test_session_end_delegations import _record_turns
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    live.subscribers['cli'] = actor
    frames = []
    live.event_stream.observers.add(frames.append)
    runner._kanban_dispatcher_lock_handle = object()
    runner._kanban_sub_fail_counts = {}
    runner._running = True
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'local-wake.db'))
    kb.init_db()
    task_id = _completed_subscription(platform='local', chat_id=live.source.chat_id, chat_type=live.source.chat_type,
                                      user_id=live.source.user_id, delivery_mode='wake')
    conn = kbc.connect()
    try:
        for kind in extra_events:
            kb._append_event(conn, task_id, kind=kind)
    finally:
        conn.close()
    with pytest.MonkeyPatch.context() as tick:
        await _one_notifier_tick(tick, runner)
    _record_turns(runner)
    await authority._drain(ref)
    queued = []
    for start in [frame for frame in frames if frame['params']['type'] == 'message.start']:
        state = SessionState(ref.session_id)
        connection = SimpleNamespace(events=queue.Queue(), state=lambda _sid, state=state: state)
        connection.events.put(start)
        cli = SimpleNamespace(session_id=ref.session_id, _pending_input=queue.Queue())
        queue_admitted_turn(cli, SimpleNamespace(connection=connection))
        queued.append(cli._pending_input.get_nowait())
    return task_id, queued


@pytest.mark.asyncio
async def test_kanban_wake_into_a_local_chat_opens_an_idle_classic_cli_turn(tmp_path, monkeypatch):
    task_id, [notification] = await _kanban_wakes_into_a_local_chat(tmp_path, monkeypatch)
    assert notification.display_text == f'[kanban] Task {task_id} completed.'
    assert str(notification).startswith(notification.display_text + '\n')


@pytest.mark.asyncio
async def test_each_kanban_wake_of_a_split_batch_names_its_own_receipt(tmp_path, monkeypatch):
    from gateway import warning_notifications
    monkeypatch.setattr(warning_notifications, 'warning_notifications_enabled', lambda *_a, **_k: False)
    task_id, queued = await _kanban_wakes_into_a_local_chat(tmp_path, monkeypatch, 'crashed')
    assert [(n.notification_category, n.display_text) for n in queued] == [
        ('diagnostic', f'[kanban] Task {task_id} crashed (worker exited); dispatcher will retry.'),
        ('result', f'[kanban] Task {task_id} completed.')]
    assert all(str(n).startswith(n.display_text + '\n') for n in queued)


def _overdue_heartbeat(session_id):
    from hermes_cli.heartbeat import HeartbeatManager, save_heartbeat
    state = HeartbeatManager(session_id).set('status tick', 60)
    state.created_at = time.time() - 120  # one interval overdue
    save_heartbeat(session_id, state)


def _heartbeat_admissions(authority, ref):
    rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
    return [row for row in rows if row.payload.get('local_automation_v1', {}).get('heartbeat')]


@pytest.mark.asyncio
async def test_due_heartbeat_is_admitted_into_a_local_chat(tmp_path, monkeypatch):
    from gateway.run_heartbeat_restore import restore_heartbeat_watches
    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    _overdue_heartbeat(ref.session_id)
    await restore_heartbeat_watches(runner)
    await runner._heartbeat_poll_once(runner._heartbeat_watch)
    assert _heartbeat_admissions(authority, ref)


@pytest.mark.asyncio
async def test_overdue_heartbeat_fires_once_with_a_classic_cli_also_polling(tmp_path, monkeypatch):
    from gateway.run_heartbeat_restore import restore_heartbeat_watches
    from gateway.session_viewer_automation import invoke
    from hermes_cli.heartbeat import HeartbeatManager
    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    _overdue_heartbeat(ref.session_id)
    await restore_heartbeat_watches(runner)
    loop, claim, polled = asyncio.get_running_loop(), HeartbeatManager.due_prompt, []

    def due_prompt(self, now=None):
        # The CLI's due_prompt RPC (worker thread) has loaded the overdue row when the gateway poller claims it.
        if threading.current_thread() is not threading.main_thread() and not polled:
            polled.append(True)
            asyncio.run_coroutine_threadsafe(runner._heartbeat_poll_once(runner._heartbeat_watch), loop).result()
        return claim(self, now)

    monkeypatch.setattr(HeartbeatManager, 'due_prompt', due_prompt)
    cli = await asyncio.to_thread(invoke, runner, 'heartbeat', ref.session_id, 'due_prompt', [], {})
    assert polled
    assert len(_heartbeat_admissions(authority, ref)) + bool(cli['value']) == 1


async def _attached_cli(tmp_path, monkeypatch, request):
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_cli.goals import manager as goals
    from persistence_assembly import open_persistence
    runner, authority, _, _ = await _local(tmp_path, monkeypatch)
    # The RPC runs under the owner's profile scope, ``Path('default')`` here: keep it in tmp_path, on its db.
    monkeypatch.chdir(tmp_path)
    store = open_persistence(authority.persistence.scope)
    request.addfinalizer(store.close)
    monkeypatch.setattr(goals, '_get_session_db', lambda: store)
    cli = AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'default'})
    ref = create_local_session(authority, cli.actor, dict(request_id='cli', source='cli', model='fixture', toolsets=[]))
    cli.subscriptions[ref.session_id] = 'sub-1'

    async def automation(kind, call, *args):
        reply = await cli.dispatch({'id': 1, 'method': 'session.automation', 'params': {
            'session_id': ref.session_id, 'kind': kind, 'call': call, 'args': list(args), 'kwargs': {}}})
        return reply['result']
    return runner, authority, ref, automation


@pytest.mark.asyncio
async def test_a_classic_cli_driving_its_heartbeat_keeps_the_tick(tmp_path, monkeypatch, request):
    """The classic CLI paints only the ticks its own watchdog fires, so the poller leaves them to it."""
    from gateway.run_heartbeat_restore import restore_heartbeat_watches
    runner, authority, ref, automation = await _attached_cli(tmp_path, monkeypatch, request)
    await automation('heartbeat', 'set', 'status tick', 60)  # /heartbeat set starts the CLI's watchdog
    _overdue_heartbeat(ref.session_id)
    await restore_heartbeat_watches(runner)
    await runner._heartbeat_poll_once(runner._heartbeat_watch)
    assert not _heartbeat_admissions(authority, ref)
    assert 'status tick' in (await automation('heartbeat', 'due_prompt'))['value']


@pytest.mark.asyncio
async def test_a_classic_cli_without_a_heartbeat_watchdog_leaves_the_tick_to_the_poller(tmp_path, monkeypatch, request):
    """A CLI reopening a chat runs goal/loop reads but starts its watchdog only on /heartbeat set or resume."""
    from gateway.run_heartbeat_restore import restore_heartbeat_watches
    runner, authority, ref, automation = await _attached_cli(tmp_path, monkeypatch, request)
    _overdue_heartbeat(ref.session_id)
    await restore_heartbeat_watches(runner)
    await automation('goal', 'state')
    await automation('loop', 'state')
    await runner._heartbeat_poll_once(runner._heartbeat_watch)
    assert _heartbeat_admissions(authority, ref)


@pytest.mark.asyncio
async def test_a_classic_cli_resume_with_no_heartbeat_leaves_the_tick_to_the_poller(tmp_path, monkeypatch, request):
    """/heartbeat resume with nothing to resume starts no watchdog, so a heartbeat set later elsewhere still fires."""
    from gateway.run_heartbeat_restore import restore_heartbeat_watches
    runner, authority, ref, automation = await _attached_cli(tmp_path, monkeypatch, request)
    assert (await automation('heartbeat', 'resume'))['value'] is None
    _overdue_heartbeat(ref.session_id)  # Desktop sets it
    await restore_heartbeat_watches(runner)
    await runner._heartbeat_poll_once(runner._heartbeat_watch)
    assert _heartbeat_admissions(authority, ref)


@pytest.mark.asyncio
@pytest.mark.parametrize('live_adapters', [False, True], ids=['no-local-adapter-yet', 'in-gateway-ticker'])
@pytest.mark.parametrize('viewer', [False, True], ids=['unviewed', 'viewed'])
@pytest.mark.parametrize(('no_agent', 'display_role'), [(False, 'assistant'), (True, 'system')])
async def test_cron_result_for_a_local_origin_is_a_note_not_a_turn(
        tmp_path, monkeypatch, live_adapters, viewer, no_agent, display_role):
    from cron import scheduler_delivery as sd
    from hermes_cli.web_routers.sessions import _project_for_display
    from persistence.conversation.messages import ConversationRequest
    from tests.gateway.test_session_end_delegations import _record_turns
    from tests.gateway.test_unviewed_completion_notes import _target
    from tui_gateway import server
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    store = authority.persistence
    target = _target(runner, authority, ref)
    seed_messages(store, target, {'role': 'user', 'content': 'Before the scheduled report'})
    if viewer:
        authority.sessions[ref.session_id].subscribers['viewer'] = actor
    job = {'id': 'j1', 'name': 'digest', 'deliver': 'origin', 'no_agent': no_agent, 'script': 'collect.sh',
           'origin': {'platform': 'local', 'chat_id': ref.session_id}}
    # The ticker delivers from its own thread; the owner admits on its loop.
    error = await asyncio.to_thread(sd._deliver_result, job, 'CRON_RESULT_j1',
                                    adapters=runner.adapters if live_adapters else None,
                                    loop=asyncio.get_running_loop())
    assert error is None
    turns = _record_turns(runner)
    await authority._drain(ref)
    assert turns == [], 'the finished result must not cost a model turn'
    [row] = _admissions(authority, ref, 'CRON_RESULT_j1')
    assert row.outcome == 'completed'
    [_, note] = transcript_rows(store, target)
    assert 'CRON_RESULT_j1' in note['content']
    assert note['role'] == 'user' and note['display_metadata']['completion_admission'] == row.admission_id
    assert 'summarize for the chat' not in note['content'], 'no model framing on a note'
    seed_messages(store, target, {'role': 'user', 'content': note['content']})
    stored = transcript_rows(store, target)
    raw = conversation(store, target, ConversationRequest(include_row_ids=True))
    rest = _project_for_display(stored)
    rpc = server._history_to_messages(raw)
    assert [m['role'] for m in rest] == [m['role'] for m in rpc] == ['user', display_role, 'user']
    assert rest[1]['content'] == rpc[1]['text'] == note['content']
    assert rest[1]['id'] == rpc[1]['row_id'] == note['id']
    for key in ('timestamp', 'display_kind', 'display_metadata'):
        assert rest[1][key] == rpc[1][key] == note[key]
    assert note['display_metadata']['cron_result_source'] == ('script' if no_agent else 'agent')
    assert [m['role'] for m in raw] == [m['role'] for m in stored] == ['user'] * 3


def test_only_verified_local_cron_results_receive_display_attribution():
    from agent.history_commentary import project_history_commentary

    latest = ['cron', 'agent:work:local:dm:local-' + 'a' * 64, 'b' * 32]
    legacy = ['cron', 'agent:main:local:dm:20260101_120000_abcd', 'b' * 32]
    note = {'role': 'user', 'display_kind': 'internal_notification', 'content': 'Report complete'}
    receipt = {'completion_admission': 'c' * 32, 'completion_note': [json.dumps(latest)]}
    metadata_and_roles = [
        (receipt, 'system'),  # The persisted receipt predates author provenance.
        ({**receipt, 'completion_note': [json.dumps(legacy)]}, 'system'),
        ({**receipt, 'cron_result_source': 'agent'}, 'assistant'),
        ({**receipt, 'cron_result_source': 'unknown'}, 'user'),
        ({**receipt, 'cron_result_source': 'agent', 'notification_category': 'diagnostic'}, 'user'),
        ({**receipt, 'cron_result_source': 'agent', 'model_only': True}, 'user'),
        ({**receipt, 'completion_admission': 'invalid'}, 'user'),
        ({**receipt, 'completion_note': ['invalid']}, 'user'),
        ({**receipt, 'completion_note': [json.dumps(latest), json.dumps(legacy)]}, 'user'),
        ({**receipt, 'completion_note': [json.dumps(['completion', *latest[1:]])]}, 'user'),
        ({**receipt, 'completion_note': [json.dumps(['cron', 'agent:work:slack:dm:42', 'b' * 32])]}, 'user'),
    ]
    rows = [{**note, 'display_metadata': metadata} for metadata, _ in metadata_and_roles]
    assert project_history_commentary(rows) == [
        {**row, 'role': role} for row, (_, role) in zip(rows, metadata_and_roles, strict=True)
    ]
    assert all(row['role'] == 'user' for row in rows)


@pytest.mark.asyncio
async def test_cron_result_for_a_local_origin_without_its_owner_is_an_error(tmp_path, monkeypatch):
    from cron import scheduler_delivery as sd
    from gateway.session_cron import unbind_owner
    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    unbind_owner(authority)  # a standalone `hermes cron run`: no gateway in this process
    job = {'id': 'j1', 'name': 'digest', 'deliver': 'origin',
           'origin': {'platform': 'local', 'chat_id': ref.session_id}}
    error = await asyncio.to_thread(sd._deliver_result, job, 'CRON_RESULT_j1', adapters=runner.adapters,
                                    loop=asyncio.get_running_loop())
    assert error and 'local' in error
    assert not _admissions(authority, ref, 'CRON_RESULT_j1')
