"""Producers that target a local (Desktop/TUI/CLI) chat reach its owner's FIFO (#143547 KB-22, RT-90, CRON-11).

``LocalSessionAdapter`` has no message handler and its ``send()`` only acknowledges (a turn's output
rides the event stream), so a Kanban wake, a due heartbeat or a cron result that took the messaging
adapter path was refused or silently dropped.
"""
import asyncio
import contextlib
import threading
import time

import pytest

from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_read import transcript_rows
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
async def test_cron_result_for_a_local_origin_is_a_note_not_a_turn(tmp_path, monkeypatch, live_adapters, viewer):
    from cron import scheduler_delivery as sd
    from tests.gateway.test_session_end_delegations import _record_turns
    from tests.gateway.test_unviewed_completion_notes import _target
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    if viewer:
        authority.sessions[ref.session_id].subscribers['viewer'] = actor
    job = {'id': 'j1', 'name': 'digest', 'deliver': 'origin',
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
    [note] = [m for m in transcript_rows(authority.persistence, _target(runner, authority, ref))
              if 'CRON_RESULT_j1' in str(m.get('content'))]
    assert note['role'] == 'user' and note['display_metadata']['completion_admission'] == row.admission_id
    assert 'summarize for the chat' not in note['content'], 'no model framing on a note'


@pytest.mark.asyncio
async def test_cron_job_created_elsewhere_delivers_into_the_local_chat_it_names(tmp_path, monkeypatch):
    """``local:<chat_id>`` names the chat itself: a job set up from Discord passes preflight and its
    result lands in that chat as a note, not back in Discord."""
    from cron import scheduler_delivery as sd
    from cron.scheduler_preflight import _preflight_check_delivery
    from tests.gateway.test_session_end_delegations import _record_turns
    from tests.gateway.test_unviewed_completion_notes import _target
    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    job = {'id': 'j1', 'name': 'digest', 'deliver': f'local:{ref.session_id}',
           'origin': {'platform': 'discord', 'chat_id': '123'}}
    assert _preflight_check_delivery(job) is None
    error = await asyncio.to_thread(sd._deliver_result, job, 'CRON_RESULT_j1', adapters=runner.adapters,
                                    loop=asyncio.get_running_loop())
    assert error is None
    turns = _record_turns(runner)
    await authority._drain(ref)
    assert turns == []
    [note] = [m for m in transcript_rows(authority.persistence, _target(runner, authority, ref))
              if 'CRON_RESULT_j1' in str(m.get('content'))]
    assert note['role'] == 'user'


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


_REFUSED = ['marker_aged_out', 'row_without_receipt', 'legacy_marker_only', 'identity_mismatch', 'unreadable_receipt']
# Stored receipts too damaged to name the chat's segments: not JSON, or JSON that is not a receipt.
_UNREADABLE = {'unreadable_receipt': '{', 'empty_object_receipt': '{}', 'array_receipt': '[]'}
# Readable receipts that no longer open, as SQL over the stored JSON: one missing its frozen policy, and ones naming
# another principal (with or without that policy) or a route outside this profile's namespace.
_RENAMED = {'receipt_without_policy': ("json_remove(value, '$.policy')", ()),
            'foreign_principal': ("json_set(value, '$.principal_id', ?)", ('another-principal',)),
            'foreign_principal_without_policy': ("json_remove(json_set(value, '$.principal_id', ?), '$.policy')",
                                                 ('another-principal',)),
            'foreign_route': ("json_set(value, '$.route', ?)", ('agent:other:local:dm:elsewhere',))}


async def _edited_chat(tmp_path, monkeypatch, case):
    """A local chat whose stored state is *case*, closed unless ``open_*``; ``repair()`` puts the store back."""
    import sqlite3
    from contextlib import closing
    from dataclasses import replace
    from gateway.session_mutations import mutate_session, retire_live_sessions
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    sid, source = ref.session_id, authority.sessions[ref.session_id].source
    path = authority.persistence.scope.profile_dir / 'state.db'
    policy, retired = 'gateway.local_policy.v1:' + sid, 'gateway.retired_session.v1.' + sid
    with closing(sqlite3.connect(path)) as db:
        saved = db.execute('SELECT value FROM state_meta WHERE key=?', (policy,)).fetchone()[0]
        key = db.execute('SELECT session_key FROM sessions WHERE id=?', (sid,)).fetchone()[0]
    if case in ('deleted', 'marker_aged_out'):
        await mutate_session(authority, replace(actor, capabilities=actor.capabilities | {'session:control'}), ref, {
            'session_id': sid, 'request_id': 'delete', 'expected_revision': 0, 'expected_generation': 0,
            'operation': 'delete', 'payload': {}})
    elif not case.startswith('open_'):
        retire_live_sessions(authority, [sid])

    def write(*statements):
        with closing(sqlite3.connect(path)) as db, db:
            for sql, params in statements:
                db.execute(sql, params)
    drop = ('DELETE FROM state_meta WHERE key=?', (policy,))
    write(*{'deleted': [], 'closed': [], 'marker_aged_out': [('DELETE FROM state_meta WHERE key=?', (retired,))],
            'row_without_receipt': [drop],
            'legacy_marker_only': [drop, ('INSERT INTO state_meta(key,value) VALUES(?,?)',
                                          ('gateway.local_legacy.v1:' + sid, '{}'))],
            'identity_mismatch': [('UPDATE sessions SET session_key=? WHERE id=?', ('agent:main:local:dm:other', sid))],
            **{name: [('UPDATE state_meta SET value=? WHERE key=?', (value, policy))]
               for name, value in _UNREADABLE.items()},
            **{name: [(f'UPDATE state_meta SET value={expr} WHERE key=?', (*args, policy))]
               for name, (expr, args) in _RENAMED.items()}}[case.removeprefix('open_')])
    return runner, authority, ref, source, lambda: write(
        drop, ('INSERT INTO state_meta(key,value) VALUES(?,?)', (policy, saved)),
        ('UPDATE sessions SET session_key=? WHERE id=?', (key, sid)))


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['deleted', *_REFUSED, 'open_identity_mismatch', 'open_unreadable_receipt'])
async def test_kanban_drops_only_a_proven_deleted_chat_and_paces_the_rest(tmp_path, monkeypatch, caplog, case):
    """#155582/#169556: a deleted chat's subscription ends on the first tick. A chat that only cannot be opened keeps
    its subscription and event, is not retried every 5 s, and gets its wake as soon as it restores. Being open is not proof: an open chat's
    stored receipt can be the damaged one."""
    from gateway.session_local_recovery import restore_local_session
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from tests.gateway.test_kanban_wake_scope import _completed_subscription, _one_notifier_tick
    runner, authority, ref, source, repair = await _edited_chat(tmp_path, monkeypatch, case)
    sid = ref.session_id
    runner._kanban_dispatcher_lock_handle, runner._kanban_sub_fail_counts = object(), {}
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'gone.db'))
    kb.init_db()
    task_ids = [_completed_subscription(platform='local', chat_id=sid, chat_type=source.chat_type,
                                        user_id=source.user_id, notifier_profile='default') for _ in range(2)]

    async def tick():
        runner._running = True
        with pytest.MonkeyPatch.context() as patched:
            await _one_notifier_tick(patched, runner)
        with contextlib.closing(kbc.connect()) as conn:
            return [len(kbn.unseen_events_for_sub(conn, task_id=t, platform='local', chat_id=sid, kinds=['completed'])[1])
                    if kbn.list_notify_subs(conn, t) else None for t in task_ids]
    if case == 'deleted':
        from hermes_cli.loops import LoopManager, load_loop, save_loop
        LoopManager(session_id=sid).set('check', interval_seconds=30)
        loop = load_loop(sid)
        loop.route = {'platform': 'local', 'chat_id': sid, 'chat_type': source.chat_type, 'user_id': source.user_id}
        loop.next_due_at = 0
        save_loop(sid, loop)
        await runner._loop_wakeup_fire_one(sid, loop, time.time(), set())
        assert load_loop(sid).status == 'cleared'  # it came due again every interval, forever
        assert await tick() == [None, None]
        assert 'receipt refused' not in caplog.text
        return
    assert await tick() == [1, 1]
    assert await tick() == [1, 1]
    assert caplog.text.count('receipt refused') == 1, 'one try per chat, not one per card per tick'
    if case != 'marker_aged_out':  # its row is gone for good
        repair()
        restore_local_session(authority, sid)
        assert await tick() == [0, 0]
        assert all(len(_admissions(authority, ref, t)) == 1 for t in task_ids)


@pytest.mark.asyncio
async def test_a_wake_for_a_compressed_segment_reaches_the_chat_that_owns_it(tmp_path, monkeypatch):
    """#158487: a segment has no receipt of its own, but its chat is alive; only the receipt's lineage names it."""
    import json
    import sqlite3
    from contextlib import closing
    from gateway.session_automation import admit_route_wake
    from gateway.session_identity import replace_source
    from gateway.session_mutations import retire_live_sessions
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    sid, source = ref.session_id, authority.sessions[ref.session_id].source
    key = 'gateway.local_policy.v1:' + sid
    with closing(sqlite3.connect(authority.persistence.scope.profile_dir / 'state.db')) as db, db:
        receipt = json.loads(db.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()[0])
        receipt['lineage'], receipt['entry']['session_id'] = [sid, 'segment'], 'segment'
        db.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(receipt), key))
        db.execute("UPDATE sessions SET ended_at=2, end_reason='compression' WHERE id=?", (sid,))
        for new, parent in (('segment', sid), ('stranger', None)):
            db.execute("INSERT INTO sessions(id,source,started_at,parent_session_id,chat_id,session_key,user_id,chat_type) "
                       'SELECT ?,source,3,?,chat_id,session_key,user_id,chat_type FROM sessions WHERE id=?', (new, parent, sid))
    retire_live_sessions(authority, [sid])  # closed: the wake opens it again
    adapter = runner._adapter_for_source(source)
    assert await admit_route_wake(runner, adapter, replace_source(source, chat_id='segment'), 'SEGMENT_WAKE', 'kanban-wake')
    assert len(_admissions(authority, ref, 'SEGMENT_WAKE')) == 1
    with pytest.raises(AuthorityRefusal):  # a copied chat_id is not lineage
        await admit_route_wake(runner, adapter, replace_source(source, chat_id='stranger'), 'STRANGER_WAKE', 'kanban-wake')
    assert not _admissions(authority, ref, 'STRANGER_WAKE')


@pytest.mark.asyncio
async def test_a_paused_loop_scan_never_tries_a_refused_receipt(tmp_path, monkeypatch, caplog):
    """#155582 follow-up: under ``hermes pause`` a due loop on a chat whose receipt is refused stays due and quiet;
    each scan used to retry the receipt before the pause gate, logging a refusal every few seconds."""
    from agent.estop import disengage, engage
    from hermes_cli.loops import LoopManager, load_loop, save_loop
    runner, authority, ref, source, _repair = await _edited_chat(tmp_path, monkeypatch, 'row_without_receipt')
    sid = ref.session_id
    LoopManager(session_id=sid).set('check', interval_seconds=30)
    loop = load_loop(sid)
    loop.route = {'platform': 'local', 'chat_id': sid, 'chat_type': source.chat_type, 'user_id': source.user_id}
    loop.next_due_at = 0
    save_loop(sid, loop)
    engage('test')
    try:
        for _ in range(5):
            await runner._loop_wakeup_fire_one(sid, load_loop(sid), time.time(), set())
    finally:
        disengage()
    assert caplog.text.count('receipt refused') == 0
    assert load_loop(sid).status != 'cleared'  # refused is not deleted: the loop waits out the pause
    assert sid not in authority.sessions  # a paused scan restores nothing


@pytest.mark.asyncio
@pytest.mark.parametrize('case', [*(case for case in _REFUSED if case != 'marker_aged_out'),  # that row is gone already
                                  'empty_object_receipt', 'array_receipt', 'receipt_without_policy'])
async def test_its_owner_can_delete_a_local_chat_that_no_longer_opens(tmp_path, monkeypatch, case):
    """#155582: a chat whose receipt is refused could not be removed (503 storage_unavailable on every delete), so
    the client kept it and retried forever. Its row's owner deletes it; anyone else and any other edit stay refused,
    and a receipt too damaged to name the chat's segments (`{`, `{}`, `[]`) still refuses (bounded, not a crash)."""
    from dataclasses import replace
    from gateway.session_mutations import mutate_session
    _runner, authority, ref, _source, _repair = await _edited_chat(tmp_path, monkeypatch, case)
    sid, store = ref.session_id, authority.persistence
    owner = replace(_row_owner(authority, ref), capabilities=frozenset({'session:read', 'session:control'}))

    def edit(actor, operation, payload, request_id):
        return mutate_session(authority, actor, ref, {
            'session_id': sid, 'request_id': request_id, 'expected_revision': store.sessions.get(sid).runtime_revision,
            'expected_generation': 0, 'operation': operation, 'payload': payload})
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        await edit(owner, 'rename', {'title': 'still broken'}, 'rename')
    with pytest.raises(AuthorityRefusal, match='permission_denied'):
        await edit(replace(owner, subject='someone-else'), 'delete', {}, 'stranger')
    assert store.sessions.get(sid) is not None
    if case in _UNREADABLE:  # its lineage is unreadable, so what a delete would take is unknown
        with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
            await edit(owner, 'delete', {}, 'delete')
        assert store.sessions.get(sid) is not None
        return
    result = await edit(owner, 'delete', {}, 'delete')
    assert result['deleted_ids'] == [sid] and store.sessions.get(sid) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('case, refusal', [('foreign_principal', 'permission_denied'),
                                           ('foreign_principal_without_policy', 'permission_denied'),
                                           ('foreign_route', 'storage_unavailable')])
async def test_a_receipt_that_still_names_its_owner_decides_who_deletes_it(tmp_path, monkeypatch, case, refusal):
    """#155582: the unopenable-chat delete trusted the stored row's user even when the receipt still read back and
    named another principal, or a route outside this profile. The receipt's principal (read from its raw JSON, so a
    missing ``policy`` does not hide it) owns the delete, and a foreign route keeps the refusal, even for an operator."""
    from dataclasses import replace
    from gateway.session_mutations import mutate_session
    _runner, authority, ref, _source, _repair = await _edited_chat(tmp_path, monkeypatch, case)
    sid, store = ref.session_id, authority.persistence
    row_owner = replace(_row_owner(authority, ref), capabilities=frozenset({'session:read', 'session:control'}))

    def delete(actor, request_id):
        return mutate_session(authority, actor, ref, {
            'session_id': sid, 'request_id': request_id, 'expected_revision': store.sessions.get(sid).runtime_revision,
            'expected_generation': 0, 'operation': 'delete', 'payload': {}})
    with pytest.raises(AuthorityRefusal, match=refusal):
        await delete(row_owner, 'row-owner')
    assert store.sessions.get(sid) is not None
    if refusal == 'storage_unavailable':  # another profile's chat: no capability makes it this one's
        operator = replace(row_owner, capabilities=row_owner.capabilities | {'session:operator'})
        with pytest.raises(AuthorityRefusal, match=refusal):
            await delete(operator, 'operator')
        assert store.sessions.get(sid) is not None
        return
    # The principal it names passes the owner check; its write still validates the receipt's lineage, which no longer
    # derives from that principal, so what the delete would take is unknown and it refuses (bounded, the row stays).
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        await delete(replace(row_owner, subject='another-principal'), 'named')
    assert store.sessions.get(sid) is not None


@pytest.mark.asyncio
async def test_only_an_unreadable_receipt_falls_back_to_delete(tmp_path, monkeypatch):
    """#155582: any refused receipt fell back to the owner's delete. A refusal that is not ``storage_unavailable``
    (here a stale epoch from the lineage check) is the delete's answer too, and the chat stays."""
    from dataclasses import replace
    from gateway.session_mutations import mutate_session
    _runner, authority, ref, _source, _repair = await _edited_chat(tmp_path, monkeypatch, 'closed')
    sid, store = ref.session_id, authority.persistence

    def stale(self, receipt):
        raise AuthorityRefusal('stale_epoch')
    monkeypatch.setattr(type(store.bindings), 'validate_lineage', stale)
    owner = replace(_row_owner(authority, ref), capabilities=frozenset({'session:read', 'session:control'}))
    with pytest.raises(AuthorityRefusal, match='stale_epoch'):
        await mutate_session(authority, owner, ref, {
            'session_id': sid, 'request_id': 'delete', 'expected_revision': store.sessions.get(sid).runtime_revision,
            'expected_generation': 0, 'operation': 'delete', 'payload': {}})
    assert store.sessions.get(sid) is not None


def _row_owner(authority, ref):
    from gateway.session_contract import SessionActor
    row = authority.persistence.sessions.get(ref.session_id)
    return SessionActor(row.user_id, authority.profile_id, frozenset({'session:read'}), 'fixture')
