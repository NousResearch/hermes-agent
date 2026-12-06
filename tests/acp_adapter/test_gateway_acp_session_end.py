"""ACP v0.9 has no per-session destroy: the last viewer leaving an idle ACP session is its end (#118216).

Real authority + SQLite. Without an ``ended_at`` writer on the gateway path, source='acp' rows stay
open forever and the ended-session guard keeps prune/archive away from them.
"""
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_read import session_row

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes


@pytest.mark.asyncio
async def test_last_viewer_or_shutdown_ends_only_idle_acp_sessions(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.run_runtime import settle_gateway_runtime
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import Submission
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': [], 'acp': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    db = authority.persistence

    def viewer():
        return AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'})

    owner = viewer().actor

    def create(source, request_id):
        ref = create_local_session(authority, owner, {'request_id': request_id, 'source': source,
                                                      'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
        return ref, db.bindings.receipt(ref.session_id).entry['session_id']

    def ended(target):
        row = session_row(db, target)
        return row['ended_at'] is not None, row['end_reason']

    async def resume(connection, ref):
        reply = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                           'params': {'session_id': ref.session_id}})
        assert 'result' in reply, reply

    try:
        acp, acp_row = create('acp', 'editor')
        gui, gui_row = create('gui', 'desktop')
        busy, busy_row = create('acp', 'busy-editor')
        _unseen, unseen_row = create('acp', 'unseen-editor')
        first, second = viewer(), viewer()
        for connection in (first, second):
            await resume(connection, acp)
            await resume(connection, gui)
        await resume(first, busy)
        authority._schedule = lambda ref: None
        await authority.submit(first.actor, Submission('queued', busy, {'text': 'later'}, 'queue'))

        await first.close()
        assert ended(acp_row) == (False, None), 'another viewer still holds the ACP session'
        assert ended(busy_row) == (False, None), 'a queued admission keeps the ACP session open'
        await second.close()
        assert ended(acp_row) == (True, 'acp_disconnect')
        assert ended(gui_row) == (False, None), 'only ACP sessions end on disconnect'
        assert ended(busy_row) == (False, None)

        # Gateway shutdown ends the ACP sessions nobody is viewing (never attached this run included).
        await settle_gateway_runtime(runner)
        assert ended(unseen_row) == (True, 'acp_disconnect')
        assert ended(busy_row) == (False, None) and ended(gui_row) == (False, None)
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_acp_session_left_mid_turn_ends_once_its_fifo_drains(tmp_path, monkeypatch):
    """The last viewer leaving during a turn cannot end the session; the drain going idle must."""
    import asyncio
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import Submission
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session

    release, started = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):  # the model turn; drain + settlement stay real
        started.set()
        await release.wait()
        return 'done'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'acp': [], 'gui': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    try:
        rows = {}
        for source in ('acp', 'gui'):
            viewer = AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'})
            ref = create_local_session(authority, viewer.actor, {'request_id': source, 'source': source,
                                       'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
            target = authority.persistence.bindings.receipt(ref.session_id).entry['session_id']
            reply = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': ref.session_id}})
            assert 'result' in reply, reply
            started.clear()
            await authority.submit(viewer.actor, Submission(source + '-turn', ref, {'text': 'work'}, 'queue'))
            await asyncio.wait_for(started.wait(), 10)  # the turn is running, not merely queued
            await viewer.close()
            assert session_row(authority.persistence, target)['ended_at'] is None, 'running work keeps the session open'
            rows[source] = ref, target
        release.set()
        for ref, _ in rows.values():
            await authority.sessions[ref.session_id].task
        acp_row = session_row(authority.persistence, rows['acp'][1])
        assert (acp_row['ended_at'] is not None, acp_row['end_reason']) == (True, 'acp_disconnect')
        assert session_row(authority.persistence, rows['gui'][1])['ended_at'] is None, 'only ACP sessions end on idle'
    finally:
        store.close_all_db_handles()


def _finalizing_runner(store, monkeypatch):
    """A runner with the gateway's real bounded finalize; the Relay coordinator and plugin hooks
    record what reaches them."""
    from types import MethodType

    from agent import relay_runtime
    from gateway.run_shutdown_session_end import GatewaySessionEndMixin
    from hermes_cli import observability, plugins

    closed, hooks = [], []
    monkeypatch.setattr(relay_runtime, 'SESSION_COORDINATOR', SimpleNamespace(
        finalize_conversation=lambda **kwargs: closed.append(kwargs['session_id'])))
    monkeypatch.setattr(observability, 'observe_lifecycle', lambda *args, **kwargs: None)
    monkeypatch.setattr(plugins, 'invoke_hook', lambda name, **kwargs: hooks.append((name, kwargs)) or [])

    async def housekeeping(func, *args):
        return func(*args)

    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _FINALIZE_TIMEOUT_S=10.0,
                             _run_housekeeping_in_executor=housekeeping,
                             _run_release_in_profile_scope=lambda target, args, key: target(*args))
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    runner._finalize_session_off_loop = MethodType(GatewaySessionEndMixin._finalize_session_off_loop, runner)
    return runner, closed, hooks


@pytest.mark.asyncio
async def test_acp_disconnect_finalizes_the_session_once(tmp_path, monkeypatch):
    """The disconnect that ends an ACP session closes its Relay conversation and fires plugin
    ``on_session_finalize`` once; a later disconnect from the already ended row finalizes nothing."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'acp': [], 'gui': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner, closed, hooks = _finalizing_runner(store, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    db = authority.persistence
    try:
        def viewer():
            return AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'})

        async def visit(ref):
            connection = viewer()
            reply = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                               'params': {'session_id': ref.session_id}})
            assert 'result' in reply, reply
            await connection.close()

        owner = viewer().actor
        refs = {source: create_local_session(authority, owner, {'request_id': source, 'source': source,
                                             'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
                for source in ('acp', 'gui')}
        target = db.bindings.receipt(refs['acp'].session_id).entry['session_id']

        await visit(refs['acp'])
        await visit(refs['gui'])
        assert session_row(db, target)['end_reason'] == 'acp_disconnect'
        assert closed == [target], 'the ACP Relay conversation closes once; the GUI session stays open'
        assert [(name, kwargs['session_id'], kwargs['platform'], kwargs['reason']) for name, kwargs in hooks] == [
            ('on_session_finalize', target, 'acp', 'acp_disconnect')]

        await visit(refs['acp'])  # the row is already ended: nothing new ends, nothing finalizes again
        assert closed == [target]
        assert len(hooks) == 1
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_acp_session_ended_at_idle_finalizes_once_with_a_pending_close(tmp_path, monkeypatch):
    """The last viewer closes mid-turn: the drain's idle point ends the ACP row and finalizes it, and
    the viewer's own pending close, settled right after, does not finalize it a second time."""
    import asyncio
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import Submission
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session

    release, started = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):  # the model turn; drain + settlement stay real
        started.set()
        await release.wait()
        return 'done'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'acp': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner, closed, hooks = _finalizing_runner(store, monkeypatch)
    runner._evict_cached_agent_at_boundary = lambda route: None
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    try:
        viewer = AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'})
        ref = create_local_session(authority, viewer.actor, {'request_id': 'acp', 'source': 'acp',
                                   'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
        target = authority.persistence.bindings.receipt(ref.session_id).entry['session_id']
        reply = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': ref.session_id}})
        assert 'result' in reply, reply
        await authority.submit(viewer.actor, Submission('turn', ref, {'text': 'work'}, 'queue'))
        await asyncio.wait_for(started.wait(), 10)
        reply = await viewer.dispatch({'id': 2, 'method': 'session.detach', 'params': {
            'session_id': ref.session_id, 'subscription_id': reply['result']['subscription_id'],
            'end_reason': 'acp_close'}})
        assert 'result' in reply, reply
        assert closed == [] and hooks == [], 'running work keeps the session open'

        release.set()
        await authority.sessions[ref.session_id].task
        assert session_row(authority.persistence, target)['end_reason'] == 'acp_disconnect'
        assert ref.session_id not in authority.pending_closes
        assert closed == [target]
        assert [name for name, _ in hooks] == ['on_session_finalize']
    finally:
        store.close_all_db_handles()
