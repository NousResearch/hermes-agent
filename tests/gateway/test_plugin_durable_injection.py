"""``PluginContext.inject_message_durable``: a plugin's keyed turn whose ``True`` is the session
authority's durable admission, not a scheduling acknowledgement.

The plugin names the delivery (``delivery_id``); the same delivery into the same conversation of
the plugin's own profile is one durable FIFO row however often, and across however many owner
restarts, it is offered again. ``True`` means that row is committed (now, or by an earlier call with
the same body); everything else is ``False``: another body under the same id, no session authority
for the plugin's profile, no live gateway, a refused admission. There is never a fallback to the
classic CLI queue, the TUI host or the unkeyed adapter path.

Real GatewayRunner, SessionAuthority and SQLite state.db (reopened across a real owner restart);
the agent turn and the Discord transport are scripted.
"""
import asyncio
import json
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import MagicMock

import hermes_yaml as yaml
import pytest

from persistence_assembly import close_stores_under
from tests.gateway.test_plugin_cards import _dm_chat, _serve, _settled
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _human, _restart
from tests.waiting import async_wait_until

PLUGIN = 'evbus'


def _grant(home, name=PLUGIN):
    (home / 'config.yaml').write_text(yaml.safe_dump(
        {'plugins': {'entries': {name: {'allow_gateway_injection': True}}}}), encoding='utf-8')


def _ctx(name=PLUGIN, home=None):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
    manager = PluginManager()
    if home is not None:
        manager.home_path = home
    return PluginContext(PluginManifest(name=name, source='user', key=name), manager)


async def _durable(ctx, content, **target):
    """From the plugin's own supervisor thread, where no session is bound."""
    return await asyncio.to_thread(ctx.inject_message_durable, content, **target)


def _plugin_rows(persistence, session_id):
    rows = persistence.admissions.list(session_id=session_id, pending_only=False)
    return [row for row in rows if row.request_id.startswith('["plugin"')]


def _delivery(rows, delivery_id):
    return [row for row in rows if json.loads(row.request_id)[-1] == delivery_id]


@pytest.mark.asyncio
async def test_durable_delivery_replays_across_an_owner_restart(tmp_path, monkeypatch):
    """One row per delivery id on the real state.db: a retry after the owner restarted answers
    ``True`` from the row the first call committed, a distinct id is a second row, and the same id
    with another body is refused without touching the committed row."""
    from persistence_assembly import open_persistence, profile_scope
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    _grant(tmp_path)
    _serve(runner, monkeypatch)
    route = authority.sessions[ref.session_id].route
    _human(authority, ref, 'human', 'FIRST')  # the plugin rows stay queued behind it
    ctx = _ctx()

    assert await _durable(ctx, 'decision A', session_key=route, delivery_id='evt-1') is True
    assert len(_delivery(_plugin_rows(authority.persistence, ref.session_id), 'evt-1')) == 1

    runner, authority = await _restart(tmp_path, monkeypatch, authority)
    try:
        _serve(runner, monkeypatch)
        assert await _durable(ctx, 'decision A', session_key=route, delivery_id='evt-1') is True, \
            'the retry after a restart is the committed row'
        assert await _durable(ctx, 'decision B', session_key=route, delivery_id='evt-2') is True
        assert await _durable(ctx, 'decision CHANGED', session_key=route, delivery_id='evt-1') is False, \
            'the same delivery id with another body is never admitted'
        rows = _plugin_rows(authority.persistence, ref.session_id)
        assert len(rows) == 2, rows
        assert [row.payload['text'] for row in _delivery(rows, 'evt-1')] == ['decision A']
        assert [row.payload['text'] for row in _delivery(rows, 'evt-2')] == ['decision B']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)

    reread = open_persistence(profile_scope(home=tmp_path))
    try:
        rows = _plugin_rows(reread, ref.session_id)
        assert sorted(row.payload['text'] for row in rows) == ['decision A', 'decision B']
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_a_delivery_id_is_bound_to_its_first_target(tmp_path, monkeypatch):
    """The id names one notice for one session key: offered again for another live session of the
    same profile it is refused and nothing is queued there, and the first target still replays."""
    from gateway.session_local import create_local_session
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        _grant(tmp_path)
        _serve(runner, monkeypatch)
        other = create_local_session(authority, actor, dict(request_id='lc7-other', source='cli', model='fixture',
                                                            toolsets=[]))
        route, other_route = authority.sessions[ref.session_id].route, authority.sessions[other.session_id].route
        assert route != other_route
        ctx = _ctx()

        assert await _durable(ctx, 'decision A', session_key=route, delivery_id='evt-1') is True
        assert await _durable(ctx, 'decision A', session_key=other_route, delivery_id='evt-1') is False, \
            'the same delivery id for another target is never admitted'
        assert _plugin_rows(authority.persistence, other.session_id) == []
        assert await _durable(ctx, 'decision A', session_key=route, delivery_id='evt-1') is True
        assert [row.payload['text'] for row in _plugin_rows(authority.persistence, ref.session_id)] == ['decision A']
        assert await _durable(ctx, 'decision B', session_key=other_route, delivery_id='evt-2') is True
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_scheduling_ack_is_not_a_durable_ack(tmp_path, monkeypatch):
    """``inject_message`` answers ``True`` once the gateway scheduled the dispatch, even when the
    authority then refuses it; ``inject_message_durable`` answers that refusal with ``False``, and
    ``True`` only once the row is committed."""
    from gateway.session_authority import SessionAuthority
    from persistence.core.errors import AuthorityRefusal
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        _grant(tmp_path)
        _serve(runner, monkeypatch)
        runner._background_tasks = set()
        route = authority.sessions[ref.session_id].route
        ctx = _ctx()
        ctx._manager.set_gateway_message_injector(runner, runner._schedule_plugin_message_injection)
        refused = []
        original = SessionAuthority.admit_automation

        async def full(self, *args, **kwargs):
            refused.append(args[2])
            raise AuthorityRefusal('queue_full')
        monkeypatch.setattr(SessionAuthority, 'admit_automation', full)

        assert await asyncio.to_thread(ctx.inject_message, 'queued only', session_key=route) is True
        await async_wait_until(lambda: len(refused) == 1, what='the scheduled dispatch to be refused')
        assert await _durable(ctx, 'durable', session_key=route, delivery_id='evt-q') is False
        assert len(refused) == 2 and _plugin_rows(authority.persistence, ref.session_id) == []

        monkeypatch.setattr(SessionAuthority, 'admit_automation', original)
        assert await _durable(ctx, 'durable', session_key=route, delivery_id='evt-q') is True
        assert [row.payload['text'] for row in _plugin_rows(authority.persistence, ref.session_id)] == ['durable']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_no_authority_or_no_gateway_is_false_with_no_fallback(tmp_path, monkeypatch):
    """Every refusal is ``False`` with nothing queued anywhere: the classic CLI queue, the TUI and
    unkeyed gateway injectors and the adapter path are never used instead."""
    import gateway.session_authorities as authorities
    from gateway import run
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        _grant(tmp_path)
        route = authority.sessions[ref.session_id].route
        ctx = _ctx()
        cli = SimpleNamespace(_agent_running=False, _pending_input=SimpleQueue(), _interrupt_queue=SimpleQueue())
        ctx._manager._cli_ref = cli
        tui, unkeyed = MagicMock(return_value=True), MagicMock(return_value=True)
        ctx._manager.set_tui_message_injector(object(), tui)
        ctx._manager.set_gateway_message_injector(object(), unkeyed)

        async def no_turn(event):
            raise AssertionError(f'never the adapter path: {event.text!r}')
        runner._handle_message = no_turn

        # No live gateway in this process.
        monkeypatch.setattr(run, '_gateway_runner_ref', lambda: None)
        assert await _durable(ctx, 'x', session_key=route, delivery_id='evt-1') is False

        # A gateway that predates the API.
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(run, '_gateway_runner_ref', lambda: SimpleNamespace(_running=True, _gateway_loop=loop))
        assert await _durable(ctx, 'x', session_key=route, delivery_id='evt-1') is False

        _serve(runner, monkeypatch)
        # No session authority serves the plugin's profile.
        with monkeypatch.context() as patched:
            patched.setattr(authorities, 'authority_for_home', lambda _runner, _home: None)
            assert await _durable(ctx, 'x', session_key=route, delivery_id='evt-1') is False
        # Another profile's plugin with the same delivery id.
        other = tmp_path / 'profiles' / 'beta'
        other.mkdir(parents=True)
        _grant(other)
        assert await _durable(_ctx(home=other), 'x', session_key=route, delivery_id='evt-1') is False
        # Malformed calls and an unknown session.
        for bad in ({'session_key': route, 'delivery_id': ''}, {'session_key': route, 'delivery_id': 'has space'},
                    {'session_key': route, 'delivery_id': 'x' * 200}, {'session_key': '', 'delivery_id': 'evt-1'},
                    {'session_key': 'agent:main:local:dm:nobody', 'delivery_id': 'evt-1'}):
            assert await _durable(ctx, 'x', **bad) is False, bad
        assert await _durable(ctx, '', session_key=route, delivery_id='evt-1') is False
        # No consent (``allow_gateway_injection`` is granted per plugin).
        assert await _durable(_ctx('ungranted'), 'x', session_key=route, delivery_id='evt-1') is False

        assert cli._pending_input.empty() and cli._interrupt_queue.empty()
        tui.assert_not_called()
        unkeyed.assert_not_called()
        assert _plugin_rows(authority.persistence, ref.session_id) == []
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_messaging_delivery_is_one_turn_per_id(monkeypatch):
    """A Discord DM with a committed human turn: each delivery id runs as one plugin turn, a retry
    after that turn settled is the same row (no second turn), another body under it is refused."""
    from gateway.platforms.event import MessageEvent
    runner, adapter, authority, source, _sent, turns = await _dm_chat(monkeypatch)
    key = runner.session_store._generate_session_key(source)
    settled = _settled(runner, authority, key)
    try:
        await adapter.handle_message(MessageEvent(text='A', source=source, message_id='A'))
        await async_wait_until(settled, what='the human turn to settle')
        from pathlib import Path
        from hermes_constants import get_hermes_home
        _grant(Path(get_hermes_home()))
        _serve(runner, monkeypatch)
        ctx = _ctx()

        assert await _durable(ctx, 'decision A', session_key=key, delivery_id='evt-1') is True
        await async_wait_until(lambda: 'decision A' in turns, what='the plugin turn')
        await async_wait_until(settled, what='the plugin turn to settle')
        assert await _durable(ctx, 'decision A', session_key=key, delivery_id='evt-1') is True
        assert await _durable(ctx, 'decision CHANGED', session_key=key, delivery_id='evt-1') is False
        assert await _durable(ctx, 'decision B', session_key=key, delivery_id='evt-2') is True
        await async_wait_until(lambda: 'decision B' in turns, what='the second plugin turn')
        await async_wait_until(settled, what='every turn to settle')

        assert turns == ['A', 'decision A', 'decision B'], turns
        owner = authority.logical_owner(runner.session_store.peek_session_id(key))
        rows = _plugin_rows(authority.persistence, owner)
        assert sorted(row.payload['text'] for row in rows) == ['decision A', 'decision B']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def test_plugin_host_refuses_durable_injection():
    """``plugins.isolation: host``: the durable answer is the gateway loop's own admission in the
    Hermes process, so a hosted plugin's call raises instead of answering a guess."""
    from hermes_cli.plugin_host_child import RemotePluginContext
    from hermes_cli.plugin_host_wire import PluginHostUnsupported
    from hermes_cli.plugin_isolation import HOST_UNSUPPORTED_CTX_METHODS

    assert 'inject_message_durable' in HOST_UNSUPPORTED_CTX_METHODS
    remote = RemotePluginContext(None, PLUGIN, {'ctx_methods': ['inject_message_durable']})
    with pytest.raises(PluginHostUnsupported, match='inject_message_durable'):
        remote.inject_message_durable('x', session_key='agent:main:local:dm:x', delivery_id='evt-1')
