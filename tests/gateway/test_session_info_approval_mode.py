"""Canonical ``session.info`` carries the profile's ``approvals.mode``, and the gateway re-publishes it
to that profile's open chats when the mode changes, whoever wrote it: the owner's own ``config.set``
at once, any other writer (a settings save, ``hermes config set``, a hand edit) through the change
watcher's config signature."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from tests.gateway.fixtures.local_recovery_probe import rpc, websocket
from tests.gateway.test_session_busy_controls import owner
from tests.gateway.test_session_create_tier_cwd import _owner
from tests.gateway.test_session_tui_config import _rpc_and_events

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')


def _record_publishes(authority, published):
    for live in authority.sessions.values():
        stream = live.event_stream
        if getattr(stream, '_approval_probe', False):
            continue
        inner = stream.publish

        def publish(session_id, payload, *args, _inner=inner, **kwargs):
            published.append((session_id, kwargs.get('event_type'), dict(payload)))
            return _inner(session_id, payload, *args, **kwargs)
        stream.publish, stream._approval_probe = publish, True


def _save_mode_like_a_settings_save(home, edit):
    """The dashboard's ``PUT /api/config`` write: ``load_config`` + ``save_config`` under the profile."""
    from gateway.run import _profile_runtime_scope
    from hermes_cli.config import load_config, save_config
    with _profile_runtime_scope(home):
        config = load_config()
        edit(config)
        save_config(config)


async def _watch_pass():
    from tui_gateway import server
    await asyncio.to_thread(server._broadcast_watched_changes)
    for _ in range(5):  # the watcher thread hands its publish to the owner loop
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_each_profile_session_sees_its_own_mode_and_a_saved_change_reaches_only_that_profile(
        tmp_path, monkeypatch):
    from gateway import run_api
    from gateway.session_authorities import SessionAuthorities
    from tui_gateway import server

    root, beta = tmp_path / 'root', tmp_path / 'root' / 'profiles' / 'beta'
    route = {'model': {'default': 'm', 'provider': 'custom'}}
    owners = [_owner(beta, monkeypatch, {**route, 'approvals': {'mode': 'off'}}),
              _owner(root, monkeypatch, {**route, 'approvals': {'mode': 'smart'}})]
    registry = SessionAuthorities(root, multiplexed=True)
    sessions = {}
    try:
        for home, name, (_store, runner, authority, connection) in ((beta, 'beta', owners[0]), (root, None, owners[1])):
            runner.config = SimpleNamespace(multiplex_profiles=True)
            authority._loop = asyncio.get_running_loop()
            registry.add(home, authority, name)
            created = await connection.dispatch({'id': 'c', 'method': 'session.create', 'params': {
                'request_id': 'c', 'source': 'gui', 'cwd': str(tmp_path), 'toolsets': []}})
            sessions[home] = created['result']
        # Each chat opens on its own profile's mode, never the launch profile's.
        assert sessions[root]['info'].get('approval_mode') == 'smart'
        assert sessions[beta]['info'].get('approval_mode') == 'off'

        published = []
        for _store, _runner, authority, _connection in owners:
            _record_publishes(authority, published)
        monkeypatch.setattr(run_api, '_ACTIVE_RUNNER', SimpleNamespace(session_authorities=registry))
        monkeypatch.setattr(server, '_CHANGE_WATCHES', {})
        await _watch_pass()  # first sight seeds
        assert published == []

        _save_mode_like_a_settings_save(beta, lambda config: config['approvals'].update(mode='manual'))
        await _watch_pass()
        infos = [(sid, payload.get('approval_mode')) for sid, kind, payload in published if kind == 'session.info']
        assert infos == [(sessions[beta]['session_id'], 'manual')]  # not the other profile's chat

        published.clear()
        _save_mode_like_a_settings_save(beta, lambda config: config.setdefault('display', {}).update(skin='mono'))
        await _watch_pass()
        await _watch_pass()
        assert published == []  # an unrelated save repaints nothing

        # An administrator's config lies over every profile's own, and may first appear while the gateway runs.
        policy = tmp_path / 'policy'
        monkeypatch.setenv('HERMES_MANAGED_DIR', str(policy))
        await _watch_pass()
        assert published == []
        policy.mkdir()
        (policy / 'config.yaml').write_text(yaml.safe_dump({'approvals': {'mode': 'off'}}), encoding='utf-8')
        await _watch_pass()
        infos = {(sid, payload.get('approval_mode')) for sid, kind, payload in published if kind == 'session.info'}
        assert infos == {(sessions[home]['session_id'], 'off') for home in (root, beta)}
    finally:
        for store, _runner, _authority, connection in owners:
            await connection.close()
            store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_watched_change_repaints_a_secondary_profiles_messaging_chat_with_its_own_route(
        tmp_path, monkeypatch):
    """A viewer is attached to a messaging chat of a secondary profile whose agent is not built yet:
    the repaint the watcher queues on the owner loop reports that profile's model and provider."""
    from gateway import run, run_api
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import SessionSource
    from gateway.session_authorities import SessionAuthorities
    from gateway.session_authority import initialize_session_authority
    from tui_gateway import server

    root, beta = tmp_path / 'root', tmp_path / 'root' / 'profiles' / 'beta'
    for home, model, provider, mode in ((root, 'launch-model', 'anthropic', 'smart'),
                                        (beta, 'beta-model', 'openrouter', 'off')):
        home.mkdir(parents=True)
        (home / 'config.yaml').write_text(yaml.safe_dump({
            'model': {'default': model, 'provider': provider}, 'approvals': {'mode': mode}}))
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setattr(run, '_hermes_home', root)
    runner = run.GatewayRunner(GatewayConfig(multiplex_profiles=True))
    runner._gateway_loop = asyncio.get_running_loop()
    registry = runner.session_authorities = SessionAuthorities(root, multiplexed=True)
    authorities = {}
    try:
        for home, name in ((root, None), (beta, 'beta')):
            with run._profile_runtime_scope(home):
                authorities[home] = await initialize_session_authority(
                    runner, profile_id=str(home), instance_id='owner')
            registry.add(home, authorities[home], name)
        authority = authorities[beta]
        with run._profile_runtime_scope(beta):
            ref = authority.register(SessionSource(platform=Platform.TELEGRAM, chat_id='12345', user_id='u-1',
                                                   chat_type='dm', profile='beta'))
        authority.sessions[ref.session_id].subscribers['viewer'] = SimpleNamespace(
            capabilities=frozenset({'session:read'}))
        published = []
        _record_publishes(authority, published)
        monkeypatch.setattr(run_api, '_ACTIVE_RUNNER', runner)
        monkeypatch.setattr(server, '_CHANGE_WATCHES', {})
        await _watch_pass()  # first sight seeds

        _save_mode_like_a_settings_save(beta, lambda config: config['approvals'].update(mode='manual'))
        await _watch_pass()
        infos = [(sid, payload.get('approval_mode'), payload.get('model'), payload.get('provider'))
                 for sid, kind, payload in published if kind == 'session.info']
        assert infos == [(ref.session_id, 'manual', 'beta-model', 'openrouter')]  # not the launch profile's route
    finally:
        for authority in authorities.values():
            if (store := getattr(authority, 'store_reference', None)) is not None:
                store.close()


def _reports_mode(params, sid, mode):
    return (params.get('type') == 'session.info' and params.get('session_id') == sid
            and (params.get('payload') or {}).get('approval_mode') == mode)


async def _mode_event(ws, sid, mode, seen=(), timeout=15):
    """Whether the session got a ``session.info`` frame that reports *mode* (``seen``: the event
    frames ``_rpc_and_events`` already read off this socket)."""
    if any(_reports_mode(params, sid, mode) for params in seen):
        return True
    try:
        async with asyncio.timeout(timeout):
            while True:
                frame = json.loads(await ws.recv())
                if frame.get('method') == 'event' and _reports_mode(frame.get('params') or {}, sid, mode):
                    return True
    except TimeoutError:
        return False


@pytest.mark.platforms("linux")
def test_config_set_and_a_hand_edit_repaint_every_open_chat_of_the_profile(tmp_path):
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws, websocket(home, desc) as other:
                sid = (await rpc(ws, 'session.create', request_id='mode', source='tui',
                                 toolsets=[]))['result']['session_id']
                peer_sid = (await rpc(other, 'session.create', request_id='mode-peer', source='tui',
                                      toolsets=[]))['result']['session_id']
                # The gateway's own writer publishes at once, to the writer's chat and every other one.
                result, seen = await _rpc_and_events(ws, 'config.set', key='approvals.mode', value='smart')
                assert result.get('result') == {'key': 'approvals.mode', 'value': 'smart'}, result
                for socket, session, frames in ((ws, sid, seen), (other, peer_sid, ())):
                    assert await _mode_event(socket, session, 'smart', frames), session
                # A writer outside the gateway (a settings save, ``hermes config set``, an editor)
                # only moves the file: the change watcher picks it up.
                config = yaml.safe_load((home / 'config.yaml').read_text())
                config['approvals']['mode'] = 'off'
                (home / 'config.yaml').write_text(yaml.safe_dump(config))
                for socket, session in ((ws, sid), (other, peer_sid)):
                    assert await _mode_event(socket, session, 'off'), session
        asyncio.run(probe())
