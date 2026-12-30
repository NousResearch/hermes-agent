"""Ink ``!cmd`` runs for its own local session, in that session's directory (dokterdok N22)."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.mark.platforms("posix")
def test_shell_exec_runs_in_the_session_cwd_behind_the_safety_gates(tmp_path):
    """The owner serves ``shell.exec`` with the ``session_id`` Ink sends: the command runs in the
    session's frozen launch cwd (not the daemon's), its exit code and output come back, the
    owner's credentials are scrubbed from the child, and a dangerous command is refused. A plugin
    sends no ``session_id`` (#143503): its command runs in the owner's cwd and is refused on the
    same safety gates."""
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir()
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/shell_exec_peer.py')],
                            cwd=root, env=env, capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((home / 'receipt.json').read_text())
    assert receipt['owner_cwd'] != receipt['session_cwd']
    ran = receipt['ran']
    assert isinstance(ran, dict) and ran.get('code') == 3, receipt
    assert Path(ran['stdout'].strip()).resolve() == Path(receipt['session_cwd']).resolve(), receipt
    assert ran['stderr'] == 'key=', receipt
    assert receipt['dangerous'].get('message') == 'dangerous_command', receipt
    sessionless = receipt['sessionless']
    assert isinstance(sessionless, dict) and sessionless.get('code') == 0, receipt
    assert Path(sessionless['stdout'].strip()).resolve() == Path(receipt['owner_cwd']).resolve(), receipt
    assert receipt['sessionless_dangerous'].get('message') == 'dangerous_command', receipt
    assert receipt['sessionless_empty'].get('message') == 'invalid_params', receipt


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['docker', 'ssh'])
async def test_shell_exec_refusal_names_a_sandboxed_terminal_backend(tmp_path, monkeypatch, backend):
    """``shell.exec`` runs on the gateway host, so a session whose frozen terminal policy is a
    sandbox is refused (#134889 TUI-16) and the refusal names that backend for the client. A local
    session still runs. Monkeypatched: the session's policy lookup and local-source check."""
    from types import SimpleNamespace

    from gateway import session_local, session_policy
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    work = tmp_path / 'work'
    work.mkdir()
    terminal = {'TERMINAL_ENV': backend}
    monkeypatch.setattr(session_local, 'authorize_local_source', lambda runner, source: True)
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: SimpleNamespace(
        cwd=str(work), terminal_json=json.dumps(terminal)))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path / 'home'),
                                     instance_id='current', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
        authority.sessions['s'] = LiveSession(None, 'route')
        connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})

        async def call():
            return await connection.dispatch({'id': 1, 'method': 'shell.exec',
                                              'params': {'session_id': 's', 'command': 'echo ran'}})

        refused = await call()
        assert refused['error']['data'] == {'reason': 'unsupported_terminal_backend',
                                            'field': 'terminal.backend', 'detail': backend}, refused
        terminal['TERMINAL_ENV'] = 'local'
        ran = await call()
        assert ran.get('result', {}).get('stdout', '').strip() == 'ran', ran


@pytest.mark.asyncio
async def test_shell_exec_without_a_session_needs_the_full_interactive_grant(tmp_path):
    """A plugin sends ``shell.exec`` with no ``session_id`` (#143503): the boundary is the whole
    interactive grant the Desktop socket is minted with (``runtime_bootstrap.interactive_grant``),
    not one of its capabilities, so a narrowed connection holding only ``session:control`` is
    refused with the same domain reason a session-scoped call gives."""
    from types import SimpleNamespace

    from gateway.runtime_bootstrap import interactive_grant
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path / 'home'),
                                     instance_id='current', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
        authority.sessions['s'] = LiveSession(None, 'route')
        for capabilities in ({'session:read'}, {'session:control'}):
            narrowed = AuthorityConnection(authority, object(), {'user_id': 'owner',
                                                                'capabilities': frozenset(capabilities)})
            refused = await narrowed.dispatch({'id': 1, 'method': 'shell.exec', 'params': {'command': 'echo ran'}})
            assert refused['error']['message'] == 'permission_denied', refused
        one_short = AuthorityConnection(authority, object(), {
            'user_id': 'owner', 'capabilities': interactive_grant() - {'session:respond'}})
        refused = await one_short.dispatch({'id': 2, 'method': 'shell.exec', 'params': {'command': 'echo ran'}})
        assert refused['error']['message'] == 'permission_denied', refused
        plugin = AuthorityConnection(authority, object(), {
            'user_id': 'owner', 'capabilities': interactive_grant()})
        ran = await plugin.dispatch({'id': 3, 'method': 'shell.exec', 'params': {'command': 'echo ran'}})
        assert ran.get('result', {}).get('stdout', '').strip() == 'ran', ran


@pytest.mark.asyncio
async def test_shell_exec_without_a_session_answers_a_deleted_owner_cwd(tmp_path, monkeypatch):
    """The gateway's own cwd can be gone by the time a plugin calls (it was launched from a worktree
    or temp dir since cleaned up): the session-less path answers the ``cwd_unavailable`` refusal
    ``_run`` already makes instead of letting the cwd read raise out of the dispatch boundary, where
    the WebSocket answers ``-32603 internal error`` (#143503 review)."""
    from types import SimpleNamespace

    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path / 'home'),
                                     instance_id='current', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
        authority.sessions['s'] = LiveSession(None, 'route')
        plugin = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        gone = tmp_path / 'gone'
        gone.mkdir()
        monkeypatch.chdir(gone)
        gone.rmdir()
        try:
            reply = await plugin.dispatch({'id': 1, 'method': 'shell.exec', 'params': {'command': 'echo ok'}})
        finally:
            monkeypatch.chdir(tmp_path)
        assert reply.get('error', {}).get('message') == 'cwd_unavailable', reply

def _local_authority(tmp_path, monkeypatch, db, runner):
    """A SessionAuthority with one local session ``s``. Monkeypatched: policy lookup, local-source check."""
    from types import SimpleNamespace

    from gateway import session_local, session_policy
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from tests.fixtures.storage_seed import seed_session

    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.setattr(session_local, 'authorize_local_source', lambda runner, source: True)
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: SimpleNamespace(
        cwd=str(work), terminal_json=json.dumps({'TERMINAL_ENV': 'local'})))
    seed_session(db, 's', 'test')
    epoch = db.runtime.begin_epoch(instance_id='current')
    authority = SessionAuthority(runner, profile_id=str(tmp_path / 'home'), instance_id='current',
                                 persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    authority.sessions['s'] = LiveSession(None, 'route')
    return AuthorityConnection(authority, object(), {'user_id': 'owner'})


_EXEC = {'id': 1, 'method': 'shell.exec', 'params': {'session_id': 's', 'command': 'echo ran'}}


@pytest.mark.asyncio
async def test_shell_exec_scan_does_not_stall_the_event_loop(tmp_path, monkeypatch):
    """The dangerous-command scan can take seconds (#140091). It runs off the loop, so the loop
    keeps serving the owner's other sessions meanwhile. Monkeypatched: the scan, which waits for
    a task only a free loop can run."""
    import asyncio
    import threading
    from types import SimpleNamespace

    from approval.detection import patterns
    from persistence_assembly import open_persistence, profile_scope

    loop_ran, during_scan = threading.Event(), []

    def scan(command):
        during_scan.append(loop_ran.wait(timeout=2))
        return (False, None)

    async def other_session_work():
        loop_ran.set()

    monkeypatch.setattr(patterns, 'detect_hardline_command', scan)
    with open_persistence(profile_scope(home=tmp_path)) as db:
        connection = _local_authority(tmp_path, monkeypatch, db, SimpleNamespace(_draining=False))
        task = asyncio.create_task(other_session_work())
        ran = await connection.dispatch(dict(_EXEC))
        await task
        assert ran.get('result', {}).get('stdout', '').strip() == 'ran', ran
        assert during_scan == [True]


@pytest.mark.asyncio
async def test_shell_exec_rechecks_admission_after_the_scan(tmp_path, monkeypatch):
    """Admission can close while the scan runs off the loop: the command is then refused, not run.
    Monkeypatched: the scan (it starts the drain) and the runner."""
    from types import SimpleNamespace

    from approval.detection import patterns
    from gateway import session_shell
    from persistence_assembly import open_persistence, profile_scope

    runner = SimpleNamespace(_draining=False)

    def scan_while_drain_starts(command):
        runner._draining = True
        return (False, None)

    ran = []
    monkeypatch.setattr(patterns, 'detect_hardline_command', scan_while_drain_starts)
    monkeypatch.setattr(session_shell, '_run', lambda command, cwd: ran.append(command) or {})
    with open_persistence(profile_scope(home=tmp_path)) as db:
        connection = _local_authority(tmp_path, monkeypatch, db, runner)
        refused = await connection.dispatch(dict(_EXEC))
        assert refused['error']['data'].get('reason') == 'runtime_draining', refused
        assert ran == []


@pytest.mark.asyncio
async def test_shell_exec_without_a_session_keeps_an_empty_session_id_refused(tmp_path):
    """Only an omitted or null ``session_id`` is the plugin's session-less call. An explicit empty
    string is a malformed session-bound request and must stay ``invalid_params`` rather than run in
    the owner's directory (#143503 review)."""
    from types import SimpleNamespace

    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path / 'home'),
                                     instance_id='current', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
        authority.sessions['s'] = LiveSession(None, 'route')
        plugin = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        empty = await plugin.dispatch({'id': 1, 'method': 'shell.exec',
                                       'params': {'session_id': '', 'command': 'echo ran'}})
        assert empty['error']['message'] == 'invalid_params', empty
        null = await plugin.dispatch({'id': 2, 'method': 'shell.exec',
                                      'params': {'session_id': None, 'command': 'echo ran'}})
        assert null.get('result', {}).get('stdout', '').strip() == 'ran', null


@pytest.mark.asyncio
async def test_shell_exec_without_a_session_refuses_an_unreadable_terminal_policy(tmp_path):
    """A profile whose terminal policy cannot be read refuses the session-less call with
    ``storage_unavailable`` and ``field='terminal'``, the shape ``gateway/session_ancillary.py``
    gives the same exception, instead of letting it out of the dispatch boundary as ``-32603``."""
    from types import SimpleNamespace

    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    home = tmp_path / 'home'
    home.mkdir()
    (home / 'config.yaml').write_text('model: [unclosed\n', encoding='utf-8')
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(home),
                                     instance_id='current', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
        authority.sessions['s'] = LiveSession(None, 'route')
        plugin = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        refused = await plugin.dispatch({'id': 1, 'method': 'shell.exec', 'params': {'command': 'echo ran'}})
        assert refused['error']['data'] == {'reason': 'storage_unavailable', 'field': 'terminal',
                                            'detail': 'the profile terminal policy cannot be read'}, refused


@pytest.mark.asyncio
async def test_shell_exec_without_a_session_reads_the_routed_profiles_terminal(tmp_path, monkeypatch):
    """A host-scoped socket routes a plugin's session-less call by ``profile``. The backend is the
    routed profile's own terminal policy, never this process's ambient one: a local routed profile
    runs, a sandboxed one is refused naming its backend, and an unreadable one is a
    ``storage_unavailable`` refusal."""
    from types import SimpleNamespace

    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from hermes_cli.profiles import get_profile_dir
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    homes = {name: get_profile_dir(name) for name in ('alpha', 'beta', 'gamma')}
    for home in homes.values():
        home.mkdir(parents=True)
    (homes['beta'] / 'config.yaml').write_text('terminal:\n  backend: docker\n', encoding='utf-8')
    (homes['gamma'] / 'config.yaml').write_text('model: [unclosed\n', encoding='utf-8')
    runner = SimpleNamespace(_draining=False)
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        handle = storage_handle(db.scope.profile_dir)
        authorities = {}
        for name, home in homes.items():
            authority = SessionAuthority(runner, profile_id=str(home), instance_id='current',
                                         persistence=handle, epoch=epoch)
            authority.sessions['s'] = LiveSession(None, 'route')
            authorities[name] = authority
        runner.session_authorities = list(authorities.values())
        desktop = AuthorityConnection(authorities['alpha'], object(), {'user_id': 'owner',
                                                                      'profile_scope': 'host'})

        async def routed(profile):
            return await desktop.dispatch({'id': 1, 'method': 'shell.exec',
                                           'params': {'profile': profile, 'command': 'echo ran'}})

        local = await routed('alpha')
        assert local.get('result', {}).get('stdout', '').strip() == 'ran', local
        sandboxed = await routed('beta')
        assert sandboxed['error']['data'] == {'reason': 'unsupported_terminal_backend',
                                              'field': 'terminal.backend', 'detail': 'docker'}, sandboxed
        unreadable = await routed('gamma')
        assert unreadable['error']['data'] == {'reason': 'storage_unavailable', 'field': 'terminal',
                                               'detail': 'the profile terminal policy cannot be read'}, unreadable


@pytest.mark.asyncio
async def test_shell_exec_without_a_session_refuses_an_unreadable_ambient_scope(tmp_path, monkeypatch):
    """The launch profile's own terminal policy can fail to resolve too (a refusal scope): the
    session-less call answers the same ``storage_unavailable`` refusal with ``field='terminal'``
    rather than letting ``TerminalPolicyUnavailable`` out of the dispatch boundary."""
    from types import SimpleNamespace

    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from terminal_backends.terminal_scope import TerminalPolicyRefusal, reset_terminal_scope, set_terminal_scope
    from tests.fixtures.storage_seed import seed_session

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(home),
                                     instance_id='current', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
        authority.sessions['s'] = LiveSession(None, 'route')
        plugin = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        token = set_terminal_scope(TerminalPolicyRefusal('unreadable profile policy'))
        try:
            refused = await plugin.dispatch({'id': 1, 'method': 'shell.exec', 'params': {'command': 'echo ran'}})
        finally:
            reset_terminal_scope(token)
        assert refused['error']['data'] == {'reason': 'storage_unavailable', 'field': 'terminal',
                                            'detail': 'the profile terminal policy cannot be read'}, refused
