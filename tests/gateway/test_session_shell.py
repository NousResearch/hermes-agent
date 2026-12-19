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
async def test_shell_exec_without_a_session_needs_the_control_capability(tmp_path):
    """A plugin sends ``shell.exec`` with no ``session_id`` (#143503): the owner serves it only to a
    connection that may control a session, and the refusal carries the same domain reason a
    session-scoped one does."""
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
        reader = AuthorityConnection(authority, object(), {'user_id': 'owner',
                                                          'capabilities': frozenset({'session:read'})})
        refused = await reader.dispatch({'id': 1, 'method': 'shell.exec', 'params': {'command': 'echo ran'}})
        assert refused['error']['message'] == 'permission_denied', refused
        plugin = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        ran = await plugin.dispatch({'id': 2, 'method': 'shell.exec', 'params': {'command': 'echo ran'}})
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
