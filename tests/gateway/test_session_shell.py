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
    owner's credentials are scrubbed from the child, and a dangerous or sessionless command is
    refused."""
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
    assert receipt['sessionless'] == 4001, receipt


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


def _hosted_scopes():
    from hermes_scope import Fence, Principal, Scope
    ana = Principal('ana')
    hosted = Scope('acme', 'bot', ana, owner=ana, can_administer=True)
    return hosted, hosted.for_turn('s', 't', Fence(1, 2))


@pytest.fixture
def shell_owners(tmp_path, monkeypatch):
    """``serve(multiplexed)`` -> a socket on a gateway serving ``default`` and ``ops``, each with a live session
    ``s`` and a stored one ``cold``, plus what a request reached: ``adopt``, ``bind``, ``legacy``. Requests go through
    the WebSocket's own dispatch, so one the owner disowned would run in the TUI backend. Stand-ins: the session's
    policy lookup and local-source check, and the adoption, which publishes the stored session."""
    from types import SimpleNamespace

    from gateway import session_authorities, session_local, session_local_adoption, session_policy
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import ws

    root = tmp_path / 'root'
    homes = {'default': root, 'ops': root / 'profiles' / 'ops'}
    homes['ops'].mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setattr('hermes_constants.get_default_hermes_root', lambda: root)
    monkeypatch.setattr(session_local, 'authorize_local_source', lambda runner, source: True)
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: SimpleNamespace(
        cwd=str(tmp_path), terminal_json='{}'))
    reached = []

    async def adopt(authority, session_id):
        reached.append('adopt')
        authority.sessions[session_id] = LiveSession(None, 'route')

    monkeypatch.setattr(session_local_adoption, 'adopt_before_restore', adopt)
    prepare = session_authorities._prepare_owner_scope
    monkeypatch.setattr(session_authorities, '_prepare_owner_scope', lambda home: reached.append('bind') or prepare(home))
    monkeypatch.setattr(ws, 'dispatch_legacy', lambda *args: reached.append('legacy'))

    def serve(multiplexed):
        runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=multiplexed))
        runner.session_authorities = registry = session_authorities.SessionAuthorities(root, multiplexed=multiplexed)
        for name, home in homes.items():
            with open_persistence(profile_scope(home=home)) as db:
                for session_id in ('s', 'cold'):
                    seed_session(db, session_id, 'test')
                epoch = db.runtime.begin_epoch(instance_id='current')
            authority = SessionAuthority(runner, profile_id=str(home), instance_id='current',
                                         persistence=storage_handle(home), epoch=epoch)
            authority.sessions['s'] = LiveSession(None, 'route')
            registry.add(home, authority, name=name)
            if not multiplexed:
                break
        connection = AuthorityConnection(registry.launch, SimpleNamespace(), {'user_id': 'owner', 'profile_scope': 'host'})

        async def call(scope, **params):
            with scope:
                return await ws._dispatch_request(
                    connection, {'id': 1, 'method': 'shell.exec', 'params': params}, 'shell.exec', connection.transport)
        return call, registry

    return serve, reached


ROUTES = pytest.mark.parametrize('multiplexed, route', [
    (False, {}), (True, {}), (True, {'profile': 'default'}), (True, {'profile': 'ops'}),
], ids=['single', 'multiplexed', 'own-profile', 'sibling'])


@pytest.mark.asyncio
@ROUTES
async def test_shell_exec_starts_nothing_for_a_hosted_caller(tmp_path, shell_owners, multiplexed, route):
    """The command would run on this host, which no hosted caller's agent lives on. The refusal comes before the owner
    binds its local profile (a hosted caller cannot enter one, so that failed as an internal error) and before a stored
    session is brought back for it, and it is final: the TUI backend's own ``shell.exec`` is not tried next."""
    from itertools import product

    from agent.runtime_scope import bind_state

    serve, reached = shell_owners
    call, registry = serve(multiplexed)
    for scope, session_id in product(_hosted_scopes(), ('s', 'cold')):
        refused = await call(bind_state(scope), session_id=session_id, command='echo ran > ran', **route)
        assert refused['error']['code'] == 4001 and refused['error']['data']['reason'] == 'permission_denied', refused
        assert 'not available to a hosted agent' in refused['error']['data']['detail']
    assert reached == [] and not (tmp_path / 'ran').exists()
    assert all('cold' not in authority.sessions for authority in registry)


@pytest.mark.asyncio
@pytest.mark.parametrize('multiplexed', [False, True], ids=['single', 'multiplexed'])
async def test_a_malformed_shell_exec_keeps_its_own_error(shell_owners, multiplexed):
    """Hosted or local, on any gateway: the caller is told its request is malformed, not that it may not run it."""
    from contextlib import nullcontext

    from agent.runtime_scope import bind_state

    serve, reached = shell_owners
    call, _ = serve(multiplexed)
    for params in ({'session_id': 's'}, {'session_id': 's', 'command': ' '}, {'session_id': 's', 'command': 7},
                   {'command': 'echo ran'}, {'session_id': '', 'command': 'echo ran'},
                   {'session_id': 's', 'command': 'echo ran', 'cwd': '/'}):
        for scope in (nullcontext(), *map(bind_state, _hosted_scopes())):
            refused = await call(scope, **params)
            assert refused['error']['code'] == 4001, (params, refused)
            assert refused['error']['data']['reason'] == 'invalid_params', (params, refused)
    assert 'legacy' not in reached


@pytest.mark.asyncio
@ROUTES
@pytest.mark.parametrize('bound', [False, True], ids=['unscoped', 'local'])
async def test_a_local_shell_exec_still_runs(tmp_path, shell_owners, multiplexed, route, bound):
    """A local caller's command runs, in the profile it names, once its stored session is back."""
    from contextlib import nullcontext

    from agent.runtime_scope import bind_state
    from hermes_constants import get_hermes_home
    from hermes_scope import LOCAL_OWNER, LOCAL_TENANT, Scope

    serve, reached = shell_owners
    call, _ = serve(multiplexed)
    for session_id, adopted in (('s', []), ('cold', ['adopt'])):
        scope = (bind_state(Scope(LOCAL_TENANT, str(get_hermes_home()), LOCAL_OWNER), hydrate_secrets=False)
                 if bound else nullcontext())
        ran = await call(scope, session_id=session_id, command='echo ran > ran && echo out', **route)
        assert ran.get('result', {}).get('stdout', '').strip() == 'out' and ran['result']['code'] == 0, ran
        assert (tmp_path / 'ran').read_text(encoding='utf-8').strip() == 'ran'
        assert reached == adopted + ['bind'] * multiplexed
        (tmp_path / 'ran').unlink()
        reached.clear()
