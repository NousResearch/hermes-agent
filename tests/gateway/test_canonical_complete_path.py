"""The Ink TUI's ``complete.path`` over the canonical connection lists the session's own folder.

The local TUI sends every request on its canonical connection; with no handler there, each path
or ``@`` completion answered ``-32601``. The shared gateway's own cwd is its daemon folder, so the
listing must be rooted at the session's policy cwd.
"""
import json
from types import SimpleNamespace

import pytest

from gateway import session_policy
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def rpc(tmp_path, monkeypatch):
    project, daemon, home = tmp_path / 'project', tmp_path / 'daemon', tmp_path / 'home'
    for folder, name in ((project, 'project-notes.md'), (daemon, 'daemon-notes.md'), (home, None)):
        folder.mkdir()
        if name:
            (folder / name).write_text('x', encoding='utf-8')
    monkeypatch.chdir(daemon)
    monkeypatch.setenv('TERMINAL_CWD', str(daemon))
    backend = {'TERMINAL_ENV': 'local'}
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: SimpleNamespace(
        cwd=str(project), terminal_json=json.dumps({**backend, 'TERMINAL_CWD': str(project)})))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(home),
                                     instance_id='current', persistence=db, epoch=epoch)
        authority.sessions['s'] = LiveSession(None, 'route')
        connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})

        async def call(params):
            return await connection.dispatch({'id': 1, 'method': 'complete.path', 'params': params})

        yield call, backend


@pytest.mark.asyncio
async def test_complete_path_lists_the_session_folder(rpc):
    call, _ = rpc
    reply = await call({'word': '@file:', 'session_id': 's', 'cwd': '/client/claim'})
    assert 'error' not in reply, reply
    texts = [item['text'] for item in reply['result']['items']]
    assert '@file:project-notes.md' in texts
    assert '@file:daemon-notes.md' not in texts


@pytest.mark.asyncio
async def test_complete_path_lists_nothing_for_a_remote_backend_or_without_a_session(rpc):
    call, backend = rpc
    assert (await call({'word': '@file:'}))['result'] == {'items': []}
    backend['TERMINAL_ENV'] = 'ssh'
    assert (await call({'word': '@file:', 'session_id': 's'}))['result'] == {'items': []}


@pytest.mark.asyncio
async def test_complete_path_refuses_a_session_it_does_not_serve(rpc):
    call, _ = rpc
    reply = await call({'word': '@file:', 'session_id': 'other'})
    assert reply['error']['data']['reason'] == 'not_found'


@pytest.mark.asyncio
async def test_app_accounts_complete_for_a_draft_under_its_own_profile_only(rpc, monkeypatch):
    """A new-chat draft has no session yet: ``@app:`` still lists the accounts of the connection's own
    profile (read under that profile's home, whatever the terminal backend), and a profile this
    authority does not serve is refused, never answered with this profile's accounts."""
    from hermes_constants import get_hermes_home
    from tools.connectors import account_pin
    from tools.connectors.gateway import client
    call, backend = rpc
    backend['TERMINAL_ENV'] = 'ssh'
    homes = []

    def accounts():
        homes.append(str(get_hermes_home()))
        return [{'connector': 'gmail', 'alias': 'work', 'connectionId': 'c1', 'updatedAt': 't', 'status': 'ok'}]

    monkeypatch.setattr(account_pin, '_default_accounts', accounts)
    monkeypatch.setattr(client, 'agent_off', lambda: set())
    for params in ({'word': '@app:gm'}, {'word': '@app:gm', 'session_id': 's'}):
        reply = await call(params)
        assert 'error' not in reply, reply
        assert [item['display'] for item in reply['result']['items']] == ['@app:gmail/work']
    assert len(set(homes)) == 1 and homes[0].endswith('home'), homes
    reply = await call({'word': '@app:gm', 'profile': 'someone-else'})
    assert reply['error']['data']['reason'] == 'profile_mismatch'
    assert len(homes) == 2
