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
@pytest.mark.parametrize('terminal_json', ['{bad', '[]', '"local"', 'null'])
async def test_complete_path_lists_nothing_for_a_corrupt_frozen_policy(rpc, monkeypatch, tmp_path, terminal_json):
    """#181488: completion is advisory, so a corrupt frozen terminal policy lists nothing
    instead of leaking a JSONDecodeError (or AttributeError for non-object JSON)."""
    call, _ = rpc
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: SimpleNamespace(
        cwd=str(tmp_path / 'project'), terminal_json=terminal_json))
    reply = await call({'word': '@file:', 'session_id': 's'})
    assert 'error' not in reply, reply
    assert reply['result'] == {'items': []}


@pytest.mark.asyncio
async def test_complete_path_refuses_a_session_it_does_not_serve(rpc):
    call, _ = rpc
    reply = await call({'word': '@file:', 'session_id': 'other'})
    assert reply['error']['data']['reason'] == 'not_found'


@pytest.mark.asyncio
async def test_only_a_client_that_marks_its_draft_gets_a_listing_without_a_session(rpc, tmp_path):
    """#171003: a marked draft lists its folder. An older Desktop asks unmarked, on a socket that may be
    another agent's, so it keeps the empty answer."""
    call, _ = rpc

    async def files(**params):
        reply = await call({'word': '@file:', **params})
        assert 'error' not in reply, reply
        return [item['text'] for item in reply['result']['items']]

    project = str(tmp_path / 'project')
    assert await files(cwd=project) == []
    assert await files(cwd=project, draft=True, cwd_explicit=True) == ['@file:project-notes.md']
    config = tmp_path / 'home' / 'config.yaml'
    config.write_text(json.dumps({'terminal': {'cwd': project}}), encoding='utf-8')
    assert await files() == []
    assert await files(draft=True) == ['@file:project-notes.md']
    config.write_text(json.dumps({'terminal': {'backend': 'ssh'}}), encoding='utf-8')
    assert await files(cwd=project, draft=True, cwd_explicit=True) == []
