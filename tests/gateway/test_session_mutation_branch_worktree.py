"""Fork into a new worktree through the session authority (the ``branch`` mutation Desktop sends).

The child must start in its own git worktree of the commit the parent's folder has checked out:
the checkout is made after the prepare fences and outside the receipt transaction, the child's
stored folder is that checkout, an exact retry makes no second one, a folder that can't be forked
refuses the branch (no child writing in the parent's checkout), and a commit that fails after the
checkout removes it again.
"""
import json
import sqlite3
import subprocess
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import storage_handle


def _git(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _repo(path):
    path.mkdir()
    _git(path, 'init', '-q', '-b', 'main')
    (path / 'app.py').write_text('print(1)\n')
    _git(path, 'add', '.')
    _git(path, 'commit', '-q', '-m', 'init')
    return path


def _worktrees(repo):
    return [line.split(' ', 1)[1] for line in _git(repo, 'worktree', 'list', '--porcelain').splitlines()
            if line.startswith('worktree ')]


@pytest_asyncio.fixture
async def owner_for(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    for key, value in {'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@e', 'GIT_COMMITTER_NAME': 't',
                       'GIT_COMMITTER_EMAIL': 't@e', 'GIT_CONFIG_NOSYSTEM': '1'}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner',
                                 persistence=storage_handle(db.scope.profile_dir),
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})

    def chat(cwd, request_id):
        ref = create_local_session(authority, owner.actor, dict(request_id=request_id, source='cli', cwd=str(cwd),
                                                                  model='m', toolsets=[]))
        seed_messages(db, ref.session_id, {'role': 'user', 'content': 'question'})
        seed_messages(db, ref.session_id, {'role': 'assistant', 'content': 'answer'})

        fences = {}

        async def mutate(request_id, payload):
            # A retry re-sends the fences its first attempt carried, as a client's lost-response retry does.
            row = session_row(db, ref.session_id)
            revision, generation = fences.setdefault(request_id, (row['runtime_revision'], row['runtime_generation']))
            return await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
                'session_id': ref.session_id, 'request_id': request_id, 'expected_revision': revision,
                'expected_generation': generation, 'operation': 'branch', 'payload': payload}})
        return mutate
    yield SimpleNamespace(db=db, authority=authority, owner=owner, chat=chat)
    await owner.close()


def _child_policy(owner_for, child):
    from gateway.session_persistence import authority_persistence
    return authority_persistence(owner_for.authority).bindings.receipt(child).policy


@pytest.mark.asyncio
async def test_fork_into_worktree_puts_the_child_in_its_own_checkout(tmp_path, owner_for):
    repo = _repo(tmp_path / 'repo')
    head = _git(repo, 'rev-parse', 'HEAD')
    mutate = owner_for.chat(repo, 'parent')
    reply = await mutate('fork', {'worktree': True})
    assert 'error' not in reply, reply
    receipt = reply['result']
    tree = receipt['worktree']
    assert tree['base_sha'] == head and tree['source_branch'] == 'main' and tree['dirty'] is False
    assert tree['path'] in _worktrees(repo) and tree['path'] != str(repo)
    assert _git(tree['path'], 'rev-parse', 'HEAD') == head
    child = receipt['branched_session_id']
    policy = _child_policy(owner_for, child)
    assert policy['cwd'] == tree['cwd'] == tree['path']
    assert json.loads(policy['terminal_json'])['TERMINAL_CWD'] == tree['cwd']
    row = session_row(owner_for.db, child)
    assert row['cwd'] == tree['cwd'] and row['git_branch'] == tree['branch']
    assert [m['content'] for m in conversation(owner_for.db, child)] == ['question', 'answer']
    # An exact retry answers with the stored receipt: same child, no second checkout.
    assert (await mutate('fork', {'worktree': True}))['result'] == receipt
    assert len(_worktrees(repo)) == 2
    # A plain branch still shares the parent's folder.
    plain = (await mutate('plain', {}))['result']
    assert 'worktree' not in plain
    assert _child_policy(owner_for, plain['branched_session_id'])['cwd'] == str(repo)


@pytest.mark.asyncio
async def test_a_folder_that_cannot_fork_refuses_the_branch(tmp_path, owner_for):
    folder = tmp_path / 'plain'
    folder.mkdir()
    mutate = owner_for.chat(folder, 'parent')
    reply = await mutate('fork', {'worktree': True})
    assert reply['error']['message'] == 'worktree_unavailable', reply
    rows = [row for path in tmp_path.rglob('state.db')
            for row in sqlite3.connect(path).execute('SELECT id FROM sessions WHERE parent_session_id IS NOT NULL')]
    assert rows == []


@pytest.mark.asyncio
async def test_a_failed_commit_removes_the_checkout(tmp_path, owner_for, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    from persistence.sqlite.authority import _mutation_publish

    repo = _repo(tmp_path / 'repo')
    mutate = owner_for.chat(repo, 'parent')

    def refuse(*args, **kwargs):
        raise AuthorityRefusal('revision_conflict')
    monkeypatch.setattr(_mutation_publish, 'branch_in_transaction', refuse)
    reply = await mutate('fork', {'worktree': True})
    assert reply['error']['message'] == 'revision_conflict', reply
    assert _worktrees(repo) == [str(repo)]
    assert not list((repo / '.worktrees').glob('fork-*'))
    assert 'hermes/fork-' not in _git(repo, 'branch', '--list')
