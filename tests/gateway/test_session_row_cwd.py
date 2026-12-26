"""Session-row ``cwd`` is row metadata, split from the execution cwd: the classic CLI records what
main's own lazy create stamped (``row_cwd``: the launch dir, or none for ``/new`` and
``--create-if-missing``) while the frozen policy keeps the directory its tools run in."""
import os
import subprocess
from types import SimpleNamespace

import pytest

from persistence.sqlite.conversation._store.sql_common import path_text
from tests.fixtures.storage_holder import raw_holder


def _authority_fixture(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    return store, runner


@pytest.mark.asyncio
async def test_row_cwd_is_recorded_apart_from_the_execution_cwd(tmp_path, monkeypatch):
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from gateway.session_policy import restore_policy

    store, runner = _authority_fixture(tmp_path, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    actor = AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'}).actor
    work = tmp_path / 'repo' / '.worktrees' / 'wt'
    work.mkdir(parents=True)
    try:
        rows = {}
        for name, extra in (('default', {}), ('blank', {'row_cwd': ''}),
                            ('repo', {'row_cwd': str(tmp_path / 'repo')})):
            ref = create_local_session(authority, actor, {'request_id': name, 'source': 'cli', 'cwd': str(work),
                                                          'model': 'm', 'toolsets': [], **extra})
            receipt = authority.persistence.bindings.receipt(ref.session_id)
            policy = restore_policy(receipt.policy)
            assert policy.cwd == str(work)  # the tools still run in the launch/worktree dir
            rows[name] = authority.persistence.sessions.get(receipt.entry['session_id']).cwd
        assert rows == {'default': str(work), 'blank': None, 'repo': str(tmp_path / 'repo')}
        with pytest.raises(Exception):
            create_local_session(authority, actor, {'request_id': 'bad', 'source': 'cli', 'cwd': str(work),
                                                    'model': 'm', 'toolsets': [], 'row_cwd': 'relative/dir'})
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.platforms("linux")  # other filesystems refuse a name that is not valid UTF-8
async def test_a_chat_in_a_folder_that_is_not_utf8_starts_changes_branches_resets_and_moves(tmp_path, monkeypatch):
    """Such a name reaches Python as a lone surrogate, which SQLite refuses to store: no chat could start there."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_contract import SessionRef
    from gateway.session_local import create_local_session
    from gateway.session_mutations import mutate_session
    from gateway.session_policy import restore_policy
    from tests.fixtures.storage_read import session_row
    from tests.fixtures.storage_seed import seed_messages

    store, runner = _authority_fixture(tmp_path, monkeypatch)
    runner._evict_cached_agent = lambda route: None
    runner._set_session_reasoning_override = lambda route, value: None
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    authority._schedule = lambda ref: None
    actor = AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'}).actor
    # Two sibling folders in a legacy encoding: replacing the undecodable bytes would merge them.
    folder, sibling = (str(tmp_path / os.fsdecode(name.encode('cp1251'))) for name in ('заказ', 'архив'))
    os.makedirs(folder)
    os.makedirs(sibling)
    sessions = authority.persistence.sessions

    def found(key):
        return {s.session.session_id for s in sessions.search_sessions(workspace_key=key)}

    async def mutate(sid, operation, payload):
        row = session_row(authority.persistence, sid)
        return await mutate_session(authority, actor, SessionRef('fixture', sid), {
            'session_id': sid, 'request_id': operation, 'expected_revision': row['runtime_revision'],
            'expected_generation': row['runtime_generation'], 'operation': operation, 'payload': payload})
    try:
        sid = create_local_session(authority, actor, {'request_id': 'r', 'source': 'cli', 'cwd': folder,
                                                      'model': 'm', 'toolsets': []}).session_id
        assert restore_policy(authority.persistence.bindings.receipt(sid).policy).cwd == folder  # tools run there
        assert found(folder) == {sid} and not found(sibling)
        seed_messages(authority.persistence, sid, {'role': 'user', 'content': 'hello'})
        await mutate(sid, 'reasoning', {'effort': 'high'})
        branch = (await mutate(sid, 'branch', {}))['branched_session_id']
        reset = (await mutate(sid, 'reset', {}))['target_session_id']
        assert {branch, reset} <= {r['id'] for r in raw_holder(authority.persistence)._read_all(
            'SELECT id FROM sessions WHERE cwd=?', (path_text(folder),))}
        sessions.update_cwd(branch, sibling, git_repo_root='\ufffd' * 5)  # as a git probe decodes such a root
        assert found(sibling) == {branch}
    finally:
        store.close_all_db_handles()


@pytest.mark.platforms("linux")
def test_continue_from_a_subfolder_that_is_not_utf8_keeps_its_repo(tmp_path, monkeypatch):
    from hermes_cli.main import _resolve_workspace_key
    legacy = os.fsdecode('заказ'.encode('cp1251'))
    for repo, key in ((tmp_path / 'repo', 'root'), (tmp_path / legacy, 'folder')):
        sub = repo / legacy
        os.makedirs(sub)
        subprocess.run(['git', 'init', '-q', str(repo)], check=True, stdin=subprocess.DEVNULL)
        monkeypatch.chdir(sub)
        # The root's own name decodes: it is the key. Lossily decoded, it would also name another repo.
        assert _resolve_workspace_key() == str(repo if key == 'root' else sub)


def test_canonical_create_contract_accepts_row_cwd():
    from tui_gateway.contracts.registry import CANONICAL_METHODS, canonical_param_problems
    contract = CANONICAL_METHODS['session.create']
    assert not canonical_param_problems(contract, {'source': 'cli', 'row_cwd': ''})
