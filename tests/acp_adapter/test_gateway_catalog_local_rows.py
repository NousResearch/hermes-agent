"""session/list finds editor threads the gateway owner stores as ``local`` (#143547 ACP-24)."""
from acp_adapter.catalog import catalog_sessions, listed_surfaces
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


def _seed_local(tmp_path, created_by):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        for sid, created in created_by:
            seed_session(db, sid, 'local', cwd=str(tmp_path))
            raw_holder(db)._execute_write(lambda conn, sid=sid, created=created: conn.execute(
                'UPDATE sessions SET created_source = ? WHERE id = ?', (created, sid)))
            seed_messages(db, sid, {'role': 'user', 'content': 'saved turn'})


def test_catalog_lists_gateway_owned_editor_threads_only(tmp_path):
    _seed_local(tmp_path, (('editor-thread', 'acp'), ('cli-chat', 'cli')))
    assert [row['session_id'] for row in catalog_sessions(tmp_path, str(tmp_path))] == ['editor-thread']


def test_catalog_lists_the_surfaces_acp_session_list_surfaces_opts_into(tmp_path):
    _seed_local(tmp_path, (('editor-thread', 'acp'), ('tui-chat', 'tui'), ('cli-chat', 'cli'),
                           ('oneshot-run', 'oneshot')))
    surfaces = listed_surfaces({'acp': {'session_list_surfaces': ['acp', 'tui', 'oneshot']}})
    listed = {row['session_id'] for row in catalog_sessions(tmp_path, str(tmp_path), surfaces)}
    # ``oneshot`` is an internal label human pickers hide, not a surface to opt into.
    assert listed == {'editor-thread', 'tui-chat'}


def test_listed_surfaces_is_acp_for_a_missing_or_unusable_setting():
    for config in ({}, {'acp': None}, {'acp': {'session_list_surfaces': 'tui'}},
                   {'acp': {'session_list_surfaces': []}}, {'acp': {'session_list_surfaces': ['bogus', 3]}}):
        assert listed_surfaces(config) == ('acp',), config
