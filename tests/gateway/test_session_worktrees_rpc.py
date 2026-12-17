"""``session.worktrees`` over the real dispatch: a stored conversation's recorded checkouts read back
without the conversation being loaded first, and survive a compression rotation."""
import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.gateway.test_session_mutation_model_busy import _owner


def _checkout(path, branch):
    (path / '.git').mkdir(parents=True)
    (path / '.git' / 'HEAD').write_text(f'ref: refs/heads/{branch}\n', encoding='utf-8')
    return str(path)


@pytest.mark.asyncio
async def test_a_stored_conversation_lists_its_checkouts_before_it_is_loaded(tmp_path, monkeypatch):
    from gateway.session_local_recovery import transcript_target

    async def handle(event):
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        lane = _checkout(tmp_path / 'lane-1', 'feat/lane-1')
        target = transcript_target(authority, ref)
        db.sessions.patch_model_config(target, {'_worktrees': [{'path': lane, 'subagent_id': 'sa-0', 'goal': 'Fix'}]})
        db.sessions.end(target, 'cli_close')
        del authority.sessions[ref.session_id]  # as a restart leaves an ended conversation

        reply = await owner.dispatch({'id': 1, 'method': 'session.worktrees', 'params': {'session_id': ref.session_id}})
        assert reply.get('result') == {'worktrees': [
            {'path': lane, 'branch': 'feat/lane-1', 'repo': lane, 'subagent_id': 'sa-0', 'goal': 'Fix'}]}, reply
    finally:
        await owner.close()
        store.close_all_db_handles()


def test_a_compression_rotation_keeps_the_recorded_checkouts(tmp_path):
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    db = open_persistence(profile_scope(home=tmp_path / 'hermes'))
    try:
        rows = [{'path': str(tmp_path), 'subagent_id': 'sa-0', 'goal': 'Fix'}]
        db.sessions.create(NewSession('wt-root', 'cli'))
        db.sessions.patch_model_config('wt-root', {'_worktrees': rows})
        db.lineage.publish_compression_child('wt-root', CompressionChild('wt-tip', 'cli'),
                                             [NewMessage('user', 'summary', timestamp=1.0)],
                                             require_compression_lease=False)
        assert db.lineage.tip('wt-root') == 'wt-tip'
        assert db.sessions.get_model_config_value('wt-tip', '_worktrees') == rows
    finally:
        db.close()
