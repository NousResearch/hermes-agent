"""Archived row edit/regenerate via the owning profile and the existing truncate guards."""
import copy
import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tui_gateway import server


def test_checkpoint_restore_uses_owner_store(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as store:
        sid = "archived-checkpoint"
        seed_session(store, sid, "tui")
        row_ids = [store.messages.append(sid, NewMessage(role, text, timestamp=float(i+1))) for i, (role, text)
                   in enumerate([("user", "first"), ("assistant", "reply"), ("user", "checkpoint"),
                                 ("assistant", "discard"), ("user", "later"), ("assistant", "later reply")])]
        store.messages.compact(sid, [NewMessage("user", "summary", compressed_summary=True)])
        session = {"session_key": sid, "profile_home": str(home), "history": [
            row.as_openai_message() for row in store.messages.read_conversation(sid, ConversationRequest(include_row_ids=True, repair_alternation=True))]}
        monkeypatch.setattr(server, "_get_db", lambda: pytest.fail("must use owner profile"))
        monkeypatch.setattr(server, "DEEP_TRUNCATE_ENFORCED", True)
        before = copy.deepcopy(session)
        params = {"truncate_before_row_id": row_ids[2], "truncate_before_user_ordinal": 1, "confirm_truncate": True}
        err, _ = server._truncate_history_for_submit("r", sid, session, params, set(row_ids))
        assert err["error"]["code"] == 4033
        assert session == before
        err, fields = server._truncate_history_for_submit("r", sid, session,
            {**params, "confirm_deep_truncate": True}, set(row_ids))
        assert err is None
        assert [row["content"] for row in session["history"]] == ["first", "reply"]
        assert fields["survivor_row_id_map"][str(row_ids[2])] is None
        assert fields["survivor_row_id_map"][str(row_ids[0])] == session["history"][0]["_row_id"]
        # The persisted replacement remains on a fresh resume.
        visible = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
        assert [row.content for row in visible] == ["first", "reply"]


def test_sqlite_insert_failure_rolls_back_every_prior_visibility_change(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder

    home = tmp_path / "profile"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as store:
        sid = "rollback-checkpoint"
        seed_session(store, sid, "tui")
        first = store.messages.append(sid, NewMessage("user", "first"))
        store.messages.append(sid, NewMessage("assistant", "reply"))
        target = store.messages.append(sid, NewMessage("user", "target"))
        store.messages.append(sid, NewMessage("assistant", "future reply"))
        store.messages.compact(sid, [NewMessage("user", "future summary", compressed_summary=True)])
        read = lambda: (store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL)), store.sessions.get(sid))
        before = read()
        # This is deliberately an injected failure after the visibility updates.
        raw_holder(store)._execute_write(lambda conn: conn.execute(
            "CREATE TRIGGER reject_restore BEFORE INSERT ON messages BEGIN SELECT RAISE(ABORT, 'disk failure'); END"))
        with pytest.raises(Exception, match="disk failure"):
            store.messages.restore_compacted_prefix(sid, target, confirm_deep=True)
        assert read() == before
