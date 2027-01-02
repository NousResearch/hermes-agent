"""One result per conversation: /new and /branch start another one, a compaction rotation does not."""
import json

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import SessionLineageKind
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


def _user(text):
    return {"role": "user", "content": text}


def test_new_and_branch_chats_are_listed_apart_and_a_rotated_chat_once(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        def found(query, **args):
            hits = json.loads(session_search(query=query, limit=10, persistence=db, **args))["results"]
            return sorted((hit["session_id"], hit["title"]) for hit in hits)

        seed_session(db, "mon", "cli", title="Monday")
        seed_session(db, "tue", "cli", title="Tuesday", parent_session_id="mon", lineage_kind=SessionLineageKind.RESET)
        seed_session(db, "fork", "cli", title="Fork", parent_session_id="tue", lineage_kind=SessionLineageKind.BRANCH)
        for sid in ("mon", "tue", "fork"):
            seed_messages(db, sid, _user(f"zyzzyva notes, {sid}"))
        db.sessions.end("mon", "session_reset")
        # The /new chat rotates twice; its later segments copy its reset marker and start before their parent's end.
        for parent, child in (("tue", "tue-2"), ("tue-2", "tue-3")):
            db.lineage.publish_compression_child(parent, CompressionChild(child, "cli", model_config={"_reset_from": "mon"}),
                                                 [NewMessage.from_live(_user("zyzzyva summary"))], require_compression_lease=False)
        assert db.sessions.get("tue-2").started_at < db.sessions.get("tue").ended_at

        hits = found("zyzzyva")
        assert len(hits) == 3 and hits[:2] == [("fork", "Fork"), ("mon", "Monday")] and hits[2][0].startswith("tue")
        assert found("Monday") == [("mon", "Monday")]
        # What is in the asking chat's live context stays out: a branch holds its parent's transcript.
        assert ("mon", "Monday") in found("zyzzyva", current_session_id="tue-3")
        assert "tue-3" not in dict(found("zyzzyva", current_session_id="tue-3"))
