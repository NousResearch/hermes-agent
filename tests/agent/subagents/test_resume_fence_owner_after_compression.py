"""RUN-036: a resumed child's write fence belongs to the parent CONVERSATION, not its current segment.

The scheduler's automatic resume runs on a stand-in parent with the dispatch-time session id; a parent's own
continue after its chat compacted runs on the newest segment. Both are the same owner, so neither is refused as
"a different parent". A branch of that conversation, or another conversation, is a different owner and still is.
Drives the real ``continuation._start`` over a real store, stopping just after the fence (child build refused).
"""

import json

import pytest

from agent.subagents import continuation, effect_fence
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

SID = "sa-owner-1"


class _Route:
    creds = {"provider": "custom", "model": "m"}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.subagents.spawn._build_children", lambda *a, **kw: ([], "stop after fence"))
    monkeypatch.setattr("agent.subagents.live_log.create_live_transcripts", lambda *a, **kw: (None, [], []))
    effect_fence._fences.clear()
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "p-root", "cli")
        db.sessions.end("p-root", "compression")
        seed_session(db, "p-tip", "cli", parent_session_id="p-root")  # its compression continuation
        seed_session(db, "p-branch", "cli", parent_session_id="p-root", model_config={"_branched_from": "p-root"})
        seed_session(db, "other", "cli")
        seed_session(db, "child-s", "subagent", parent_session_id="p-root", model_config={"_delegate_from": "p-root"})
        call = {"id": "call_1", "type": "function",
                "function": {"name": "remote_submit", "arguments": json.dumps({"ticket": "T-1"})}}
        db.messages.append("child-s", NewMessage(role="user", content="file the ticket"))
        db.messages.append("child-s", NewMessage(role="assistant", content="", tool_calls=(call,)))  # result lost
        yield db
    effect_fence._fences.clear()


def _resume_as(db, parent_sid):
    parent = type("Parent", (), {"session_id": parent_sid, "_session_db": db, "persistence": None})()
    spec = {"route": _Route(), "session_id": "child-s", "goal": "file the ticket"}
    return continuation._start(SID, "go on", spec, parent, background=True)


def test_fence_owner_is_the_conversation_across_compression_and_never_another_one(store):
    # Automatic resume: stand-in parent on the dispatch-time segment fences the uncertain write.
    assert _resume_as(store, "p-root") == (None, "stop after fence")
    assert effect_fence._load(SID)["owner"] == "p-root"
    # The parent compacted (new segment) and continues the child itself: same owner, the fence still governs.
    assert _resume_as(store, "p-tip") == (None, "stop after fence")
    assert effect_fence.refusal("child-s", "remote_submit", {"ticket": "T-1"})
    # A branch of that conversation, or another conversation, never inherits it.
    for stranger in ("p-branch", "other"):
        with pytest.raises(ValueError, match="different parent"):
            _resume_as(store, stranger)
    assert effect_fence._load(SID)["owner"] == "p-root"
