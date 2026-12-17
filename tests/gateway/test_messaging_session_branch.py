"""A Desktop branch of a messaging chat keeps the parent on its own lane."""
import json

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import initialize_session_authority
from gateway.session_controls import AuthorityConnection
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("compressed", [False, True])
async def test_branch_messaging_chat_preserves_lane_and_selected_history(tmp_path, monkeypatch, compressed):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="owner")
    viewer = AuthorityConnection(authority, object(), {
        "provider": "local", "user_id": "desktop-user", "profile_id": authority.profile_id, "instance_id": "owner",
        "capabilities": ["session:read", "session:control", "session:create"],
    })
    source = SessionSource(platform=Platform("teams"), chat_id="private-chat", user_id="teams-user", chat_type="dm")
    try:
        root = authority.register(source).session_id
        route = runner.session_store._generate_session_key(source)
        db = authority.persistence
        parent = root
        if compressed:
            parent = "teams-segment"
            seed_messages(db, root, {"role": "user", "content": "earlier conversation"})
            db.lineage.publish_compression_child(
                root, CompressionChild(session_id=parent, source="teams"),
                [NewMessage.from_live({"role": "user", "content": "earlier summary"})],
                require_compression_lease=False,
            )
            assert runner.session_store.advance_compression_session(route, root, parent) is not None
            db.routing.record_session_peer(
                parent, source="teams", user_id=source.user_id, session_key=route, chat_id=source.chat_id,
                chat_type="dm", origin_json=json.dumps(source.to_dict()),
            )
        _, boundary, _ = seed_messages(
            db, parent, {"role": "user", "content": "original question"},
            {"role": "assistant", "content": "answer to branch from"},
            {"role": "user", "content": "later message"},
        )
        fences = db.sessions.get(root)
        request = {"id": 1, "method": "session.mutate", "params": {
            "session_id": root, "request_id": "selected-branch", "operation": "branch",
            "expected_revision": fences.runtime_revision, "expected_generation": fences.runtime_generation,
            "payload": {"through_message_id": boundary},
        }}
        result = await viewer.dispatch(request)
        assert "result" in result, result
        child_id = result["result"]["branched_session_id"]
        child = db.sessions.get(child_id)
        assert child.parent_session_id == parent
        assert child.origin["platform"] == "local"
        assert child.user_id == viewer.actor.subject
        assert db.bindings.receipt(child_id).policy["source"] == "gui"
        entries = [m["content"] for m in conversation(db, child_id)]
        prefix = ["earlier summary"] if compressed else []
        assert entries == [*prefix, "original question", "answer to branch from"]
        assert [m["content"] for m in conversation(db, parent)][-1] == "later message"
        assert runner.session_store.get_or_create_session(source).session_id == parent
        assert (await viewer.dispatch(request))["result"] == result["result"]
        foreign_boundary, = seed_messages(db, child_id, {"role": "user", "content": "child only"})
        invalid = await viewer.dispatch({"id": 2, "method": "session.mutate", "params": {
            **request["params"], "request_id": "invalid-boundary",
            "expected_revision": result["result"]["revision"], "payload": {"through_message_id": foreign_boundary},
        }})
        assert invalid["error"]["message"] == "invalid_params"
        authority.sessions.pop(child_id)
        assert (await viewer.dispatch({
            "id": 3, "method": "session.resume", "params": {"session_id": child_id},
        }))["result"]["session_id"] == child_id
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()
