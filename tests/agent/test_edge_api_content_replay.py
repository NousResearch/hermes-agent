"""End-to-end wire replay invariants for edge-mode working-memory scratchpad injection."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_api_content_sidecar import (
    _MockHandler,
    _chat_requests,
    _tc_resp,
    _text_resp,
    _user_messages,
    conversation,
    transcript_rows,
)


@pytest.fixture
def edge_wire_env():
    from http.server import ThreadingHTTPServer
    import threading

    _MockHandler.captured_requests = []
    _MockHandler.response_queue = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    test_home = tempfile.mkdtemp(prefix="hermes_edge_wire_")
    os.makedirs(os.path.join(test_home, ".hermes"))
    prev_home = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = os.path.join(test_home, ".hermes")

    from run_agent import AIAgent

    db = open_persistence(profile_scope(home=Path(test_home)))
    sid = "sess-edge-wire"

    def make_agent():
        agent = AIAgent(
            api_key="test-key",
            base_url=f"http://127.0.0.1:{port}/v1",
            provider="openai-compat",
            model="test-model",
            max_iterations=10,
            enabled_toolsets=[],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            save_trajectories=False,
            platform="cli",
            persistence=db,
            session_id=sid,
            edge_mode=True,
            local_context_budget=4000,
        )
        agent.valid_tool_names = {"read_file"}
        return agent

    try:
        yield make_agent, _MockHandler, db, sid
    finally:
        srv.shutdown()
        db.close()
        shutil.rmtree(test_home, ignore_errors=True)
        if prev_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = prev_home


def test_edge_string_turn_freezes_prefix_stamps_sidecar_and_replays_after_resume(edge_wire_env):
    """Turn 1 tool-round absorb mutates live scratchpad, yet round 2 and resumed Turn 2 replay Turn 1 bytes."""
    make_agent, handler, db, sid = edge_wire_env
    agent1 = make_agent()

    updated_block = (
        "### CRIT\n"
        "- **Goal:** hello please\n"
        "- **Phase:** execute\n\n"
        "### KNOW\n"
        "- **Facts:** verified cache invariant\n"
        "- **Faults:** —\n\n"
        "### NEXT\n"
        "- [ ] finish"
    )
    tc_with_content = _tc_resp("read_file", '{"file_path": "/nonexistent-path"}')
    tc_with_content["choices"][0]["message"]["content"] = updated_block
    handler.response_queue.append(tc_with_content)
    handler.response_queue.append(_text_resp("done"))

    agent1.run_conversation("hello please", conversation_history=[], task_id="t1")

    reqs = _chat_requests(handler)
    assert len(reqs) == 2
    sent_1 = _user_messages(reqs[0])[0]["content"]
    sent_2 = _user_messages(reqs[1])[0]["content"]
    assert "<!-- edge_wm -->" in sent_1
    assert "- **Phase:** explore" in sent_1
    assert sent_2 == sent_1

    # No bookkeeping key reaches the provider wire.
    for req in reqs:
        for msg in req.get("messages", []):
            assert "api_content" not in msg

    user_rows = [r for r in transcript_rows(db, sid) if r["role"] == "user"]
    assert user_rows[0]["content"] == "hello please"
    assert user_rows[0]["api_content"] == sent_1

    # Live DB scratchpad captured the absorbed update.
    assert "- **Phase:** execute" in (db.sessions.get_edge_working_memory(sid) or "")

    # Turn 2 after resume (fresh AIAgent from persisted store):
    turn_1_bytes = json.dumps(_user_messages(reqs[0])[0], sort_keys=True)
    history = conversation(db, sid)
    handler.captured_requests = []
    handler.response_queue.append(_text_resp("second done"))

    agent2 = make_agent()
    agent2.run_conversation("second question", conversation_history=history, task_id="t2")

    t2_users = _user_messages(_chat_requests(handler)[0])
    assert json.dumps(t2_users[0], sort_keys=True) == turn_1_bytes
    assert "- **Phase:** execute" in t2_users[-1]["content"]
    assert "verified cache invariant" in t2_users[-1]["content"]


def test_edge_multimodal_turn_persists_replays_and_keeps_clean_previous_message(edge_wire_env):
    """First multimodal turn injects edge_wm as a durable text part without breaking typed ask recall."""
    from agent.turn_context import _previous_user_message_text
    from run_agent import AIAgent

    make_agent, handler, db, sid = edge_wire_env
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    turn = [{"type": "text", "text": "what is this"}, image]

    agent1 = make_agent()
    handler.response_queue.append(_text_resp("looks like a square"))
    with patch.object(AIAgent, "_model_supports_vision", return_value=True):
        agent1.run_conversation(list(turn), conversation_history=[], task_id="t1")

    sent = _user_messages(_chat_requests(handler)[0])[0]["content"]
    assert isinstance(sent, list)
    assert any(p.get("type") == "text" and "<!-- edge_wm -->" in p.get("text", "") for p in sent)
    assert "base64" not in (db.sessions.get_edge_working_memory(sid) or "")

    history = conversation(db, sid)
    assert _previous_user_message_text(history) == "what is this"

    handler.captured_requests = []
    handler.response_queue.append(_text_resp("still a square"))
    agent2 = make_agent()
    with patch.object(AIAgent, "_model_supports_vision", return_value=True):
        agent2.run_conversation("explain more", conversation_history=history, task_id="t2")

    replayed = _user_messages(_chat_requests(handler)[0])[0]["content"]
    assert replayed == history[0]["content"]
