"""MCP Apps ``ui/update-model-context`` (``mcp.app.update_model_context``): what reaches the next user turn's model input."""

import types

from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.tui_gateway.test_tui_gateway_server import _dispatch_sync, _ImmediateThread, _session
from tui_gateway import server


def test_mcp_app_model_context_reaches_the_next_turn_once_wrapped(monkeypatch, tmp_path):
    """MCP Apps ``ui/update-model-context``: the view's LAST update (spec 1101) reaches the next
    user turn's model input once, wrapped as untrusted MCP output; the user's own text stays as
    typed, a turn the user did not send (a wake-up) leaves the context waiting, and an empty update
    clears it."""
    captured = []

    class _Agent:
        session_id = "agent-sid"

        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **kwargs):
            captured.append((prompt, kwargs.get("persist_user_message")))
            return {"final_response": "reply", "messages": [{"role": "assistant", "content": "reply"}]}

    db = storage_handle(tmp_path)
    seed_session(db, "agent-sid", "tui", model="test/model")
    seed_messages(db, "agent-sid", {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call-1", "type": "function", "function": {"name": "mcp__srv__view", "arguments": "{}"}}]},
        {"role": "tool", "content": "{}", "tool_name": "mcp__srv__view", "tool_call_id": "call-1",
         "display_metadata": {"mcp_app": {"server": "srv", "tool": "view", "arguments": {}}}})
    transport = types.SimpleNamespace(write=lambda frame: True)
    session = _session(agent=_Agent(), transport=transport)
    session["profile_home"] = str(tmp_path)  # the RPC scope hydrates the profile's secrets from here
    server._sessions["sid"] = session

    def update(**params):
        reply = _dispatch_sync({"id": "u", "method": "mcp.app.update_model_context",
                                "params": {"session_id": "sid", "tool_call_id": "call-1", **params}}, transport)
        assert reply.get("result") == {}, reply

    def submit(text):
        resp = server.handle_request({"id": "1", "method": "prompt.submit", "params": {"session_id": "sid", "text": text}})
        assert resp.get("result"), resp

    try:
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
        monkeypatch.setattr(server, "_emit", lambda *a: None)
        for context in ("superseded selection " * 3, "the user picked Oslo on the map " * 2):
            update(content=[{"type": "text", "text": context}])
        server._run_prompt_submit("wake", "sid", server._sessions["sid"], "wake-up")
        submit("hi")
        update(content=[{"type": "text", "text": "a selection the view took back " * 2}])
        update(content=[], structured_content={})
        submit("again")
    finally:
        server._sessions.pop("sid", None)

    (wake, _), (first, persisted), (second, _) = captured
    assert wake == "wake-up"
    assert persisted == "hi" and first.endswith("\n\nhi") and second == "again"
    assert "the user picked Oslo" in first and "superseded selection" not in first
    assert '<untrusted_tool_result source="mcp__srv__view">' in first
