"""Real compaction: a saved-memory change still reaches the chat when the compaction commit fails, or keeps an older refresh."""
import copy
import json
from unittest.mock import patch

import httpx
import pytest

from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_seed import seed_session

OLD, MID, NEW = "Staging uses port 8080.", "Staging uses port 9090.", "Staging uses port 7070."


@pytest.mark.parametrize("commit_fails,moa", [(True, False), (False, False), (True, True)])
def test_change_around_compaction_reaches_an_open_chat(tmp_path, monkeypatch, commit_fails, moa):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "memories").mkdir()
    saved = tmp_path / "memories" / "MEMORY.md"
    saved.write_text(OLD, encoding="utf-8")
    sent = []

    def send(self, request, **_):
        body = json.loads(request.content)
        if body.get("tools"):
            sent.append(body["messages"])
        return httpx.Response(200, request=request, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": "test/model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10}})

    monkeypatch.setattr(httpx.Client, "send", send)
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "open", "cli", model="test/model", title="open")
        agent = AIAgent(api_key="k", base_url="http://127.0.0.1:9/v1", model="test/model", platform="cli",
                        quiet_mode=True, persistence=db, session_id="open", skip_context_files=True,
                        enabled_toolsets=["memory"])
        agent._disable_streaming = True
        agent.compression_in_place = True
        history = []
        for text in ("One.", "Two.", "Three."):
            history = agent.run_conversation(text, conversation_history=history)["messages"]
        if not commit_fails:  # an older refresh sits in the tail the compaction keeps
            saved.write_text(MID, encoding="utf-8")
            history = agent.run_conversation("Four.", conversation_history=history)["messages"]
        saved.write_text(NEW, encoding="utf-8")
        size = len(history)
        monkeypatch.setattr(agent.context_compressor, "compress", lambda messages, *a, **k: [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary of prior turns"},
            {"role": "assistant", "content": "noted"}, *copy.deepcopy(messages[-2:])])

        def locked(*_a, **_k):
            raise RuntimeError("database is locked")

        with patch.object(type(db.messages), "compact", locked if commit_fails else type(db.messages).compact):
            history, _ = agent._compress_context(history, None, force=True, approx_tokens=900_000)
        assert (len(history) == size) is commit_fails
        if moa:  # Exercise the MoA turn preparation on the same capture transport.
            agent.provider = "moa"
        agent.run_conversation("Which port is staging on?", conversation_history=history)
        prompt, *rest = sent[-1]
        assert prompt["role"] == "system"
        seen = json.dumps([prompt, *rest])
        # The newest statement about the port must be the saved one.
        assert max((seen.rfind(port), port) for port in (OLD, MID, NEW))[1] == NEW
    finally:
        db.close()
