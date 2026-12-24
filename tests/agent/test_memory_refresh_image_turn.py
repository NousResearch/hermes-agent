"""A saved-memory change on an image turn reaches the model through the sidecar, never the user's own text."""
import copy
import json
from types import SimpleNamespace

import httpx
import pytest

from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.memory_tool import memory_tool

OLD, MID, NEW = "Staging uses port 8080.", "Staging uses port 9090.", "Staging uses port 7070."
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}}


def _ask():
    return [{"type": "text", "text": "Second."}, copy.deepcopy(IMAGE)]


@pytest.mark.parametrize("removed", [False, True], ids=["changed", "removed"])
def test_image_turn_memory_stays_out_of_the_ask_and_can_be_superseded_after_resume(tmp_path, monkeypatch, removed):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "memories").mkdir()
    (tmp_path / "memories" / "MEMORY.md").write_text(OLD, encoding="utf-8")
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

        def fresh():
            agent = AIAgent(api_key="k", base_url="http://127.0.0.1:9/v1", model="test/model", platform="cli",
                            quiet_mode=True, persistence=db, session_id="open", skip_context_files=True,
                            enabled_toolsets=["memory"])
            agent._disable_streaming, agent.compression_in_place = True, True
            # Image parts go to the wire unchanged (the default for a vision model).
            agent._model_supports_vision = lambda *a, **k: True
            return agent

        def stored():
            return [m.as_openai_message() for m in db.messages.read_resume_conversations("open").model]

        agent = fresh()
        history = agent.run_conversation("First.", conversation_history=[])["messages"]
        assert json.loads(memory_tool(action="patch", target="memory", old_text=OLD, content=MID,
                                      store=agent._memory_store))["success"]
        history = agent.run_conversation(_ask(), conversation_history=history)["messages"]
        row = next(m for m in history if isinstance(m["content"], list))
        assert row["content"] == _ask()
        saved = next(m for m in stored() if "Second." in str(m["content"]))
        assert saved["content"] == "Second.\n[screenshot]" and MID in saved["api_content"]

        # Live, the model got the picture and the note; the next request replays that row unchanged.
        first = sent[-1]
        assert [p["type"] for p in first[-1]["content"]] == ["text", "image_url", "text"]
        assert MID in first[-1]["content"][-1]["text"]
        agent.run_conversation("Third.", conversation_history=history)
        assert sent[-1][:len(first)] == first

        # Reopened from disk, the kept row must yield to newer memory once the prompt is rebuilt.
        agent = fresh()
        history = agent.run_conversation("Fourth.", conversation_history=stored())["messages"]
        cached = sent[-1]
        assert MID in str(cached) and str(cached).count("[Native memory refreshed]") == 1
        change = {"action": "remove", "old_text": MID} if removed else {"action": "patch", "old_text": MID, "content": NEW}
        assert json.loads(memory_tool(target="memory", store=agent._memory_store, **change))["success"]
        monkeypatch.setattr(agent.context_compressor, "compress", lambda messages, *a, **k: [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary of prior turns"},
            {"role": "assistant", "content": "noted"}, *copy.deepcopy(messages[-6:])])
        history, _ = agent._compress_context(history, None, force=True, approx_tokens=900_000)
        for rows in (history, stored()):
            text = "".join(m.get("api_content") or str(m["content"]) for m in rows)
            assert text.rfind("MEMORY.md is now empty." if removed else NEW) > text.rfind(MID) > -1
            assert not any("Native memory refreshed" in str(m["content"]) for m in rows)
    finally:
        db.close()


@pytest.mark.parametrize("shape", ["projection", "parts", "clean-override"])
def test_a_row_stored_before_the_turn_began_gets_the_memory_sidecar(tmp_path, shape):
    import threading
    from agent.turn_context import _append_multimodal_context, _merge_gateway_notes, _stamp_multimodal_memory
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s", "cli")
        live = _ask() if shape != "clean-override" else [*_ask(), {"type": "text", "text": "[API only]"}]
        row = {"role": "user", "content": live}
        [row["_row_id"]] = seed_messages(db, "s", {
            "role": "user", "content": _ask() if shape == "parts" else "Second.\n[screenshot]"})
        agent = SimpleNamespace(
            _session_db=db, persistence=db, session_id="s", _session_persist_lock=threading.Lock(),
            _persist_user_message_override=_ask() if shape == "clean-override" else None, _last_compaction_in_place=False,
            _memory_store=SimpleNamespace(consume_freshness_context=lambda: "[Native memory refreshed]\nfact"))
        context = _merge_gateway_notes(agent, [row], 0, "", "")
        _append_multimodal_context(agent, row, "", context, preflight_compressed=False)
        _stamp_multimodal_memory(agent, row)
        saved = conversation(db, "s")[-1]
        assert "fact" not in str(saved["content"]) and "fact" not in str(row["content"])
        assert saved["api_content"] == row["api_content"] and saved["api_content"].endswith("\nfact")
    finally:
        db.close()


def test_a_sidecar_never_replaces_live_media():
    from session_rules.turns import wire_content
    note = "[Native memory refreshed]\nfact"
    assert wire_content("Second.", f"Second.\n\n{note}") == f"Second.\n\n{note}"
    assert wire_content(_ask(), f"Second.\n[screenshot]\n{note}") == [*_ask(), {"type": "text", "text": note}]
    rewritten = wire_content(_ask(), f"Second.\n[API only]\n[screenshot]\n{note}")
    assert IMAGE in rewritten and note in rewritten[0]["text"]


@pytest.mark.parametrize("spoken", ["", "Reply briefly."])
def test_codex_text_turn_forwards_memory_but_keeps_the_original_ask(spoken):
    from agent.conversation_loop import _codex_app_server_turn

    sent = {}
    agent = SimpleNamespace(_native_memory_note=NEW, _run_codex_app_server_turn=lambda **kw: sent.update(kw) or {})
    state = SimpleNamespace(user_message="Which port?", original_user_message="Which port?", _spoken_reply_note=spoken,
                            messages=[], effective_task_id="t", _should_review_memory=False, turn_id="turn")
    _codex_app_server_turn(agent, state)
    assert sent["user_message"] == "\n\n".join(filter(None, ["Which port?", spoken, NEW]))
    assert sent["original_user_message"] == state.user_message == "Which port?"
