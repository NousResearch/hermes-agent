"""A compaction inside a turn: an older memory refresh it keeps must not override the prompt it just rebuilt."""
import copy
import json
from types import SimpleNamespace

import httpx
import pytest

from agent.runtime_scope import bind_state
from hermes_scope import Principal, Scope
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_seed import seed_session
from tools.memory_tool_store import MemoryStore

OLD, MID, NEW = "Staging uses port 8080.", "Staging uses port 9090.", "Staging uses port 7070."


def _newest(prompt, rows):
    seen = prompt + json.dumps([row.get("api_content") or row.get("content") for row in rows], ensure_ascii=False)
    return max((seen.rfind(port), port) for port in (OLD, MID, NEW))[1]


@pytest.mark.parametrize("in_place", [True, False])
def test_compaction_corrects_a_kept_refresh_before_the_next_request(tmp_path, monkeypatch, in_place):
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
        agent.compression_in_place = in_place
        history = []
        for text in ("One.", "Two.", "Three."):
            history = agent.run_conversation(text, conversation_history=history)["messages"]
        saved.write_text(MID, encoding="utf-8")
        history = agent.run_conversation("Four.", conversation_history=history)["messages"]
        monkeypatch.setattr(agent.context_compressor, "compress", lambda messages, *a, **k: [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary of prior turns"},
            {"role": "assistant", "content": "noted"}, *copy.deepcopy(messages[-2:])])
        saved.write_text(NEW, encoding="utf-8")
        history, prompt = agent._compress_context(history, None, force=True, approx_tokens=900_000)
        assert _newest(prompt, history) == NEW  # no turn start in between
        stored = [m.as_openai_message() for m in db.messages.read_resume_conversations(agent.session_id).model]
        assert _newest(prompt, stored) == NEW

        # The corrected row now holds both values; going back to the first is still a change.
        saved.write_text(MID, encoding="utf-8")
        agent.run_conversation("Which port?", conversation_history=history)
        assert _newest("", sent[-1]) == MID
    finally:
        db.close()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    MemoryStore._write_file(tmp_path / "MEMORY.md", [OLD])
    loaded = MemoryStore()
    loaded.load_from_disk()
    return loaded


def _refreshed(store, tmp_path, entry):
    MemoryStore._write_file(tmp_path / "MEMORY.md", [entry])
    return store.consume_freshness_context()


def test_correction_leaves_matching_rows_and_a_retained_prompt_alone(store, tmp_path):
    old_prompt = store.format_for_system_prompt("memory")
    note = _refreshed(store, tmp_path, NEW)
    rows = [{"role": "user", "content": "q", "api_content": f"q\n\n{note}"}]
    before = copy.deepcopy(rows)
    store.load_from_disk()
    assert store.correct_kept_refreshes(store.format_for_system_prompt("memory"), rows) is True
    assert rows == before
    rows[0]["api_content"] = "q\n\n" + _refreshed(store, tmp_path, MID)
    before = copy.deepcopy(rows)
    assert store.correct_kept_refreshes(old_prompt, rows) is False
    assert rows == before


def test_a_recomposed_request_drops_only_the_superseded_refresh():
    from agent.turn_context import _without_superseded_memory_note
    note = "[Native memory refreshed]\nold fact"
    agent = SimpleNamespace(_native_memory_note=note, _native_memory_note_superseded=False)
    context = f"hook context\n\n{note}"
    assert _without_superseded_memory_note(agent, context) == context
    agent._native_memory_note_superseded = True
    assert _without_superseded_memory_note(agent, context) == "hook context"


def test_hosted_scope_reads_no_host_memory_files(store, monkeypatch):
    reads = []
    real = store._read_raw_checked
    monkeypatch.setattr(store, "_read_raw_checked", lambda path: reads.append(path) or real(path))
    user = Principal("u1")
    with bind_state(Scope("acme", "agent-a", user, owner=user, can_administer=True)):
        store.restore_delivery_baseline("prompt", [])
        assert store.correct_kept_refreshes("prompt", []) is False
        assert store.consume_freshness_context() == ""
    assert reads == []
    store.restore_delivery_baseline("prompt", [])
    assert reads
