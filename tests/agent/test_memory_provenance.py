"""A saved memory can be traced back to the chat and files it was saved from.

The memory tool records the source of each committed entry version beside MEMORY.md; the
Journey detail checks each source for access when it is opened.
"""

import json
from types import SimpleNamespace

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from agent.learning_graph import _memory_cards, memory_node_id
from agent.learning_mutations import delete_node, edit_node, node_detail
from hermes_constants import get_hermes_home
from hermes_state import SessionDB
from tools.memory_tool_store import MemoryStore


def _save(session_id, messages, content):
    agent = SimpleNamespace(session_id=session_id, _memory_store=MemoryStore(), _memory_manager=None)
    ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1", messages=messages)
    result = json.loads(INLINE_TOOL_EXECUTORS["memory"](agent, {"action": "add", "target": "memory", "content": content}, ctx))
    assert result["success"], result


def _turn(user_text, *read_paths):
    calls = [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": p})}}
             for i, p in enumerate(read_paths)]
    return [{"role": "user", "content": "earlier turn"},
            {"role": "assistant", "tool_calls": [{"id": "old", "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": "/an/earlier/turn.txt"})}}]},
            {"role": "user", "content": user_text},
            *([{"role": "assistant", "content": "", "tool_calls": calls}] if calls else [])]


def _source_of(text):
    cards = _memory_cards()
    index = next(i for i, card in enumerate(cards) if card["body"].startswith(text))
    return node_detail(memory_node_id(cards[index], index))


def test_a_fact_opens_its_file_and_chat_until_they_are_revoked_and_legacy_stays_unattributed(tmp_path):
    db = SessionDB()
    db.create_session("chat-a", "cli")
    db.set_session_title("chat-a", "Office move")
    db.create_session("chat-b", "cli")
    db.close()
    lease = tmp_path / "lease.txt"
    lease.write_text("Office: Lisbon\n", encoding="utf-8")
    memories = get_hermes_home() / "memories"
    memories.mkdir(parents=True, exist_ok=True)
    (memories / "MEMORY.md").write_text("Imported before sources existed.", encoding="utf-8")

    _save("chat-a", _turn("remember where the office is", str(lease)), "Office is in Lisbon.")
    _save("chat-b", _turn("I prefer tea"), "User prefers tea.")

    from_file = _source_of("Office is in Lisbon.")["source"]
    assert from_file["attributed"] and from_file["origin"] == "assistant_tool"
    assert from_file["sources"] == [
        {"kind": "chat", "session_id": "chat-a", "available": True, "title": "Office move"},
        {"kind": "file", "path": str(lease), "available": True}]  # only this turn's reads
    from_chat = _source_of("User prefers tea.")["source"]
    assert [s["session_id"] for s in from_chat["sources"]] == ["chat-b"]
    assert _source_of("Imported before sources existed.")["source"] == {"attributed": False}
    # References only: no source body is copied into the sidecar.
    assert "Lisbon\n" not in (memories / "MEMORY.md.sources.json").read_text(encoding="utf-8")

    lease.unlink()
    db = SessionDB()
    db.delete_session("chat-b")
    db.close()
    assert [(s["kind"], s["available"], s.get("reason")) for s in _source_of("Office is in Lisbon.")["source"]["sources"]] == [
        ("chat", True, None), ("file", False, "missing")]
    assert _source_of("User prefers tea.")["source"]["sources"] == [
        {"kind": "chat", "session_id": "chat-b", "available": False, "reason": "deleted"}]


def test_an_edit_keeps_the_earlier_version_sources_and_a_delete_drops_the_record(tmp_path):
    db = SessionDB()
    db.create_session("chat-a", "cli")
    db.close()
    _save("chat-a", _turn("note the office"), "Office is in Lisbon; badge 41.")
    cards = _memory_cards()
    assert edit_node(memory_node_id(cards[0], 0), "Office is in Porto; badge 41.")["ok"]

    edited = _source_of("Office is in Porto; badge 41.")["source"]
    assert edited["origin"] == "journey_edit" and edited["sources"] == []
    assert [(h["origin"], [s.get("session_id") for s in h["sources"]]) for h in edited["history"]] == [
        ("assistant_tool", ["chat-a"])]

    cards = _memory_cards()
    assert delete_node(memory_node_id(cards[0], 0))["ok"]
    sidecar = json.loads((get_hermes_home() / "memories" / "MEMORY.md.sources.json").read_text(encoding="utf-8"))
    assert sidecar["entries"] == {}
