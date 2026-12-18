"""A saved memory can be traced back to the chat and files it was saved from.

The memory tool records the source of each committed entry version beside MEMORY.md; the
Journey detail checks each source for access when it is opened.
"""

import json
from types import SimpleNamespace

import pytest

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from agent.learning_graph import _memory_cards, memory_node_id
from agent.learning_mutations import delete_node, edit_node, node_detail
from approval import write_approval as wa
from hermes_constants import get_hermes_home
from hermes_state import SessionDB
from tools.memory_tool import apply_memory_pending
from tools.memory_tool_store import MemoryStore
from tools.skill_provenance import reset_current_write_origin, set_current_write_origin

_READ_OK = json.dumps({"content": "1|Office: Lisbon", "total_lines": 1})


def _write(session_id, messages, args, origin="assistant_tool"):
    agent = SimpleNamespace(session_id=session_id, _memory_store=MemoryStore(), _memory_manager=None,
                            _memory_write_origin=origin)
    ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1", messages=messages)
    result = json.loads(INLINE_TOOL_EXECUTORS["memory"](agent, {"target": "memory", **args}, ctx))
    assert result["success"], result
    return result


def _save(session_id, messages, content):
    _write(session_id, messages, {"action": "add", "content": content})


def _batch(session_id, *operations):
    return _write(session_id, _turn("tidy up"), {"operations": list(operations)})


def _turn(user_text, *reads):
    """*reads*: a path (read, succeeded) or ``(path, result content or None for still running)``."""
    reads = [r if isinstance(r, tuple) else (r, _READ_OK) for r in reads]
    calls = [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": p})}}
             for i, (p, _) in enumerate(reads)]
    results = [{"role": "tool", "tool_call_id": f"c{i}", "content": out} for i, (_, out) in enumerate(reads)
               if out is not None]
    return [{"role": "user", "content": "earlier turn"},
            {"role": "assistant", "tool_calls": [{"id": "old", "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": "/an/earlier/turn.txt"})}}]},
            {"role": "tool", "tool_call_id": "old", "content": _READ_OK},
            {"role": "user", "content": user_text},
            *([{"role": "assistant", "content": "", "tool_calls": calls}, *results] if calls else [])]


def _record(text):
    sidecar = json.loads((get_hermes_home() / "memories" / "MEMORY.md.sources.json").read_text(encoding="utf-8-sig"))
    from agent.learning_graph import memory_fingerprint
    return sidecar["entries"].get(memory_fingerprint(text))


def _lineage(text):
    record = _record(text) or {}
    return (record.get("origin"), record.get("session_id"),
            [(h.get("origin"), h.get("session_id")) for h in record.get("history") or []])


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

    from tools.builtin.files.models import directory_listing

    listing = json.dumps(directory_listing(str(tmp_path), structured=False))
    image = tmp_path / "scan.png"
    image.write_bytes(b"\x89PNG")
    binary = json.dumps({"error": f"Cannot read binary file '{image}' (.png)."})
    _save("chat-a", _turn("remember where the office is", str(lease), (str(image), binary), (str(tmp_path), listing),
                          (str(tmp_path / "gone.txt"), json.dumps({"error": "File not found: gone.txt"})),
                          (str(tmp_path / "running.txt"), None)), "Office is in Lisbon.")
    _save("chat-b", _turn("I prefer tea"), "User prefers tea.")

    from_file = _source_of("Office is in Lisbon.")["source"]
    assert from_file["attributed"] and from_file["origin"] == "assistant_tool"
    assert from_file["sources"] == [
        {"kind": "chat", "session_id": "chat-a", "available": True, "title": "Office move"},
        {"kind": "file", "path": str(lease), "available": True}]  # only this turn's successful, finished reads
    from_chat = _source_of("User prefers tea.")["source"]
    assert [s["session_id"] for s in from_chat["sources"]] == ["chat-b"]
    assert _source_of("Imported before sources existed.")["source"] == {"attributed": False}
    # References only: no source body is copied into the sidecar.
    assert "Lisbon\n" not in (memories / "MEMORY.md.sources.json").read_text(encoding="utf-8-sig")

    lease.unlink()
    db = SessionDB()
    db.delete_session("chat-b")
    db.close()
    assert [(s["kind"], s["available"], s.get("reason")) for s in _source_of("Office is in Lisbon.")["source"]["sources"]] == [
        ("chat", True, None), ("file", False, "missing")]
    assert _source_of("User prefers tea.")["source"]["sources"] == [
        {"kind": "chat", "session_id": "chat-b", "available": False, "reason": "deleted"}]


def test_graph_edit_never_reassigns_an_existing_fact_to_a_different_source():
    first, second = "Office is in Lisbon.", "Prefers jasmine tea."
    _save("office", _turn("office"), first)
    _save("tea", _turn("tea"), second)
    original = [_lineage(first), _lineage(second)]
    cards = _memory_cards()
    idx = next(i for i, card in enumerate(cards) if card["body"] == first)
    node = memory_node_id(cards[idx], idx)
    assert edit_node(node, f"  {first}  ")["ok"]
    assert [_lineage(first), _lineage(second)] == original
    assert not edit_node(node, second)["ok"]
    assert [_lineage(first), _lineage(second)] == original


def test_graph_does_not_offer_a_source_chat_owned_by_another_profile():
    db = SessionDB()
    db.create_session("other-chat", "cli", profile_name="other")
    db.set_session_title("other-chat", "Other profile title")
    db.close()
    _save("other-chat", _turn("note the office"), "Office is in Lisbon.")
    chat, = _source_of("Office is in Lisbon.")["source"]["sources"]
    assert not chat["available"] and "title" not in chat

def test_a_read_spilled_by_the_turn_budget_counts_and_a_relative_read_before_a_cd_is_not_guessed(tmp_path, monkeypatch):
    from tools.results import maybe_persist_tool_result

    monkeypatch.chdir(tmp_path)
    big = tmp_path / "handbook.md"
    big.write_text("Office: Lisbon\n" * 4000, encoding="utf-8")
    served = json.dumps({"content": "".join(f"{i}|Office: Lisbon\n" for i in range(1, 4001)), "total_lines": 4000})
    spilled = maybe_persist_tool_result(served, "_budget", "c0", threshold=0)
    assert spilled.startswith("<persisted-output>")  # what _finalize_tool_batch leaves in the transcript
    (tmp_path / "notes.txt").write_text("Desk 4\n", encoding="utf-8")
    messages = _turn("remember the office", (str(big), spilled), "notes.txt", "later.txt")
    # A terminal call between the two relative reads: ``notes.txt`` was read in a cwd that may be gone.
    calls = messages[-4]["tool_calls"]
    calls.insert(2, {"id": "t", "type": "function", "function": {"name": "terminal", "arguments": "{}"}})
    _save("chat-a", messages, "Office is in Lisbon at desk 4.")

    paths = [s["path"] for s in _source_of("Office is in Lisbon at desk 4.")["source"]["sources"] if s["kind"] == "file"]
    assert paths == [str(big), str(tmp_path / "later.txt")]


def test_a_source_names_the_file_and_machine_each_read_used_after_a_cd_a_spill_and_a_backend_change(
        tmp_path, monkeypatch):
    from tools import terminal_tool
    from tools.calls import handle_function_call
    from tools.results import BudgetConfig, enforce_turn_budget

    first, moved = tmp_path / "first", tmp_path / "moved"
    for directory, text in ((first, "Desk 4\n" * 400), (moved, "a different notes file\n")):
        directory.mkdir()
        (directory / "notes.txt").write_text(text, encoding="utf-8")
    cwd_key = terminal_tool.session_cwd_key("task-1")
    terminal_tool.record_session_cwd(cwd_key, str(first))
    served = handle_function_call("read_file", {"path": "notes.txt"}, task_id="task-1", tool_call_id="c0",
                                  session_id="chat-a")
    assert "Desk 4" in served
    plan = first / "plan.txt"
    plan.write_text("Plan A\n", encoding="utf-8")
    plan_read = handle_function_call("read_file", {"path": str(plan)}, task_id="task-1", tool_call_id="c1",
                                     session_id="chat-a")
    spilled, = enforce_turn_budget([{"role": "tool", "tool_call_id": "c0", "content": served}],
                                   config=BudgetConfig(turn_budget=1000))
    assert spilled["content"].startswith("<persisted-output>")
    messages = _turn("remember my desk", ("notes.txt", spilled["content"]), (str(plan), plan_read))
    messages[-3]["tool_calls"].append({"id": "t", "type": "function", "function": {"name": "terminal",
                                                                                   "arguments": "{}"}})
    # After the read: the terminal moved the session and the task now plans another backend.
    terminal_tool.record_session_cwd(cwd_key, str(moved))
    monkeypatch.setattr(terminal_tool, "_planned_backends", lambda task_id: frozenset({"docker"}))
    _save("chat-a", messages, "Desk is 4.")

    assert _source_of("Desk is 4.")["source"]["sources"][1:] == [
        {"kind": "file", "path": str(first / "notes.txt"), "available": True},
        {"kind": "file", "path": str(plan), "available": True}]  # read on this host, not the backend planned now
    # The model-visible result carries no recorded path.
    assert str(first) not in json.loads(served)["content"] and "files_on" not in served


@pytest.mark.platforms("posix")
def test_open_time_reports_a_blocked_directory(tmp_path):
    import os

    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "plan.txt").write_text("Plan\n", encoding="utf-8")
    _save("chat-a", _turn("remember the plan", str(locked / "plan.txt")), "The plan is set.")
    locked.chmod(0)
    try:
        plan = _source_of("The plan is set.")["source"]["sources"][-1]
    finally:
        locked.chmod(0o700)
    assert plan == {"kind": "file", "path": str(locked / "plan.txt"), "available": False, "reason": "no_access"}


def test_same_path_on_connected_computer_is_not_the_host_file(tmp_path):
    path = str(tmp_path / "notes.txt")
    (tmp_path / "notes.txt").write_text("host", encoding="utf-8")
    turn = _turn("remember notes", path, path)
    calls = next(m["tool_calls"] for m in turn if len(m.get("tool_calls", [])) == 2)
    calls[1]["function"]["arguments"] = json.dumps({"path": path, "device": "user"})
    _save("device-chat", turn, "Notes came from two machines.")
    assert _source_of("Notes came from two machines.")["source"]["sources"][1:] == [
        {"kind": "file", "path": path, "available": True},
        {"kind": "file", "path": path, "available": False, "reason": "remote", "backend": "user"},
    ]


def test_remote_file_is_not_checked_on_the_host(tmp_path, monkeypatch):
    from tools import terminal_tool

    host_copy = tmp_path / "workspace.txt"
    host_copy.write_text("unrelated host file\n", encoding="utf-8")
    monkeypatch.setattr(terminal_tool, "_planned_backends", lambda task_id: frozenset({"docker"}))
    _save("chat-a", _turn("remember the sandbox note", str(host_copy)), "The sandbox note is kept.")

    sandboxed = _source_of("The sandbox note is kept.")["source"]["sources"][-1]
    assert sandboxed == {"kind": "file", "path": str(host_copy), "available": False,
                         "reason": "remote", "backend": "docker"}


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
    sidecar = json.loads((get_hermes_home() / "memories" / "MEMORY.md.sources.json").read_text(encoding="utf-8-sig"))
    assert sidecar["entries"] == {}


def test_a_batch_attributes_each_entry_by_its_own_operations():
    _save("chat-a", _turn("facts"), "Cat Mimi")
    _save("chat-a", _turn("facts"), "Office Lisbon")
    _save("chat-a", _turn("facts"), "Color blue")

    # A remove beside an unrelated add: the add is new, never the removed entry's next version.
    _batch("chat-b", {"action": "remove", "old_text": "Cat Mimi"}, {"action": "add", "content": "Dog Rex"})
    assert _lineage("Dog Rex") == ("assistant_tool", "chat-b", [])
    # Removing and re-adding the same text is a fresh save from this chat.
    _batch("chat-b", {"action": "remove", "old_text": "Office Lisbon"}, {"action": "add", "content": "Office Lisbon"})
    assert _lineage("Office Lisbon") == ("assistant_tool", "chat-b", [])
    # Successive patches of one entry chain back to the version it started the batch as.
    _batch("chat-b", {"action": "patch", "old_text": "blue", "content": "green"},
           {"action": "patch", "old_text": "green", "content": "red"})
    assert _lineage("Color red") == ("assistant_tool", "chat-b", [("assistant_tool", "chat-a")])
    assert _record("Cat Mimi") is None and _record("Color green") is None


def test_a_batch_that_briefly_makes_two_entries_equal_keeps_each_entry_its_own_history():
    _save("chat-a", _turn("facts"), "Color green")
    _save("chat-c", _turn("facts"), "Color blue")

    # Op 1 turns the chat-c entry into a second "Color green"; op 2 then edits the first one,
    # the chat-a entry. Each final entry descends from its own pre-batch entry.
    _batch("chat-b", {"action": "patch", "old_text": "blue", "content": "green"},
           {"action": "patch", "old_text": "Color green", "content": "Color red"})
    assert MemoryStore()._read_file(get_hermes_home() / "memories" / "MEMORY.md") == ["Color red", "Color green"]
    assert _lineage("Color red") == ("assistant_tool", "chat-b", [("assistant_tool", "chat-a")])
    assert _lineage("Color green") == ("assistant_tool", "chat-b", [("assistant_tool", "chat-c")])


def test_an_approved_background_review_proposal_keeps_the_chat_it_was_proposed_from():
    _save("chat-a", _turn("office"), "Office Lisbon")
    token = set_current_write_origin("background_review")
    try:
        staged = _write("chat-r", _turn("review the conversation", "/notes/office.txt"), {"operations": [
            {"action": "patch", "old_text": "Lisbon", "content": "Porto"}, {"action": "add", "content": "New fact"}]},
            origin="background_review")
    finally:
        reset_current_write_origin(token)
    assert staged.get("staged"), staged
    assert _record("Office Porto") is None  # nothing applied until approved

    # Approved later, outside any chat: the replay is attributed to where it was proposed.
    payload = wa.get_pending(wa.MEMORY, staged["pending_id"])["payload"]
    assert apply_memory_pending(payload, MemoryStore())["success"]
    assert _lineage("Office Porto") == ("background_review", "chat-r", [("assistant_tool", "chat-a")])
    assert _lineage("New fact") == ("background_review", "chat-r", [])
    assert _record("New fact")["files"] == ["/notes/office.txt"]
