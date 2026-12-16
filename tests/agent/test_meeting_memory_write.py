"""WORK-043: the main model's built-in ``memory`` tool cannot carry meeting content into MEMORY.md/USER.md.

MEMORY.md and USER.md are injected into every later session, so a write from a meeting-tagged session needs a
human's yes on that exact write (the existing inline write-approval prompt). With nobody to ask, nothing is
written or staged and the result points the user at editing the memory files themselves. Deletions and
ordinary sessions are untouched. Real profile store, real meeting tag, real MemoryStore on disk.
"""

import json
from types import SimpleNamespace

import pytest

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from agent.meeting_recall import mark_meeting
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tools import terminal_tool
from tools.memory_tool import MemoryStore, get_memory_dir

SECRET = "tier two pricing rises forty percent on Friday"


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    prompts = []
    terminal_tool.set_approval_callback(None)
    with open_persistence(profile_scope()) as store:
        for sid in ("s_meet", "s_plain"):
            seed_session(store, sid, "cli")
        mark_meeting(store, "s_meet", meeting_id="m1", workspace="session")
        mem = MemoryStore()
        mem.load_from_disk()
        mem.add("memory", "the user prefers terse replies")

        def call(session_id, args):
            agent = SimpleNamespace(session_id=session_id, persistence=store, _session_db=None,
                                    _memory_store=mem, _memory_manager=None)
            ctx = InlineToolContext(effective_task_id="t", tool_call_id="c")
            return json.loads(INLINE_TOOL_EXECUTORS["memory"](agent, args, ctx))

        def on_disk():
            path = get_memory_dir() / "MEMORY.md"
            return path.read_text(encoding="utf-8") if path.exists() else ""

        def answer(choice):
            terminal_tool.set_approval_callback(lambda *a, **k: prompts.append(a) or choice)

        yield SimpleNamespace(call=call, on_disk=on_disk, answer=answer, prompts=prompts, home=home)
    terminal_tool.set_approval_callback(None)


def _add(text):
    return {"target": "memory", "operations": [{"action": "add", "content": text}]}


def test_meeting_session_write_needs_a_human_yes_and_never_stages(world):
    # Nobody to ask: refused, nothing written or staged, the user is told how to save it themselves.
    out = world.call("s_meet", _add(SECRET))
    assert out["success"] is False and "MEMORY.md" in out["error"], out
    assert SECRET not in world.on_disk()
    assert not (world.home / "pending" / "memory").exists() or not any((world.home / "pending" / "memory").iterdir())

    # A human denies the inline prompt: still nothing.
    world.answer("deny")
    assert world.call("s_meet", _add(SECRET))["success"] is False
    assert SECRET not in world.on_disk() and world.prompts

    # A human approves that exact write: it lands (patch carries new content, so it asks too).
    world.answer("once")
    assert world.call("s_meet", _add(SECRET))["success"] is True
    assert SECRET in world.on_disk()
    asked = len(world.prompts)
    assert world.call("s_meet", {"target": "memory", "operations": [
        {"action": "patch", "old_text": "forty", "content": "fifty"}]})["success"] is True
    assert len(world.prompts) == asked + 1


def test_deletions_and_ordinary_sessions_are_unchanged(world):
    # Deleting from shared memory carries no meeting content out: no prompt, applies.
    out = world.call("s_meet", {"target": "memory", "operations": [{"action": "remove", "old_text": "terse"}]})
    assert out["success"] is True and "terse" not in world.on_disk()
    # Normal chat: writes freely, nobody is asked.
    assert world.call("s_plain", _add("the user lives in Lisbon"))["success"] is True
    assert "Lisbon" in world.on_disk() and world.prompts == []
