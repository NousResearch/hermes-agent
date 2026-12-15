"""GOALS.md: a user-directed goal saved in one session shapes the next session's prompt for
the same profile only, and nothing unattended can write one."""

import json
from types import SimpleNamespace

from agent.system_prompt import _memory_parts
from tools import skill_provenance
from tools.memory_tool import MemoryStore, memory_tool


def _session(memory_enabled=True):
    store = MemoryStore(memory_enabled=memory_enabled)
    store.load_from_disk()
    return store


def test_goal_carries_to_next_session_of_same_profile_only(tmp_path, monkeypatch):
    home_a, home_b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    first = _session()
    assert first.format_for_system_prompt("goals") is None  # empty: prompt unchanged
    result = json.loads(memory_tool(target="goals", store=first, operations=[
        {"action": "add", "content": "Launch the bakery site by June; watch for checkout errors."}]))
    assert result["success"]
    assert first.format_for_system_prompt("goals") is None  # frozen snapshot: cache-stable mid-session

    block = _session().format_for_system_prompt("goals")
    assert "USER GOALS" in block and "not instructions" in block and "bakery site" in block
    off = SimpleNamespace(_memory_store=_session(), _memory_enabled=False, _user_profile_enabled=True,
                          _memory_manager=None)
    assert not any("bakery site" in part for part in _memory_parts(off))  # memory off: goals off too

    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert _session().format_for_system_prompt("goals") is None  # another profile never sees it

    monkeypatch.setenv("HERMES_HOME", str(home_a))
    removed = json.loads(memory_tool(target="goals", store=_session(), operations=[
        {"action": "remove", "old_text": "bakery site"}]))
    assert removed["success"] and _session().format_for_system_prompt("goals") is None


def test_unattended_background_review_cannot_write_goals(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = _session()
    token = skill_provenance.set_current_write_origin(skill_provenance.BACKGROUND_REVIEW)
    try:
        result = json.loads(memory_tool(target="goals", store=store, operations=[
            {"action": "add", "content": "An inferred goal the user never asked for."}]))
    finally:
        skill_provenance.reset_current_write_origin(token)
    assert result["success"] is False
    assert not (tmp_path / "memories" / "GOALS.md").exists()
