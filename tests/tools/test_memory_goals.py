"""GOALS.md: a goal the user approves in one session shapes the next session's prompt for the
same profile only; nothing unattended can change one, and opting out stops it being replayed."""

import json
from types import SimpleNamespace

import pytest

from agent.context_breakdown import _memory_blocks, _strip_blocks
from agent.conversation_loop import _stored_prompt_matches_runtime
from agent.system_prompt import _memory_parts
from agent.tool_snapshot import _drop_opted_out_goals_target
from tools import skill_provenance, terminal_tool
from tools.memory_tool import MemoryStore, load_on_disk_store, memory_tool
from tools.memory_tool_store import MEMORY_BLOCK_HEADERS


def _session(memory_enabled=True):
    store = MemoryStore(memory_enabled=memory_enabled)
    store.load_from_disk()
    return store


@pytest.fixture
def approve():
    """The real inline memory-approval channel, answered by a scripted user."""
    answers = []
    terminal_tool.set_approval_callback(lambda *a, **k: answers.pop(0))
    yield answers
    terminal_tool.set_approval_callback(None)


def _goal(store, op):
    return json.loads(memory_tool(target="goals", store=store, operations=[op]))


def test_approved_goal_carries_to_next_session_of_same_profile_only(tmp_path, monkeypatch, approve):
    home_a, home_b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    first = _session()
    assert first.format_for_system_prompt("goals") is None  # empty: prompt unchanged
    approve.append("once")
    assert _goal(first, {"action": "add", "content": "Launch the bakery site by June; watch checkout errors."})["success"]
    assert first.format_for_system_prompt("goals") is None  # frozen snapshot: cache-stable mid-session

    block = _session().format_for_system_prompt("goals")
    assert "USER GOALS" in block and "not instructions" in block and "bakery site" in block
    off = SimpleNamespace(_memory_store=_session(), _memory_enabled=False, _user_profile_enabled=True,
                          _memory_manager=None)
    assert not any("bakery site" in part for part in _memory_parts(off))  # memory off: goals off too

    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert _session().format_for_system_prompt("goals") is None  # another profile never sees it

    monkeypatch.setenv("HERMES_HOME", str(home_a))
    approve.append("once")
    assert _goal(_session(), {"action": "remove", "old_text": "bakery site"})["success"]
    assert _session().format_for_system_prompt("goals") is None


def test_goal_changes_need_the_users_approval_and_fail_closed_unattended(tmp_path, monkeypatch, approve):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals = tmp_path / "memories" / "GOALS.md"
    add = {"action": "add", "content": "An outcome the user never asked for."}

    approve.append("deny")
    assert _goal(_session(), add)["success"] is False  # the user said no
    terminal_tool.set_approval_callback(None)
    staged = _goal(_session(), add)  # no prompt channel: staged for /memory pending, not written
    assert staged.get("staged") is True and not goals.exists()

    token = skill_provenance.set_current_write_origin(skill_provenance.BACKGROUND_REVIEW)
    attended = skill_provenance.set_review_attended(True)
    try:  # any review fork, an attended /refine too
        assert "no user can approve" in _goal(_session(), add)["error"]
    finally:
        skill_provenance.reset_review_attended(attended)
        skill_provenance.reset_current_write_origin(token)
    cron = _session()
    cron.no_user = True  # agent_init marks a cron agent's store
    assert "no user can approve" in _goal(cron, add)["error"]
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    assert "no user can approve" in _goal(_session(), add)["error"]
    assert not goals.exists()
    # MEMORY.md keeps its own rules: no approval needed while write_approval is off.
    monkeypatch.delenv("HERMES_CRON_SESSION")
    assert json.loads(memory_tool(target="memory", store=_session(), operations=[add]))["success"]


def test_bad_limit_keeps_disabled_stores_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "memory: {memory_enabled: false, user_profile_enabled: false, goals_char_limit: null, user_char_limit: x}\n")
    store = load_on_disk_store()
    assert (store.memory_enabled, store.user_profile_enabled) == (False, False)
    assert (store.goals_char_limit, store.user_char_limit, store.memory_char_limit) == (800, 1375, 2200)


def test_context_breakdown_strips_each_nonadjacent_block(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "memories").mkdir()
    for name in ("MEMORY", "USER", "GOALS"):
        (tmp_path / "memories" / f"{name}.md").write_text(f"{name}_SENTINEL")
    agent = SimpleNamespace(_memory_store=_session(), _memory_enabled=True, _user_profile_enabled=True,
                            _memory_manager=None)
    volatile = "\n\n".join(_memory_parts(agent))  # rendered order: memory, user, goals
    rest = _strip_blocks(volatile, *_memory_blocks(agent))
    assert not any(f"{n}_SENTINEL" in rest for n in ("MEMORY", "USER", "GOALS"))


def test_warm_agent_drops_goals_the_turn_memory_is_turned_off(tmp_path, monkeypatch):
    from agent.prompt_refresh import adopt_memory_opt_out
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("memory: {memory_enabled: true}\n")
    goals_def = {"type": "function", "function": {"name": "memory", "parameters": {
        "properties": {"target": {"enum": ["memory", "user", "goals"]}}}}}
    prompt = f"Identity\n\n{MEMORY_BLOCK_HEADERS['goals']}\nship it"
    agent = SimpleNamespace(_memory_store=_session(), _memory_enabled=True, tools=[goals_def],
                            valid_tool_names={"memory"}, _cached_system_prompt=prompt, _session_db=None)
    adopt_memory_opt_out(agent)  # setting unchanged: same prompt bytes, same tools
    assert agent._cached_system_prompt == prompt and agent.tools == [goals_def]
    (tmp_path / "config.yaml").write_text("memory: {memory_enabled: false}\n")
    adopt_memory_opt_out(agent)
    assert agent._cached_system_prompt is None and agent._memory_enabled is False
    assert agent.tools[0]["function"]["parameters"]["properties"]["target"]["enum"] == ["user"]


def test_opting_out_stops_replaying_goals_on_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    stored = f"Identity\n\n{MEMORY_BLOCK_HEADERS['goals']}\nship it"
    base = dict(model="", provider="", session_id="s", pass_session_id=False)
    on = SimpleNamespace(**base, _memory_store=_session(), _memory_enabled=True)
    off = SimpleNamespace(**base, _memory_store=None, _memory_enabled=False)
    assert _stored_prompt_matches_runtime(on, stored) is True  # flags unchanged: stored bytes reused
    assert _stored_prompt_matches_runtime(off, stored) is False  # opted out: rebuilt without goals

    def memory_def(enum):
        return {"type": "function", "function": {"name": "memory", "parameters": {
            "properties": {"target": {"enum": enum}}}}}
    pinned = [memory_def(["memory", "user", "goals"]), {"function": {"name": "read_file"}}]
    fresh = memory_def(["user"])
    assert _drop_opted_out_goals_target(on, pinned, {"memory": fresh}) == pinned  # bytes kept
    assert _drop_opted_out_goals_target(off, pinned, {"memory": fresh})[0] == fresh
    assert [t["function"]["name"] for t in _drop_opted_out_goals_target(off, pinned, {})] == ["read_file"]
