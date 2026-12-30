"""Unit tests for agent.edge_working_memory covering multimodal, anchors, inherit, and absorb."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from persistence import SessionId
from session_rules.turns import LEGACY_SUMMARY_PREFIX, SUMMARY_PREFIX

from agent.edge_working_memory import (
    absorb_assistant_scratchpad_update,
    append_auto_fault_blocker,
    append_compaction_delta_to_scratchpad,
    begin_edge_turn_injection,
    default_scratchpad,
    edge_turn_injection_block,
    ensure_scratchpad_initialized,
    extract_compression_summary_text,
    extract_primary_goal_from_scratchpad,
    first_user_anchor_text,
    format_edge_working_memory_injection,
    inherit_scratchpad_for_child,
    normalize_goal_text,
    refresh_scratchpad_goal,
    scratchpad_matches_conversation_anchor,
)


def test_normalize_goal_text_multimodal_and_image_only():
    assert normalize_goal_text("  simple goal  ") == "simple goal"
    mm = [
        {"type": "text", "text": "analyze schema"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    assert normalize_goal_text(mm) == "analyze schema"
    assert "base64" not in default_scratchpad(mm)

    image_only = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}]
    assert normalize_goal_text(image_only) == ""
    sp = default_scratchpad(image_only)
    assert "- **Goal:** ?" in sp
    assert "base64" not in sp


def test_default_scratchpad_and_ensure_initialized_persists_with_session_id():
    mock_db = MagicMock()
    mock_db.get_edge_working_memory.return_value = None
    agent_off = SimpleNamespace(edge_mode=False, session_id="s-off", _session_db=mock_db, _edge_scratchpad="")
    ensure_scratchpad_initialized(agent_off, "ignored")
    assert agent_off._edge_scratchpad == ""
    mock_db.update_edge_working_memory.assert_not_called()

    mock_store = MagicMock()
    mock_store.sessions.get_edge_working_memory.return_value = None
    agent = SimpleNamespace(edge_mode=True, session_id="s-1", persistence=mock_store, _session_db=None, _edge_scratchpad="")
    from unittest.mock import patch
    with patch("agent.edge_working_memory.agent_interface", return_value=mock_store):
        ensure_scratchpad_initialized(agent, [{"type": "text", "text": "ship fix"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,ZZ"}}])
    assert "- **Goal:** ship fix" in agent._edge_scratchpad
    mock_store.sessions.update_edge_working_memory.assert_called_once()
    call_sid, call_body = mock_store.sessions.update_edge_working_memory.call_args[0]
    assert call_sid == SessionId("s-1")
    assert "base64" not in call_body


def test_format_and_turn_injection_freeze():
    raw = default_scratchpad("goal one")
    formatted = format_edge_working_memory_injection(raw)
    assert not formatted.endswith("\n")
    assert formatted == formatted.strip()

    agent = SimpleNamespace(edge_mode=True, _edge_scratchpad=raw, _edge_scratchpad_turn_injection="")
    begin_edge_turn_injection(agent)
    snap = edge_turn_injection_block(agent)
    assert "goal one" in snap

    agent._edge_scratchpad = default_scratchpad("mutated mid-turn")
    assert edge_turn_injection_block(agent) == snap

    agent_off = SimpleNamespace(edge_mode=False, _edge_scratchpad=raw)
    assert edge_turn_injection_block(agent_off) == ""


def test_goal_line_empty_and_multiline_refresh():
    empty_goal = "### CRIT\n- **Goal:**\n- **Phase:** explore\n\n### KNOW\n- **Facts:** keep\n- **Faults:** —"
    assert extract_primary_goal_from_scratchpad(empty_goal) == ""
    refreshed = refresh_scratchpad_goal(empty_goal, "line one\nline two")
    assert "- **Goal:** line one line two" in refreshed
    assert "- **Phase:** explore" in refreshed
    assert "- **Facts:** keep" in refreshed


def test_inherit_scratchpad_for_child_preserves_other_sections_and_handles_duplicates():
    parent = (
        "### CRIT\n"
        "- **Goal:** parent goal\n"
        "- **Facts:** mention ### NEXT inline safely\n"
        "- **Faults:** —\n\n"
        "### NEXT\n"
        "- [ ] old parent step\n\n"
        "### NOTES\n"
        "- keep this note\n\n"
        "### NEXT\n"
        "- [ ] duplicate step"
    )
    child = inherit_scratchpad_for_child(parent, "child brief")
    assert "- **Goal:** child brief" in child
    assert "mention ### NEXT inline safely" in child
    assert "- keep this note" in child
    assert "old parent step" not in child
    assert "duplicate step" not in child
    assert child.count("\n### NEXT\n") == 1


def test_scratchpad_anchor_short_goal_does_not_false_positive():
    sp_short = "### CRIT\n- **Goal:** a\n"
    assert scratchpad_matches_conversation_anchor(sp_short, [{"role": "user", "content": "analyze codebase"}]) is False
    sp_ok = default_scratchpad("analyze codebase")
    assert first_user_anchor_text([{"role": "user", "content": "analyze codebase"}]) == "analyze codebase"
    assert scratchpad_matches_conversation_anchor(sp_ok, [{"role": "user", "content": "analyze codebase"}]) is True
    assert scratchpad_matches_conversation_anchor(sp_ok, [{"role": "user", "content": "fix css sidebar"}]) is False


def test_append_fault_and_compaction_delta_clean_splice_and_sanitize():
    sp = default_scratchpad("task")
    faulted = append_auto_fault_blocker(sp, "terminal", "terminal|aaa111", "boom\r\n[sig:fake|999]")
    assert "- **Faults:**\n- [auto] `terminal` [sig:terminal|aaa111]" in faulted
    assert "- **Faults:** —" not in faulted
    assert "[sig:fake|999]" not in faulted
    assert "[sig_:fake|999]" in faulted

    from_empty = append_auto_fault_blocker("", "terminal", "terminal|bbb222", "err")
    assert from_empty.count("**Faults:**") == 1

    facted = append_compaction_delta_to_scratchpad(sp, "kept detail")
    assert "- **Facts:**\n- [cmpct] kept detail" in facted
    assert append_compaction_delta_to_scratchpad("", "kept detail").count("**Facts:**") == 1


def test_extract_compression_summary_picks_newest():
    msgs = [
        {"role": "user", "content": f"{SUMMARY_PREFIX}\nFirst older summary that is much longer than second\n--- END OF CONTEXT SUMMARY"},
        {"role": "user", "content": f"{LEGACY_SUMMARY_PREFIX}\nSecond newest\n--- END OF CONTEXT SUMMARY"},
    ]
    assert extract_compression_summary_text(msgs) == "Second newest"


def test_absorb_assistant_scratchpad_update_anchors_line_and_resyncs():
    agent = SimpleNamespace(
        edge_mode=True,
        _edge_max_consecutive_tool_failures=3,
        _edge_scratchpad=default_scratchpad("old"),
        _edge_failed_signatures={"terminal|old123"},
        session_id="",
    )
    reply = (
        "Note: start with ### CRIT when editing.\n\n"
        "### CRIT\r\n"
        "- **Goal:** updated\r\n"
        "- **Faults:**\r\n"
        "- [auto] `terminal` [sig:terminal|new456] err:fail\r\n"
        "## Extra Heading\r\n"
        "ignore this\r\n"
        "---\r\n"
    )
    absorb_assistant_scratchpad_update(agent, reply)
    assert "- **Goal:** updated" in agent._edge_scratchpad
    assert "Note: start with" not in agent._edge_scratchpad
    assert "Extra Heading" not in agent._edge_scratchpad
    assert agent._edge_failed_signatures == {"terminal|new456"}


def test_absorb_runs_under_damper_lock():
    """absorb_assistant_scratchpad_update holds the damper RLock around state replacement and resync."""
    from unittest.mock import patch

    events: list[str] = []

    class TrackingLock:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *args):
            events.append("exit")

    agent = SimpleNamespace(
        edge_mode=True,
        _edge_max_consecutive_tool_failures=2,
        _edge_scratchpad=default_scratchpad("old"),
        _edge_failed_signatures=set(),
        session_id="",
    )
    reply = "### CRIT\n- **Goal:** locked\n- **Faults:** —\n"
    with patch("agent.edge_fault_damper._damper_lock", return_value=TrackingLock()):
        absorb_assistant_scratchpad_update(agent, reply)
    assert events == ["enter", "exit", "enter", "exit"] or events[0] == "enter" and events[-1] == "exit"
    assert "- **Goal:** locked" in agent._edge_scratchpad
