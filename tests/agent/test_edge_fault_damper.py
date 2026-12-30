"""Unit tests for agent.edge_fault_damper covering cap=0, authoritative resync, and retry after removal."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.edge_fault_damper import (
    clear_edge_failed_signature,
    edge_fault_damper_enabled,
    edge_precheck_tool_repeat,
    edge_record_tool_result_for_damper,
    edge_tool_signature,
    resync_edge_failed_signatures,
)
from agent.edge_working_memory import (
    absorb_assistant_scratchpad_update,
    default_scratchpad,
    ensure_scratchpad_initialized,
)


def test_edge_fault_damper_enabled():
    assert edge_fault_damper_enabled(SimpleNamespace(edge_mode=False, _edge_max_consecutive_tool_failures=3)) is False
    assert edge_fault_damper_enabled(SimpleNamespace(edge_mode=True, _edge_max_consecutive_tool_failures=0)) is False
    assert edge_fault_damper_enabled(SimpleNamespace(edge_mode=True, _edge_max_consecutive_tool_failures=2)) is True


def test_cap_zero_clears_prepopulated_and_is_noop():
    agent = SimpleNamespace(
        edge_mode=True,
        _edge_max_consecutive_tool_failures=0,
        _edge_consecutive_tool_failures=0,
        _edge_failed_signatures={"terminal|stale123"},
        _edge_scratchpad=default_scratchpad("goal"),
        _interrupt_requested=False,
        session_id="",
    )
    resync_edge_failed_signatures(agent)
    assert agent._edge_failed_signatures == set()
    assert edge_precheck_tool_repeat(agent, "terminal", {"cmd": "ls"}) is None
    with patch("agent.display._detect_tool_failure", return_value=(True, "boom")):
        edge_record_tool_result_for_damper(agent, "terminal", {"cmd": "ls"}, "boom")
    assert agent._edge_failed_signatures == set()
    assert agent._interrupt_requested is False
    assert "[sig:" not in agent._edge_scratchpad


def test_edge_tool_signature_stability():
    assert edge_tool_signature("Terminal", {"b": 2, "a": 1}) == edge_tool_signature("terminal", {"a": 1, "b": 2})


def test_resync_authoritative_and_clear_preserves_siblings():
    sig_drop = "terminal|aaaa1111"
    sig_keep = "read_file|bbbb2222"
    agent = SimpleNamespace(
        edge_mode=True,
        _edge_max_consecutive_tool_failures=3,
        _edge_failed_signatures={sig_drop, sig_keep, "stale|9999"},
        _edge_scratchpad=(
            "### CRIT\n- **Goal:** test\n- **Faults:**\n"
            f"- [auto] `terminal` [sig:{sig_drop}] err:one\n"
            f"- [auto] `read_file` [sig:{sig_keep}] err:two\n"
        ),
        session_id="",
    )
    resync_edge_failed_signatures(agent)
    assert agent._edge_failed_signatures == {sig_drop, sig_keep}

    clear_edge_failed_signature(agent, sig_drop)
    assert agent._edge_failed_signatures == {sig_keep}
    assert "- **Faults:**" in agent._edge_scratchpad
    assert f"[sig:{sig_drop}]" not in agent._edge_scratchpad
    assert f"[sig:{sig_keep}]" in agent._edge_scratchpad


def test_complete_damper_cycle_marker_removal_and_resume():
    saved: dict[str, str] = {}

    class FakeSessions:
        def get_edge_working_memory(self, sid):
            return saved.get(str(sid))

        def update_edge_working_memory(self, sid, text):
            saved[str(sid)] = text

    store = SimpleNamespace(sessions=FakeSessions())
    agent = SimpleNamespace(
        edge_mode=True,
        _edge_max_consecutive_tool_failures=3,
        _edge_consecutive_tool_failures=0,
        _edge_failed_signatures=set(),
        _edge_scratchpad=default_scratchpad("fix build"),
        _interrupt_requested=False,
        session_id="sess-damper",
        persistence=store,
        _session_db=store,
    )
    args = {"command": "make test"}
    sig = edge_tool_signature("terminal", args)

    with patch("agent.display._detect_tool_failure", return_value=(True, "boom")):
        edge_record_tool_result_for_damper(agent, "terminal", args, "error output")
    assert sig in agent._edge_failed_signatures
    assert f"[sig:{sig}]" in agent._edge_scratchpad

    blocked = edge_precheck_tool_repeat(agent, "terminal", args)
    assert blocked is not None
    assert f"[sig:{sig}]" in blocked
    assert "**Faults:**" in blocked

    # Model removes marker via assistant echo -> retry must be unblocked on same agent.
    absorb_assistant_scratchpad_update(
        agent,
        "### CRIT\n- **Goal:** fix build\n- **Phase:** execute\n\n### KNOW\n- **Facts:** —\n- **Faults:** —\n",
    )
    assert agent._edge_failed_signatures == set()
    assert edge_precheck_tool_repeat(agent, "terminal", args) is None

    with patch("agent.display._detect_tool_failure", return_value=(False, "")):
        edge_record_tool_result_for_damper(agent, "terminal", args, "ok")
    assert agent._edge_consecutive_tool_failures == 0

    resumed = SimpleNamespace(
        edge_mode=True,
        _edge_max_consecutive_tool_failures=3,
        _edge_failed_signatures=set(),
        _edge_scratchpad="",
        session_id="sess-damper",
        persistence=store,
        _session_db=store,
    )
    ensure_scratchpad_initialized(resumed, "fix build")
    assert resumed._edge_failed_signatures == set()


def test_interrupt_on_failure_cap():
    agent = SimpleNamespace(
        edge_mode=True,
        _edge_max_consecutive_tool_failures=2,
        _edge_consecutive_tool_failures=0,
        _edge_failed_signatures=set(),
        _edge_scratchpad=default_scratchpad("goal"),
        _interrupt_requested=False,
        session_id="",
    )
    with patch("agent.display._detect_tool_failure", return_value=(True, "fail")):
        edge_record_tool_result_for_damper(agent, "terminal", {"cmd": "1"}, "err1")
        assert agent._interrupt_requested is False
        edge_record_tool_result_for_damper(agent, "terminal", {"cmd": "2"}, "err2")
        assert agent._interrupt_requested is True


def test_damper_lock_fallback_is_reentrant_for_immutable_double():
    """Immutable/__slots__ doubles must not self-deadlock inside nested resync calls."""

    class SlottedAgent:
        __slots__ = (
            "_edge_consecutive_tool_failures",
            "_edge_failed_signatures",
            "_edge_max_consecutive_tool_failures",
            "_edge_scratchpad",
            "_interrupt_requested",
            "edge_mode",
            "session_id",
        )

        def __init__(self):
            self.edge_mode = True
            self._edge_max_consecutive_tool_failures = 3
            self._edge_consecutive_tool_failures = 0
            self._edge_failed_signatures = set()
            self._edge_scratchpad = default_scratchpad("goal")
            self._interrupt_requested = False
            self.session_id = ""

    agent = SlottedAgent()
    args = {"cmd": "boom"}
    sig = edge_tool_signature("terminal", args)
    with patch("agent.display._detect_tool_failure", return_value=(True, "err")):
        edge_record_tool_result_for_damper(agent, "terminal", args, "err")
    assert sig in agent._edge_failed_signatures
    clear_edge_failed_signature(agent, sig)
    assert agent._edge_failed_signatures == set()
