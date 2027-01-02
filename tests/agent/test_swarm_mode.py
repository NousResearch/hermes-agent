"""Behavioral and TLA+-trace-replay tests for per-session Swarm Mode."""

from __future__ import annotations

from types import SimpleNamespace

from agent.subagents.toolsets import _resolve_child_toolsets
from agent.swarm import (
    SWARM_COORDINATOR_BRIEF,
    SWARM_TURN_REMINDER,
    active_turn_snapshot,
    bind_turn_swarm_state,
    finish_turn_swarm_state,
    handle_swarm_command,
    load_state,
    set_pending_turn_kind,
    settle_conversation_turn,
    swarm_user_context_note,
    toggle_session,
)
from agent.tool_executor import _parse_tool_call
from agent.turn_context import effective_system_prompt
from agent.turn_surface_tools import TurnSurfaceToolsMixin, request_tool_names, request_tools
from persistence_assembly import open_persistence, profile_scope
from session_rules.swarm_mode import (
    SwarmState,
    begin_turn,
    complete_turn,
    decide_tool_call,
    reconcile_snapshot,
    toggle_swarm,
)
from tests.fixtures.storage_seed import seed_session


class _DummyHost(TurnSurfaceToolsMixin):
    def __init__(self, store, session_id: str, *, delegate_depth: int = 0) -> None:
        self._session_db = store
        self.persistence = store
        self.session_id = session_id
        self._delegate_depth = delegate_depth
        self.enabled_toolsets = ["terminal", "file", "web", "delegation", "clarify", "todo", "cronjob"]
        self.disabled_toolsets = None
        self.valid_tool_names = {
            "terminal",
            "read_file",
            "web_search",
            "delegate_task",
            "clarify",
            "todo_list",
            "tool_search",
            "tool_describe",
            "tool_call",
            "cronjob_manage",
        }
        self.ephemeral_system_prompt = ""
        self.context_compressor = SimpleNamespace(compression_count=0)
        self.tools = [
            {"type": "function", "function": {"name": name}}
            for name in sorted(self.valid_tool_names)
        ]


def _make_tool_call(name: str, arguments: str = "{}") -> SimpleNamespace:
    return SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_state_contract_toggle_compaction_nudge_and_sequence_fence() -> None:
    s0 = SwarmState()
    t1 = toggle_swarm(s0, "swarm")
    assert t1.changed and t1.state.role == "swarm" and t1.state.role_epoch == 1

    # First user turn injects brief at compaction_gen=0.
    s1, snap1 = begin_turn(t1.state, turn_kind="user", compaction_gen=0)
    assert snap1.is_swarm and snap1.brief_injected is True
    assert s1.brief_gen == 0

    # Silent user turn schedules exactly one recovery nudge.
    s2, out1 = complete_turn(s1, snap1, user_visible_sent=False, interrupted_or_failed=False)
    assert out1.schedule_nudge is True
    assert out1.marked_unanswered is False
    assert s2.nudge_pending is True

    # Nudge turn at same compaction_gen does not re-inject brief; if still silent, marks unanswered.
    s3, snap2 = begin_turn(s2, turn_kind="nudge", compaction_gen=0)
    assert snap2.brief_injected is False
    s4, out2 = complete_turn(s3, snap2, user_visible_sent=False, interrupted_or_failed=False)
    assert out2.schedule_nudge is False
    assert out2.marked_unanswered is True
    assert s4.nudge_pending is False
    assert s4.unanswered is True

    # Worker wake with no user-visible output settles quietly with no nudge.
    s5, snap3 = begin_turn(s4, turn_kind="worker_wake", compaction_gen=1)
    assert snap3.brief_injected is True  # compaction_gen advanced 0 -> 1
    s6, out3 = complete_turn(s5, snap3, user_visible_sent=False, interrupted_or_failed=False)
    assert out3.quiet is True
    assert out3.schedule_nudge is False
    assert out3.marked_unanswered is False

    # Sequence-fenced reconciliation ignores older snapshots.
    assert reconcile_snapshot(s6, s1) == s6
    assert reconcile_snapshot(s1, s6) == s6


def test_midturn_demotion_and_interrupt_suppress_nudge() -> None:
    s0 = toggle_swarm(SwarmState(), "swarm").state
    s1, snap = begin_turn(s0, turn_kind="user", compaction_gen=0)

    # Mid-turn demotion suppresses nudge on completion.
    demoted = toggle_swarm(s1, "standard").state
    settled, outcome = complete_turn(demoted, snap, user_visible_sent=False, interrupted_or_failed=False)
    assert outcome.schedule_nudge is False
    assert settled.nudge_pending is False

    # Interrupted turn also suppresses nudge.
    _, err_outcome = complete_turn(s1, snap, user_visible_sent=False, interrupted_or_failed=True)
    assert err_outcome.schedule_nudge is False


def test_dispatch_gate_preserves_prompt_cache_forks_bridges_and_worker_ceiling(tmp_path) -> None:
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        sid = "sess_swarm_ceiling"
        seed_session(store, sid, "cli")
        parent = _DummyHost(store, sid)

        # Capture standard prompt and tool defs for byte-stability comparison.
        bind_turn_swarm_state(parent)
        std_prompt = effective_system_prompt(parent, "Base system prompt.")
        std_tools = request_tools(parent, parent.tools)
        std_names = request_tool_names(parent, parent.valid_tool_names)

        # Enable swarm mode on the session.
        res, saved = toggle_session(store, sid, True, persistence=store)
        assert res.changed and saved is True

        snap = bind_turn_swarm_state(parent)
        assert snap is not None and snap.is_swarm and snap.brief_injected is True

        # Prompt cache & fork stability: system prompt and tool schema list stay byte-identical!
        assert effective_system_prompt(parent, "Base system prompt.") == std_prompt
        assert request_tools(parent, parent.tools) == std_tools
        assert request_tool_names(parent, parent.valid_tool_names) == std_names

        # Coordinator brief is injected into current-turn user context (then compact reminder).
        assert swarm_user_context_note(parent) == SWARM_COORDINATOR_BRIEF
        finish_turn_swarm_state(parent, user_visible_sent=True, interrupted_or_failed=False)
        snap2 = bind_turn_swarm_state(parent)
        assert snap2 is not None and snap2.brief_injected is False
        assert swarm_user_context_note(parent) == SWARM_TURN_REMINDER

        # Dispatch gate blocks direct execution tools, allows coordination & discovery bridges.
        blocked_call = _parse_tool_call(parent, _make_tool_call("terminal", '{"command": "ls"}'))
        assert blocked_call.scope_block is not None and "Swarm mode" in blocked_call.scope_block

        assert _parse_tool_call(parent, _make_tool_call("delegate_task", '{"tasks": []}')).scope_block is None
        assert _parse_tool_call(parent, _make_tool_call("tool_search", '{"queries": ["cron"]}')).scope_block is None
        assert _parse_tool_call(parent, _make_tool_call("tool_describe", '{"names": ["cronjob_manage"]}')).scope_block is None
        assert decide_tool_call(snap2, "terminal").allowed is False

        # Deferred tool_call wrapper unwraps before the gate: allowlisted passes, execution blocks.
        unwrapped_ok = _parse_tool_call(
            parent, _make_tool_call("tool_call", '{"calls": [{"name": "todo_list", "arguments": {}}]}')
        )
        assert unwrapped_ok.scope_block is None
        unwrapped_blocked = _parse_tool_call(
            parent, _make_tool_call("tool_call", '{"calls": [{"name": "terminal", "arguments": {}}]}')
        )
        assert unwrapped_blocked.scope_block is not None

        # Session capability ceiling stays intact: workers still inherit terminal, file, web!
        child_enabled, child_disabled = _resolve_child_toolsets(parent, None, "leaf")
        assert "terminal" in child_enabled and "file" in child_enabled and "web" in child_enabled
        assert "terminal" not in child_disabled

        # Delegated child agents are immune to parent swarm mode.
        child = _DummyHost(store, sid, delegate_depth=1)
        assert bind_turn_swarm_state(child) is None
        assert _parse_tool_call(child, _make_tool_call("terminal", '{"command": "ls"}')).scope_block is None


def test_shared_turn_settlement_and_command_validation(tmp_path) -> None:
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        # Draft chat (no persisted session row yet) must report failure, not false success.
        draft_out = handle_swarm_command(store, "missing_draft_session", "on", persistence=store)
        assert "Could not save" in draft_out

        sid = "sess_swarm_settle"
        seed_session(store, sid, "cli")
        agent = _DummyHost(store, sid)

        # Disabled delegate_task prevents enabling Swarm mode.
        agent.valid_tool_names = {"terminal", "read_file"}
        assert "delegate_task is disabled" in handle_swarm_command(
            store, sid, "on", persistence=store, agent=agent
        )
        assert load_state(store, sid, persistence=store).role == "standard"

        # Enable succeeds when delegate_task is available.
        agent.valid_tool_names.add("delegate_task")
        assert "enabled" in handle_swarm_command(store, sid, "on", persistence=store, agent=agent)
        assert "ON" in handle_swarm_command(store, sid, "status", persistence=store)

        # Quiet worker wake sets swarm_quiet=True and clears snapshot.
        set_pending_turn_kind(agent, "worker_wake")
        bind_turn_swarm_state(agent)
        wake_result = {"final_response": "NO_REPLY"}
        settle_conversation_turn(agent, wake_result)
        assert wake_result["swarm_quiet"] is True
        assert wake_result["swarm_schedule_nudge"] is False
        assert active_turn_snapshot(agent) is None

        # Exception / None result still clears snapshot without scheduling a nudge.
        set_pending_turn_kind(agent, "user")
        bind_turn_swarm_state(agent)
        err_outcome = settle_conversation_turn(agent, None)
        assert err_outcome is not None and err_outcome.schedule_nudge is False
        assert active_turn_snapshot(agent) is None


def test_standard_turn_skips_worker_sidecar_write_and_key_registered() -> None:
    """Regression for P1: standard turns never write sidecars; swarm_mode is in SIDECAR_KEYS."""
    from persistence.workers.vocabulary import SIDECAR_KEYS

    assert "swarm_mode" in SIDECAR_KEYS
    writes: list[str] = []

    class _WriteSpyDB:
        def get_session_model_config_value(self, sid: str, key: str):
            return None

        def update_conversation_model_config_value(self, sid: str, key: str, fn):
            writes.append(f"{sid}:{key}")
            return fn(None)

    agent = SimpleNamespace(
        _session_db=_WriteSpyDB(),
        persistence=None,
        session_id="sess_worker_std",
        _delegate_depth=0,
        context_compressor=SimpleNamespace(compression_count=0),
    )
    snap = bind_turn_swarm_state(agent, user_message="hello", display_kind=None)
    assert snap is not None and not snap.is_swarm
    assert writes == []  # zero owner writes on standard turns!

    # Display-kind derivation works across every surface without requiring tui_gateway hints.
    wake_snap = bind_turn_swarm_state(agent, user_message="worker done", display_kind="process_complete")
    assert wake_snap is not None and wake_snap.turn_kind == "worker_wake"
