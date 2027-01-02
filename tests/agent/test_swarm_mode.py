"""Behavioral and TLA+-trace-replay tests for per-session Swarm Mode."""

from __future__ import annotations

from types import SimpleNamespace

from agent.subagents.toolsets import _resolve_child_toolsets
from agent.swarm import (
    SWARM_COORDINATOR_BRIEF,
    bind_turn_swarm_state,
    finish_turn_swarm_state,
    handle_swarm_command,
    load_state,
    record_session_worker_progress,
    set_pending_turn_kind,
    toggle_session,
    update_session_status,
)
from agent.tool_executor import _parse_tool_call
from agent.turn_context import effective_system_prompt
from agent.turn_surface_tools import TurnSurfaceToolsMixin, request_tool_names, request_tools
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from session_rules.swarm_mode import (
    SWARM_STATUS_MAX_CHARS,
    SwarmState,
    apply_status_update,
    begin_turn,
    budget_status,
    complete_turn,
    decide_tool_call,
    mark_work_reviewed,
    pending_review_by_topic,
    reconcile_snapshot,
    record_worker_progress,
    set_budget,
    toggle_swarm,
)


class _DummyHost(TurnSurfaceToolsMixin):
    def __init__(self, store, session_id: str, *, delegate_depth: int = 0) -> None:
        self._session_db = store
        self.persistence = store
        self.session_id = session_id
        self._delegate_depth = delegate_depth
        self.enabled_toolsets = ["terminal", "file", "web", "delegation", "clarify", "todo"]
        self.disabled_toolsets = None
        self.valid_tool_names = {"terminal", "read_file", "web_search", "delegate_task", "clarify", "todo_list"}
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


def test_state_contract_toggle_compaction_and_nudge_bounds() -> None:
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

    # Nudge turn at same compaction_gen does not re-inject brief; if still silent, marks unanswered and never loops.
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
    _s6, out3 = complete_turn(s5, snap3, user_visible_sent=False, interrupted_or_failed=False)
    assert out3.quiet is True
    assert out3.schedule_nudge is False
    assert out3.marked_unanswered is False


def test_midturn_demotion_blocks_status_resurrection_and_nudge() -> None:
    """Replays the TLA+ NoSidebarStatusWhenStandard counterexample."""
    s0 = toggle_swarm(SwarmState(), "swarm").state
    s1, snap = begin_turn(s0, turn_kind="user", compaction_gen=0)
    ok_status = apply_status_update(s1, snap, "  Coordinating   two   workers  ")
    assert ok_status.accepted is True
    assert ok_status.state.sidebar_status == "Coordinating two workers"
    assert len(ok_status.state.sidebar_status) <= SWARM_STATUS_MAX_CHARS

    # User toggles /swarm off while the turn is still running.
    demoted = toggle_swarm(ok_status.state, "standard").state
    assert demoted.sidebar_status is None

    # In-flight turn must not resurrect sidebar status or schedule a nudge.
    rejected = apply_status_update(demoted, snap, "Still working")
    assert rejected.accepted is False
    assert rejected.state.sidebar_status is None

    settled, outcome = complete_turn(demoted, snap, user_visible_sent=False, interrupted_or_failed=False)
    assert outcome.schedule_nudge is False
    assert settled.sidebar_status is None
    assert settled.nudge_pending is False


def test_interrupt_clears_sidebar_status_and_suppresses_nudge() -> None:
    s0 = toggle_swarm(SwarmState(), "swarm").state
    s1, snap = begin_turn(s0, turn_kind="user", compaction_gen=0)
    s2 = apply_status_update(s1, snap, "Running checks").state
    assert s2.sidebar_status == "Running checks"

    s3, outcome = complete_turn(s2, snap, user_visible_sent=False, interrupted_or_failed=True)
    assert outcome.cleared_status is True
    assert outcome.schedule_nudge is False
    assert s3.sidebar_status is None


def test_coordinator_tool_boundary_preserves_worker_capability_ceiling(tmp_path) -> None:
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        sid = "sess_swarm_ceiling"
        seed_session(store, sid, "cli")
        parent = _DummyHost(store, sid)

        # Standard mode: parent has full tools.
        bind_turn_swarm_state(parent)
        std_names = {t["function"]["name"] for t in request_tools(parent, parent.tools)}
        assert "terminal" in std_names and "read_file" in std_names and "delegate_task" in std_names

        # Enable swarm mode on the session.
        toggle_session(store, sid, True, persistence=store)
        snap = bind_turn_swarm_state(parent)
        assert snap is not None and snap.is_swarm

        # Coordinator request surface hides execution tools, keeps coordination tools.
        swarm_names = {t["function"]["name"] for t in request_tools(parent, parent.tools)}
        assert swarm_names == {"delegate_task", "clarify", "todo_list"}
        assert request_tool_names(parent, parent.valid_tool_names) == {"delegate_task", "clarify", "todo_list"}

        # Dispatch gate blocks direct execution tool calls, allows delegate_task.
        blocked_call = _parse_tool_call(parent, _make_tool_call("terminal", '{"command": "ls"}'))
        assert blocked_call.scope_block is not None
        assert "Swarm mode" in blocked_call.scope_block

        allowed_call = _parse_tool_call(parent, _make_tool_call("delegate_task", '{"tasks": []}'))
        assert allowed_call.scope_block is None
        assert decide_tool_call(snap, "terminal").allowed is False

        # Session capability ceiling stays intact: workers still inherit terminal, file, web!
        child_enabled, child_disabled = _resolve_child_toolsets(parent, None, "leaf")
        assert "terminal" in child_enabled
        assert "file" in child_enabled
        assert "web" in child_enabled
        assert "terminal" not in child_disabled

        # System prompt includes the coordinator brief during swarm turns.
        prompt = effective_system_prompt(parent, "Base system prompt.")
        assert SWARM_COORDINATOR_BRIEF in prompt

        # Delegated child agents are immune to parent swarm mode.
        child = _DummyHost(store, sid, delegate_depth=1)
        assert bind_turn_swarm_state(child) is None
        assert "terminal" in {t["function"]["name"] for t in request_tools(child, child.tools)}


def test_persisted_session_roundtrip_and_live_demotion(tmp_path) -> None:
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        sid = "sess_swarm_persist"
        seed_session(store, sid, "cli")
        agent = _DummyHost(store, sid)

        assert load_state(store, sid, persistence=store).role == "standard"
        toggle_session(store, sid, True, persistence=store)
        assert load_state(store, sid, persistence=store).role == "swarm"

        set_pending_turn_kind(agent, "user")
        snap = bind_turn_swarm_state(agent)
        assert snap is not None and snap.is_swarm and snap.turn_kind == "user"

        res = update_session_status(agent, "Delegating API refactor")
        assert res.accepted is True
        assert load_state(store, sid, persistence=store).sidebar_status == "Delegating API refactor"

        # Mid-turn /swarm off clears status and rejects subsequent status updates from the old turn.
        toggle_session(store, sid, False, persistence=store)
        assert load_state(store, sid, persistence=store).sidebar_status is None
        late = update_session_status(agent, "Stale update")
        assert late.accepted is False
        assert load_state(store, sid, persistence=store).sidebar_status is None

        outcome = finish_turn_swarm_state(agent, user_visible_sent=False, interrupted_or_failed=False)
        assert outcome is not None and outcome.schedule_nudge is False


def test_work_item_review_topic_grouping_budget_and_sequence_fence() -> None:
    s0 = set_budget(toggle_swarm(SwarmState(), "swarm").state, 0.50)
    s1 = record_worker_progress(s0, task_id="w1", topic="auth", completed=True, steps=6, cost_usd=0.20, tokens=4000)
    s2 = record_worker_progress(s1, task_id="w2", topic="auth", completed=False, steps=3, cost_usd=0.10, tokens=2000)
    s3 = record_worker_progress(s2, task_id="w3", topic="docs", completed=True, steps=10, cost_usd=0.25, tokens=5000)

    # Done != Read: completed workers land in pending_review grouped by topic.
    pending = pending_review_by_topic(s3)
    assert set(pending.keys()) == {"auth", "docs"}
    assert [it.task_id for it in pending["auth"]] == ["w1"]
    assert [it.task_id for it in pending["docs"]] == ["w3"]

    # Budget derived view reports spend, steps, tokens, and cap exceeded without altering models.
    b = budget_status(s3)
    assert b.spent_usd == 0.55
    assert b.total_steps == 19
    assert b.total_tokens == 11000
    assert b.exceeded is True

    # Sequence-fenced reconciliation ignores older snapshots.
    assert reconcile_snapshot(s3, s1) == s3
    assert reconcile_snapshot(s1, s3) == s3

    # Marking one topic reviewed sets read_at and leaves other topics pending.
    s4 = mark_work_reviewed(s3, topic="auth", read_at=1234.5)
    assert set(pending_review_by_topic(s4).keys()) == {"docs"}
    w1 = next(it for it in s4.work_items if it.task_id == "w1")
    assert w1.review_state == "reviewed" and w1.read_at == 1234.5


def test_swarm_command_review_and_budget_persisted(tmp_path) -> None:
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        sid = "sess_swarm_cmd"
        seed_session(store, sid, "cli")

        assert "enabled" in handle_swarm_command(store, sid, "on", persistence=store)
        assert "$1.50" in handle_swarm_command(store, sid, "budget 1.5", persistence=store)
        record_session_worker_progress(
            store, sid, task_id="t1", topic="api", completed=True, steps=4, cost_usd=0.35, tokens=3000, persistence=store
        )
        status_out = handle_swarm_command(store, sid, "status", persistence=store)
        assert "Pending review: api (1)" in status_out
        assert "$1.50 cap" in status_out

        review_out = handle_swarm_command(store, sid, "review api", persistence=store)
        assert "0 remaining" in review_out
        assert "Pending review" not in handle_swarm_command(store, sid, "status", persistence=store)
        assert "cleared" in handle_swarm_command(store, sid, "budget off", persistence=store)
