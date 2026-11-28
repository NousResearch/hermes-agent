"""Live states of the kanban worker message cap (``kanban.max_worker_messages``).

One card run can stay inside its iteration budget and still grow its conversation to
hundreds of messages; those runs burned 92.3M cached tokens across three cards on
2026-11-26. The cap halts the loop before the next provider call and parks the card
``blocked``/``needs_input`` with a handoff note. These tests pin every legal state:

1. a non-kanban session above the cap is untouched;
2. a worker strictly below the cap keeps running and completes normally;
3. a worker at the cap halts before the next API call, writes the comment and
   ``.kanban-state.md`` note, blocks with ``block_kind='needs_input'``, and is never
   retried or goal-continued;
4. a worker that already handed the card off on the capping message keeps that terminal
   transition (complete/review/block are not overwritten with needs_input);
5. ``0``/negative/``null``/off config disables the cap.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import kanban_message_cap as cap_mod
from agent import spend_pause
from agent.kanban_turn_recovery import should_recover_turn
from agent.turn_finalizer import finalize_turn
from agent.turn_iteration_prep import begin_iteration
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


# ---- fixtures and helpers -------------------------------------------------------------------


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


@pytest.fixture(autouse=True)
def _isolated_worker_env(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_MAX_MESSAGES", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)


def _messages(count: int) -> list[dict]:
    """Alternating assistant/tool rows ending on a tool result (except count <= 2)."""
    rows: list[dict] = [{"role": "user", "content": "work kanban task t_cap"}]
    if count % 2 == 0:
        rows.append({"role": "assistant", "content": "working"})
    while len(rows) + 2 <= count:
        call_id = f"c{len(rows)}"
        rows.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": call_id, "function": {"name": "terminal", "arguments": "{}"}}],
        })
        rows.append({"role": "tool", "tool_call_id": call_id, "name": "terminal", "content": "ok"})
    while len(rows) < count:
        rows.append({"role": "assistant", "content": "step"})
    return rows[:count]


def _running_card(conn, workspace: Path) -> tuple[str, int]:
    task_id = kb.create_task(
        conn, title="capped worker", assignee="implementer",
        workspace_kind="dir", workspace_path=str(workspace),
    )
    assert kb.claim_task(conn, task_id, claimer=kb._claimer_id()) is not None
    return task_id, kb._current_run_id(conn, task_id)


def _worker_context(conn, task_id: str, run_id: int, workspace: Path) -> dict:
    task = kb.get_task(conn, task_id)
    return {
        "task_id": task_id, "run_id": run_id, "db": str(kb.kanban_db_path(board="default")),
        "claim_lock": task.claim_lock, "workspace": str(workspace),
        "skills": [], "context": "", "goal_mode": False, "goal_text": "", "goal_max_turns": None,
    }


def _cap_result(count: int) -> dict:
    return {
        "final_response": None,
        "messages": _messages(count),
        "api_calls": 1,
        "completed": False,
        "turn_exit_reason": cap_mod.KANBAN_MESSAGE_CAP_EXIT_REASON,
        "failed": False,
        "partial": False,
        "interrupted": False,
    }


class _FakeWorkerAgent:
    """``_run_task_turns``'s only required surface: a session id and run_conversation."""

    session_id = "sess-cap"

    def __init__(self, result: dict):
        self._result = result
        self.calls = 0

    def run_conversation(self, prompt, conversation_history=None, turn_author=None):
        self.calls += 1
        return self._result


def _loop_agent() -> SimpleNamespace:
    """The attributes ``begin_iteration`` reads before the spend gate."""
    consumed: list[int] = []
    budget = SimpleNamespace(
        consume=lambda: consumed.append(1) or True, used=0, max_total=500, remaining=500,
    )
    agent = SimpleNamespace(
        _drain_pending_redirect=lambda: None,
        _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None),
        _interrupt_requested=False,
        _touch_activity=lambda message: None,
        _budget_grace_call=False,
        iteration_budget=budget,
        quiet_mode=True,
        _safe_print=lambda *a, **k: None,
        _api_call_count=0,
        _consumed=consumed,
    )
    return agent


@pytest.fixture
def loop_stub(monkeypatch):
    """``begin_iteration`` lazily imports two conversation-loop helpers; stub the module so the
    test never boots the real loop (which activates the install's dependency payload)."""
    import sys
    from types import ModuleType

    import logging

    loop = ModuleType("agent.conversation_loop")
    loop.logger = logging.getLogger("agent.conversation_loop")
    loop._apply_active_turn_redirect = lambda *args: None
    loop._review_input_budget_exhausted = lambda agent: False
    monkeypatch.setitem(sys.modules, "agent.conversation_loop", loop)
    return loop


def _begin(agent, messages, api_call_count=0):
    return begin_iteration(
        agent, messages=messages, conversation_history=[], original_user_message="work",
        api_call_count=api_call_count, interrupted=False, _turn_exit_reason="unknown",
    )


@pytest.fixture(autouse=True)
def _allow_spend(monkeypatch):
    monkeypatch.setattr(
        spend_pause, "authorize_spend",
        lambda agent: spend_pause.SpendPauseDecision(True),
    )


# ---- state 1: every non-worker surface is unaffected ----------------------------------------


def test_non_kanban_session_above_the_cap_is_untouched(monkeypatch, loop_stub):
    monkeypatch.setenv("HERMES_KANBAN_MAX_MESSAGES", "3")
    agent = _loop_agent()

    verdict = _begin(agent, _messages(200), api_call_count=10)

    assert verdict.action == "fallthrough"
    assert verdict.api_call_count == 11
    assert agent._consumed == [1]


def test_delegated_child_of_a_worker_is_not_capped(monkeypatch, loop_stub):
    """A delegate child inherits HERMES_KANBAN_TASK but owns no card; it keeps its own budget."""
    from agent.delegation_context import delegated_child_context

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_cap")
    monkeypatch.setenv("HERMES_KANBAN_MAX_MESSAGES", "3")
    agent = _loop_agent()

    with delegated_child_context("child-session"):
        verdict = _begin(agent, _messages(50), api_call_count=0)

    assert verdict.action == "fallthrough"


# ---- state 2 + 3a: below the cap runs, at the cap halts before the call ---------------------


def test_worker_below_the_cap_runs_the_iteration(monkeypatch, loop_stub):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_cap")
    monkeypatch.setenv("HERMES_KANBAN_MAX_MESSAGES", "5")
    agent = _loop_agent()

    verdict = _begin(agent, _messages(4), api_call_count=2)

    assert verdict.action == "fallthrough"
    assert verdict.api_call_count == 3


def test_worker_at_the_cap_halts_before_the_next_api_call(monkeypatch, loop_stub):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_cap")
    monkeypatch.setenv("HERMES_KANBAN_MAX_MESSAGES", "4")
    agent = _loop_agent()

    verdict = _begin(agent, _messages(4), api_call_count=3)

    assert verdict.action == "break"
    assert verdict._turn_exit_reason == cap_mod.KANBAN_MESSAGE_CAP_EXIT_REASON
    # No billable call and no budget consume: the cap is checked before either moves.
    assert verdict.api_call_count == 3
    assert agent._consumed == []
    assert (agent._kanban_message_cap_hit, agent._kanban_message_cap, agent._kanban_message_cap_count) == (True, 4, 4)


def test_default_cap_is_150(monkeypatch, tmp_path, loop_stub):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert cap_mod.configured_max_worker_messages() == 150
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_cap")

    assert _begin(_loop_agent(), _messages(149)).action == "fallthrough"
    assert _begin(_loop_agent(), _messages(150)).action == "break"


# ---- state 3b/3c/3d: handoff note, blocked needs_input, no retry, no goal loop --------------


def test_worker_at_cap_is_parked_with_handoff_and_no_retry(board, tmp_path, monkeypatch):
    from gateway import session_kanban

    monkeypatch.setattr(
        "agent.skill_commands.build_preloaded_skills_prompt",
        lambda skills, task_id=None: ("", [], []),
    )
    recovery_calls: list[int] = []
    monkeypatch.setattr(
        "agent.kanban_turn_recovery.recover_failed_kanban_turns",
        lambda *a, **k: recovery_calls.append(1),
    )
    monkeypatch.setattr(
        "hermes_cli.goals.run_kanban_goal_loop",
        lambda *a, **k: pytest.fail("a message-cap halt must not continue the goal loop"),
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task_id, run_id = _running_card(board, workspace)
    context = _worker_context(board, task_id, run_id, workspace)
    context["goal_mode"] = True  # proves the early return wins even in goal mode
    # Default cap (150) and no env override: a fixture worker that ran to 150 messages.
    agent = _FakeWorkerAgent(_cap_result(150))

    result = session_kanban._run_task_turns(agent, {"text": "work kanban task"}, [], context)

    assert result["turn_exit_reason"] == cap_mod.KANBAN_MESSAGE_CAP_EXIT_REASON
    task = kb.get_task(board, task_id)
    assert (task.status, task.block_kind, task.current_run_id) == ("blocked", "needs_input", None)

    comments = kb.list_comments(board, task_id)
    assert len(comments) == 1
    assert comments[0].author == "kanban:message-cap"
    assert "150 messages at halt" in comments[0].body
    assert "tool `terminal`" in comments[0].body
    assert "block_kind needs_input" in comments[0].body

    state = (workspace / ".kanban-state.md").read_text(encoding="utf-8")
    assert "message cap: 150 messages at halt" in state
    assert "paused:" in state

    # Recovery was never granted and the goal loop never ran.
    assert recovery_calls == []

    # The run row is closed as blocked, not left running or failed.
    run = board.execute("SELECT outcome, ended_at FROM task_runs WHERE id = ?", (run_id,)).fetchone()
    assert (run["outcome"], run["ended_at"] is not None) == ("blocked", True)


def test_goal_loop_turn_that_hits_cap_stops_and_parks(board, tmp_path, monkeypatch):
    """A cap hit INSIDE the goal loop must stop it, not be judged and nudged into more turns."""
    from gateway import session_kanban

    monkeypatch.setattr(
        "agent.skill_commands.build_preloaded_skills_prompt",
        lambda skills, task_id=None: ("", [], []),
    )
    monkeypatch.setattr(session_kanban, "_stored_conversation", lambda agent: [])
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task_id, run_id = _running_card(board, workspace)
    context = _worker_context(board, task_id, run_id, workspace)
    context["goal_mode"] = True

    class _GoalAgent(_FakeWorkerAgent):
        def __init__(self):
            super().__init__({})
            self.prompts: list[str] = []
            self._results = [
                {
                    "final_response": "still working", "messages": _messages(3), "api_calls": 2,
                    "completed": True, "turn_exit_reason": "text_response(stop)",
                    "failed": False, "partial": False, "interrupted": False,
                },
                _cap_result(150),
            ]

        def run_conversation(self, prompt, conversation_history=None, turn_author=None):
            self.prompts.append(prompt)
            return self._results.pop(0)

    captured: dict = {}

    def _fake_goal_loop(*, run_turn, **kwargs):
        captured["result"] = run_turn("continue")
        return {"outcome": "stopped", "turns_used": 1, "reason": "worker failed"}

    monkeypatch.setattr("hermes_cli.goals.run_kanban_goal_loop", _fake_goal_loop)
    agent = _GoalAgent()

    session_kanban._run_task_turns(agent, {"text": "work kanban task"}, [], context)

    assert captured["result"]["failed"] is True
    assert agent.prompts == ["work kanban task", "continue"]  # no nudge after the capped turn
    task = kb.get_task(board, task_id)
    assert (task.status, task.block_kind) == ("blocked", "needs_input")
    assert "150 messages at halt" in kb.list_comments(board, task_id)[0].body


def test_cap_blocks_with_a_smaller_configured_cap(board, tmp_path, monkeypatch):
    from gateway import session_kanban

    monkeypatch.setattr(
        "agent.skill_commands.build_preloaded_skills_prompt",
        lambda skills, task_id=None: ("", [], []),
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task_id, run_id = _running_card(board, workspace)
    context = _worker_context(board, task_id, run_id, workspace)
    monkeypatch.setattr(cap_mod, "load_config", lambda: {"kanban": {"max_worker_messages": 3}})
    # No env override: the config value is the live reader.
    agent = _FakeWorkerAgent(_cap_result(3))

    session_kanban._run_task_turns(agent, {"text": "work kanban task"}, [], context)

    task = kb.get_task(board, task_id)
    assert (task.status, task.block_kind) == ("blocked", "needs_input")
    assert "3 messages at halt" in kb.list_comments(board, task_id)[0].body


def test_worker_below_cap_completes_normally(board, tmp_path, monkeypatch):
    from gateway import session_kanban

    monkeypatch.setattr(
        "agent.skill_commands.build_preloaded_skills_prompt",
        lambda skills, task_id=None: ("", [], []),
    )
    monkeypatch.setenv("HERMES_KANBAN_MAX_MESSAGES", "10")
    recovery_calls: list[int] = []
    monkeypatch.setattr(
        "agent.kanban_turn_recovery.recover_failed_kanban_turns",
        lambda *a, **k: recovery_calls.append(1),
    )

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task_id, run_id = _running_card(board, workspace)
    context = _worker_context(board, task_id, run_id, workspace)

    class _CompletingAgent(_FakeWorkerAgent):
        def run_conversation(self, prompt, conversation_history=None, turn_author=None):
            task = kb.get_task(board, task_id)
            assert kb.complete_task(
                board, task_id, result="done below the cap", expected_run_id=task.current_run_id,
            ) is True
            return {
                "final_response": "done", "messages": _messages(9), "api_calls": 4,
                "completed": True, "turn_exit_reason": "text_response(stop)",
                "failed": False, "partial": False, "interrupted": False,
            }

    session_kanban._run_task_turns(_CompletingAgent({}), {"text": "work kanban task"}, [], context)

    task = kb.get_task(board, task_id)
    assert task.status == "done"
    assert kb.list_comments(board, task_id) == []
    assert not (workspace / ".kanban-state.md").exists()
    assert recovery_calls == [1]  # the normal in-place recovery hook still runs


# ---- state 4: a terminal transition on the capping message is preserved ---------------------


@pytest.mark.parametrize("terminal", ["done", "review", "blocked"])
def test_terminal_transition_on_the_cap_message_is_preserved(board, tmp_path, monkeypatch, terminal):
    from gateway import session_kanban

    monkeypatch.setattr(
        "agent.skill_commands.build_preloaded_skills_prompt",
        lambda skills, task_id=None: ("", [], []),
    )
    monkeypatch.setenv("HERMES_KANBAN_MAX_MESSAGES", "4")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task_id, run_id = _running_card(board, workspace)
    context = _worker_context(board, task_id, run_id, workspace)

    if terminal == "done":
        assert kb.complete_task(board, task_id, result="done", expected_run_id=run_id) is True
    elif terminal == "review":
        assert kb.request_review(board, task_id, summary="ready", expected_run_id=run_id) is True
    else:
        assert kb.block_task(board, task_id, reason="human needed", kind="needs_input",
                             expected_run_id=run_id) is True

    agent = _FakeWorkerAgent(_cap_result(4))
    session_kanban._run_task_turns(agent, {"text": "work kanban task"}, [], context)

    task = kb.get_task(board, task_id)
    assert task.status == terminal
    # The cap handler wrote no pause note over the worker's own handoff.
    assert [c for c in kb.list_comments(board, task_id) if c.author == "kanban:message-cap"] == []
    assert not (workspace / ".kanban-state.md").exists()


# ---- state 5: disabled cap ------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["0", "-5", "false", "off", "no", None])
def test_configured_cap_disables_on_zero_negative_null_or_off(monkeypatch, raw):
    monkeypatch.setattr(cap_mod, "load_config", lambda: {"kanban": {"max_worker_messages": raw}})
    assert cap_mod.configured_max_worker_messages() == 0


def test_env_overrides_config(monkeypatch):
    monkeypatch.setattr(cap_mod, "load_config", lambda: {"kanban": {"max_worker_messages": 150}})
    monkeypatch.setenv("HERMES_KANBAN_MAX_MESSAGES", "7")
    assert cap_mod.configured_max_worker_messages() == 7


def test_cap_is_read_from_the_real_config_loader(tmp_path, monkeypatch):
    """The DEFAULT_CONFIG key is wired through the loader every surface uses, not just a stub."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert cap_mod.configured_max_worker_messages() == 150

    (home / "config.yaml").write_text("kanban:\n  max_worker_messages: 42\n", encoding="utf-8")

    assert cap_mod.configured_max_worker_messages() == 42


def test_invalid_value_keeps_the_default_and_logs(monkeypatch, caplog):
    monkeypatch.setattr(cap_mod, "load_config", lambda: {"kanban": {"max_worker_messages": "many"}})
    assert cap_mod.configured_max_worker_messages() == 150
    assert "Invalid kanban.max_worker_messages" in caplog.text


def test_zero_cap_leaves_a_long_worker_conversation_running(monkeypatch, loop_stub):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_cap")
    monkeypatch.setenv("HERMES_KANBAN_MAX_MESSAGES", "0")
    agent = _loop_agent()

    verdict = _begin(agent, _messages(500), api_call_count=0)

    assert verdict.action == "fallthrough"


# ---- recovery and finalizer contracts ------------------------------------------------------


def test_recovery_refuses_a_cap_halt_even_if_it_looked_failed():
    result = {
        "turn_exit_reason": cap_mod.KANBAN_MESSAGE_CAP_EXIT_REASON,
        "failed": True, "failure_retryable": True, "failure_reason": "timeout",
        "interrupted": False,
    }
    assert should_recover_turn(result, attempt=0, task_id="t_cap") is False


class _StubBudget:
    used = 1
    max_total = 90
    remaining = 89


class _StubCompressor:
    last_prompt_tokens = 0


class _StubFinalizeAgent:
    """Minimal agent surface ``finalize_turn`` reads from."""

    def __init__(self):
        self.max_iterations = 90
        self.iteration_budget = _StubBudget()
        self.context_compressor = _StubCompressor()
        self.model = "stub/model"
        self.provider = "stub"
        self.base_url = "http://stub"
        self.session_id = "sess-1"
        self.quiet_mode = True
        self.platform = "cli"
        self._interrupt_requested = False
        self._interrupt_message = None
        self._tool_guardrail_halt_decision = None
        self._response_was_previewed = False
        self._skill_nudge_interval = 0
        self._iters_since_skill = 0
        for attr in (
            "session_input_tokens", "session_output_tokens", "session_cache_read_tokens",
            "session_cache_write_tokens", "session_reasoning_tokens", "session_prompt_tokens",
            "session_completion_tokens", "session_total_tokens", "session_estimated_cost_usd",
        ):
            setattr(self, attr, 0)
        self.session_cost_status = "ok"
        self.session_cost_source = "stub"
        self.persisted_messages = None
        self._current_streamed_assistant_text = None

    def _save_trajectory(self, *a, **k):
        pass

    def _cleanup_task_resources(self, *a, **k):
        pass

    def _drop_trailing_empty_response_scaffolding(self, messages):
        pass

    def _persist_session(self, messages, conversation_history):
        self.persisted_messages = [dict(m) for m in messages]

    def _emit_status(self, *a, **k):
        pass

    def _safe_print(self, *a, **k):
        pass

    def _file_mutation_verifier_enabled(self):
        return False

    def _turn_completion_explainer_enabled(self):
        return False

    def _drain_pending_steer(self):
        return None

    def clear_interrupt(self):
        pass

    def _sync_external_memory_for_turn(self, **k):
        pass


def test_finalizer_keeps_the_cap_exit_reason_on_a_tool_tail(loop_stub):
    """The silent-stop rewrite (pending_tool_result) must not hide a cap halt from the owner."""
    agent = _StubFinalizeAgent()
    messages = _messages(3)
    assert messages[-1]["role"] == "tool"

    result = finalize_turn(
        agent, final_response=None, api_call_count=1, interrupted=False, failed=False,
        messages=messages, conversation_history=None, effective_task_id="task-1",
        turn_id="turn-1", user_message="work", original_user_message="work",
        _should_review_memory=False,
        _turn_exit_reason=cap_mod.KANBAN_MESSAGE_CAP_EXIT_REASON,
    )

    assert result["turn_exit_reason"] == cap_mod.KANBAN_MESSAGE_CAP_EXIT_REASON
    assert result["failed"] is False
