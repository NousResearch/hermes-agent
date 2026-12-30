"""Tests for the optional wall-clock run budget (agent.run_budget_seconds / --run-budget).

Covers:

1. Stale-timeout deadline scaling in
   ``run_agent.py:AIAgent._compute_non_stream_stale_timeout``:
   - an active run budget CAPS an implicit stale timeout (default 90s and
     reasoning floors like deepseek's 600s) at ``max(60, remaining * 0.5)``;
   - the cap never RAISES the timeout above what it would otherwise be;
   - explicit user configuration (provider ``stale_timeout_seconds`` or the
     ``HERMES_API_CALL_STALE_TIMEOUT`` env var) always wins untouched;
   - no budget => completely unchanged behavior.

2. One-time-ness of the 80% wrap-up notice injection in
   ``agent.conversation_loop._maybe_inject_run_budget_wrapup``:
   - fires once (latched), not repeatedly;
   - never fires when no budget is set or before the 80% threshold;
   - appended to the newest tool message (cache-safe /steer channel), no
     synthetic user message.

3. Normalization of the config/CLI value
   (``agent.agent_init._normalize_run_budget_seconds``): dormant on
   null/invalid/non-positive input.

4. Blocking terminal commands and process waits leave time for the final turn.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

def _write_config(tmp_path: Path, body: str) -> None:
    (tmp_path / "config.yaml").write_text(body or "{}\n", encoding="utf-8")

def _make_agent(tmp_path, monkeypatch, config_body: str = "", **overrides):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    monkeypatch.delenv("HERMES_STREAM_STALE_TIMEOUT", raising=False)
    monkeypatch.delenv("HERMES_LOCAL_STREAM_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, config_body)

    from run_agent import AIAgent
    kwargs = dict(
        model="gpt-5.5",
        provider="openai",
        api_key="sk-dummy",
        base_url="https://api.openai.com/v1",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        platform="cli",
    )
    kwargs.update(overrides)
    return AIAgent(**kwargs)

# ── normalization ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    (None, None),
    (0, None),
    (-5, None),
    ("abc", None),
    (True, None),   # YAML `true` must not become a 1-second budget
    (False, None),
    (float("nan"), None),
    (900, 900.0),
    ("850", 850.0),
    (0.5, 0.5),
])
def test_normalize_run_budget_seconds(raw, expected):
    from agent.agent_init import _normalize_run_budget_seconds
    assert _normalize_run_budget_seconds(raw) == expected

# ── constructor / config plumbing ─────────────────────────────────────────

def test_config_key_sets_budget(monkeypatch, tmp_path):
    agent = _make_agent(
        tmp_path, monkeypatch,
        config_body="agent:\n  run_budget_seconds: 750\n",
    )
    assert agent.run_budget_seconds == 750.0

def test_constructor_arg_wins_over_config(monkeypatch, tmp_path):
    agent = _make_agent(
        tmp_path, monkeypatch,
        config_body="agent:\n  run_budget_seconds: 750\n",
        run_budget_seconds=900,
    )
    assert agent.run_budget_seconds == 900.0

# ── stale-timeout deadline scaling ─────────────────────────────────────────

def test_no_budget_stale_timeout_unchanged(monkeypatch, tmp_path):
    """Without a run budget the implicit 90s default is untouched."""
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(tmp_path, monkeypatch)
    base, _implicit = agent._resolved_api_call_stale_timeout_base()
    assert agent._compute_non_stream_stale_timeout({"input": "hi"}) == base

def test_active_budget_caps_implicit_reasoning_floor(monkeypatch, tmp_path):
    """deepseek-v4-pro's 600s implicit floor yields to a tighter deadline cap.

    900s budget, 800s elapsed -> remaining 100s -> cap = max(60, 50) = 60s.
    """
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(
        tmp_path, monkeypatch,
        model="deepseek/deepseek-v4-pro",
        run_budget_seconds=900,
    )
    agent._run_budget_started_at = time.time() - 800
    assert agent._compute_non_stream_stale_timeout({"input": "hi"}) == 60.0

def test_active_budget_cap_half_remaining(monkeypatch, tmp_path):
    """Cap is remaining * 0.5 when that exceeds the 60s floor."""
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(
        tmp_path, monkeypatch,
        model="deepseek/deepseek-v4-pro",
        run_budget_seconds=900,
    )
    agent._run_budget_started_at = time.time() - 100  # remaining ~800 -> cap ~400
    timeout = agent._compute_non_stream_stale_timeout({"input": "hi"})
    assert 395.0 <= timeout <= 400.0

def test_active_budget_never_raises_timeout(monkeypatch, tmp_path):
    """The deadline cap NEVER loosens an already-tighter implicit timeout.

    90s default with lots of remaining budget (cap would be ~445s) -> stays 90s.
    """
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(tmp_path, monkeypatch, run_budget_seconds=900)
    base, _implicit = agent._resolved_api_call_stale_timeout_base()
    agent._run_budget_started_at = time.time() - 10
    assert agent._compute_non_stream_stale_timeout({"input": "hi"}) == base

def test_explicit_provider_config_wins_over_budget_cap(monkeypatch, tmp_path):
    """Explicit stale_timeout_seconds is never capped by the run budget."""
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: 1800.0)
    agent = _make_agent(tmp_path, monkeypatch, run_budget_seconds=900)
    agent._run_budget_started_at = time.time() - 800
    assert agent._compute_non_stream_stale_timeout({"input": "hi"}) == 1800.0

def test_explicit_env_var_wins_over_budget_cap(monkeypatch, tmp_path):
    """HERMES_API_CALL_STALE_TIMEOUT is explicit config — never capped."""
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(tmp_path, monkeypatch, run_budget_seconds=900)
    monkeypatch.setenv("HERMES_API_CALL_STALE_TIMEOUT", "1200")
    agent._run_budget_started_at = time.time() - 800
    assert agent._compute_non_stream_stale_timeout({"input": "hi"}) == 1200.0

def test_budget_without_started_clock_is_inert(monkeypatch, tmp_path):
    """A configured budget with no running turn clock changes nothing."""
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(
        tmp_path, monkeypatch,
        model="deepseek/deepseek-v4-pro",
        run_budget_seconds=900,
    )
    agent._run_budget_started_at = None
    base, _implicit = agent._resolved_api_call_stale_timeout_base()
    assert agent._compute_non_stream_stale_timeout({"input": "hi"}) == base


@pytest.mark.parametrize(
    "config_body,env_value,expected",
    [
        ("", None, 60.0),
        ("providers:\n  openai:\n    stale_timeout_seconds: 1200\n", None, 1200.0),
        ("", "900", 900.0),
    ],
)
def test_cloud_stream_budget_preserves_explicit_deadlines(
    monkeypatch, tmp_path, config_body, env_value, expected
):
    """Both stream owners cap implicit patience without changing explicit precedence."""
    from agent import chat_completion_helpers as helpers

    agent = _make_agent(
        tmp_path,
        monkeypatch,
        config_body,
        model="deepseek/deepseek-v4-pro",
        run_budget_seconds=900,
    )
    if env_value is not None:
        monkeypatch.setenv("HERMES_STREAM_STALE_TIMEOUT", env_value)
    monkeypatch.setattr(helpers.time, "time", lambda: 1000.0)
    agent._run_budget_started_at = 1000.0 - 800
    payload = {"model": agent.model, "messages": [{"role": "user", "content": "hi"}]}
    call = helpers._StreamingCall(agent, payload, None)
    call._resolve_stale_timeout()
    assert call._stream_stale_timeout == expected


def test_local_stream_patience_is_independent_of_run_budget(monkeypatch, tmp_path):
    """A short remaining run budget does not shorten local model prefill grace."""
    from agent import chat_completion_helpers as helpers

    agent = _make_agent(
        tmp_path,
        monkeypatch,
        base_url="http://127.0.0.1:11434/v1",
        run_budget_seconds=900,
    )
    call = helpers._StreamingCall(agent, {"model": agent.model}, None)
    call._resolve_stale_timeout()
    without_clock = call._stream_stale_timeout
    agent._run_budget_started_at = time.time() - 800
    call._resolve_stale_timeout()
    assert call._stream_stale_timeout == without_clock == 900.0


# A call starts before the 80% wrap-up notice. Waiting for its whole tool
# timeout would strand the agent inside the call until the harness kills it.
@pytest.mark.parametrize(("budget", "elapsed", "requested", "approval_delay", "expected"), [
    (100, 75, 60, 0, 20),
    (100, 75, None, 0, 20),
    (100, 75, 3, 0, 3),
    (10, 4, 60, 0, 5),
    (100, 75, 60, 8, 12),
    (100, 75, 60, 20, None),
    (100, 94.5, 60, 0, None),
    (100, 95, 60, 0, None),
    (None, 75, 60, 0, 60),
    (100, None, 60, 0, 60),
])
def test_foreground_command_leaves_time_to_finish(
    monkeypatch, tmp_path, budget, elapsed, requested, approval_delay, expected,
):
    from unittest.mock import Mock
    from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call
    from tools import terminal_tool

    agent = _make_agent(tmp_path, monkeypatch, run_budget_seconds=budget, enabled_toolsets=["terminal"])
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    agent._run_budget_started_at = None if elapsed is None else time.time() - elapsed
    monkeypatch.setenv("TERMINAL_TIMEOUT", "180")
    env = Mock(host_cwd=None, cwd=str(tmp_path))
    env.execute.return_value = {"output": "partial", "returncode": 124, "hermes_timed_out": True}
    monkeypatch.setattr(terminal_tool, "_acquire_env", lambda *_: env)
    if approval_delay:
        def approve(*args, **kwargs):
            monkeypatch.setattr(time, "time", lambda: 1000.0 + approval_delay)
            return terminal_tool._ApprovalVerdict(approved_run=True)

        monkeypatch.setattr(terminal_tool, "_run_approval_guards", approve)

    args = {"command": "echo partial"}
    if requested is not None:
        args["timeout"] = requested
    call = _mock_tool_call("terminal", json.dumps(args))
    messages = []
    agent._execute_tool_calls_sequential(_mock_assistant_msg(tool_calls=[call]), messages, "budget-test")

    if expected is None:
        env.execute.assert_not_called()
        assert "run budget" in messages[-1]["content"].lower()
    else:
        assert env.execute.call_args.kwargs["timeout"] == expected
        content = messages[-1]["content"]
        assert "partial" in content
        if expected < (requested or 180):
            assert "run budget" in content
            assert "Raise timeout" not in content
        else:
            assert "run budget" not in content.lower()


@pytest.mark.parametrize(("elapsed", "requested", "expected"), [
    (75, None, 20),
    (75, 50, 20),
    (75, 3, 3),
    (96, None, 0),
    (105, 60, 0),
])
def test_process_wait_returns_partial_output_within_run_budget(
    monkeypatch, tmp_path, elapsed, requested, expected,
):
    from types import SimpleNamespace
    from terminal_backends import process_registry as pr
    from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call
    from tools import process_registry_wait_policy

    agent = _make_agent(tmp_path, monkeypatch, run_budget_seconds=100, enabled_toolsets=["terminal"])
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    agent._run_budget_started_at = time.time() - elapsed
    monkeypatch.setenv("TERMINAL_TIMEOUT", "60")
    session = pr.ProcessSession(id="proc_budget", command="build", task_id="budget-test", output_buffer="partial")
    monkeypatch.setitem(pr.process_registry._running, session.id, session)
    monkeypatch.setattr(process_registry_wait_policy, "_state", {})
    # Advance only the registry's clock, so a broken cap never stalls the suite.
    waited = 0.0

    def advance(timeout):
        nonlocal waited
        waited += timeout

    monkeypatch.setattr(pr, "time", SimpleNamespace(monotonic=lambda: waited, time=time.time))
    monkeypatch.setattr(session._completion_event, "wait", advance)
    args = {"action": "wait", "session_id": session.id}
    if requested is not None:
        args["timeout"] = requested
    call = _mock_tool_call("process_manage", json.dumps(args))
    messages = []
    agent._execute_tool_calls_concurrent(_mock_assistant_msg(tool_calls=[call]), messages, "budget-test")

    assert waited == expected
    assert "partial" in messages[-1]["content"]
    assert "process_running" in messages[-1]["content"]
    if expected < (requested or 60):
        assert "run budget" in messages[-1]["content"]
    assert not session.exited


@pytest.mark.parametrize("budget", [3.2, None])
@pytest.mark.parametrize("mode", ["foreground", "wait"])
def test_real_local_blocking_controls(monkeypatch, tmp_path, budget, mode):
    """Same real command with and without a cutoff. A wait must not kill it."""
    from types import SimpleNamespace
    from agent.tool_executor_deadline import with_run_budget
    from terminal_backends.process_registry import ProcessRegistry
    from tools.context import tool_wait_deadline
    from tools.terminal_tool import terminal_tool, _evict_environment_for_task

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("TERMINAL_TIMEOUT", "10")
    task = f"budget-{tmp_path.name}"
    command = "echo started; sleep 5; echo finished"
    registry = ProcessRegistry()
    session = registry.spawn_local(command, cwd=str(tmp_path), task_id=task) if mode == "wait" else None

    @with_run_budget
    def invoke(agent):
        if session:
            return registry.wait(session.id, timeout=8)
        return json.loads(terminal_tool(command, timeout=8, task_id=task, workdir=str(tmp_path)))

    try:
        before = tool_wait_deadline.get()
        result = invoke(SimpleNamespace(run_budget_seconds=budget, _run_budget_started_at=time.time()))
        assert tool_wait_deadline.get() == before
        assert "started" in result["output"], result
        assert ("finished" in result["output"]) == (budget is None)
        assert ("run budget" in json.dumps(result)) == (budget is not None)
        if session:
            assert result["status"] == ("timeout" if budget else "exited")
            if budget:
                assert result["process_running"] and not session.exited
                assert "finished" in registry.wait(session.id, timeout=8)["output"]
        else:
            assert result["exit_code"] == (124 if budget else 0)
    finally:
        if session and not session.exited:
            registry.kill_process(session.id)
        _evict_environment_for_task(task)


# ── wrap-up injection one-time-ness ────────────────────────────────────────

class _StubAgent:
    def __init__(self, budget=None, started=None):
        self.run_budget_seconds = budget
        self._run_budget_started_at = started
        self._run_budget_wrapup_injected = False

def _tool_messages():
    return [
        {"role": "user", "content": "do the task"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "result one"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t2"}]},
        {"role": "tool", "tool_call_id": "t2", "content": "result two"},
    ]

def test_wrapup_not_injected_when_unset():
    from agent.conversation_loop import _maybe_inject_run_budget_wrapup
    agent = _StubAgent(budget=None, started=time.time() - 10_000)
    messages = _tool_messages()
    assert _maybe_inject_run_budget_wrapup(agent, messages) is False
    assert messages == _tool_messages()

def test_wrapup_not_injected_before_threshold():
    from agent.conversation_loop import _maybe_inject_run_budget_wrapup
    agent = _StubAgent(budget=900, started=time.time() - 100)  # 11% elapsed
    messages = _tool_messages()
    assert _maybe_inject_run_budget_wrapup(agent, messages) is False
    assert agent._run_budget_wrapup_injected is False

def test_wrapup_injected_once_after_threshold():
    from agent.conversation_loop import (
        RUN_BUDGET_WRAPUP_NOTICE,
        _maybe_inject_run_budget_wrapup,
    )
    agent = _StubAgent(budget=900, started=time.time() - 800)  # 89% elapsed
    messages = _tool_messages()
    assert _maybe_inject_run_budget_wrapup(agent, messages) is True
    assert agent._run_budget_wrapup_injected is True
    # Appended to the NEWEST tool message; earlier messages untouched.
    assert RUN_BUDGET_WRAPUP_NOTICE in messages[-1]["content"]
    assert messages[-1]["content"].startswith("result two")
    assert messages[2]["content"] == "result one"
    # No synthetic user message was inserted.
    assert [m["role"] for m in messages] == [
        "user", "assistant", "tool", "assistant", "tool",
    ]

    # Second call: latched, no re-injection.
    snapshot = [dict(m) for m in messages]
    assert _maybe_inject_run_budget_wrapup(agent, messages) is False
    assert messages == snapshot
    assert messages[-1]["content"].count(RUN_BUDGET_WRAPUP_NOTICE) == 1

def test_wrapup_retries_when_no_tool_message_yet():
    """First iteration (no tool results) can't inject; the latch stays open
    so the next iteration with a tool result delivers the notice."""
    from agent.conversation_loop import (
        RUN_BUDGET_WRAPUP_NOTICE,
        _maybe_inject_run_budget_wrapup,
    )
    agent = _StubAgent(budget=900, started=time.time() - 800)
    messages = [{"role": "user", "content": "do the task"}]
    assert _maybe_inject_run_budget_wrapup(agent, messages) is False
    assert agent._run_budget_wrapup_injected is False

    messages += [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "result"},
    ]
    assert _maybe_inject_run_budget_wrapup(agent, messages) is True
    assert RUN_BUDGET_WRAPUP_NOTICE in messages[-1]["content"]

def test_wrapup_not_injected_without_turn_clock():
    from agent.conversation_loop import _maybe_inject_run_budget_wrapup
    agent = _StubAgent(budget=900, started=None)
    messages = _tool_messages()
    assert _maybe_inject_run_budget_wrapup(agent, messages) is False

def test_wrapup_skips_already_persisted_tool_row():
    """An already-flushed tool row is append-only; mutating it would diverge the
    replayed transcript from the live wire bytes and break the prompt cache (same
    contract as _maybe_inject_iteration_budget_warning)."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.conversation_loop import _maybe_inject_run_budget_wrapup

    agent = _StubAgent(budget=900, started=time.time() - 800)
    messages = _tool_messages()
    messages[-1][_DB_PERSISTED_MARKER] = True
    snapshot = [dict(m) for m in messages]

    assert _maybe_inject_run_budget_wrapup(agent, messages) is False
    assert agent._run_budget_wrapup_injected is False
    assert messages == snapshot

def test_wrapup_multimodal_tool_content():
    """Content-blocks tool results get a text block appended, not clobbered."""
    from agent.conversation_loop import (
        RUN_BUDGET_WRAPUP_NOTICE,
        _maybe_inject_run_budget_wrapup,
    )
    agent = _StubAgent(budget=900, started=time.time() - 800)
    messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1",
         "content": [{"type": "text", "text": "block"}]},
    ]
    assert _maybe_inject_run_budget_wrapup(agent, messages) is True
    blocks = messages[-1]["content"]
    assert blocks[0] == {"type": "text", "text": "block"}
    assert blocks[-1] == {"type": "text", "text": RUN_BUDGET_WRAPUP_NOTICE}

# ── pre-flush wiring (the notice must reach durable bytes) ─────────────────

def test_wrapup_lands_in_the_persisted_row_via_pre_flush_hook(monkeypatch, tmp_path):
    """The wrap-up notice must be injected BEFORE the tool row is flushed, or it
    never reaches SQLite: prepare_iteration's own call always runs on an
    already-persisted row (the previous iteration's flush already ran)."""
    from agent.tool_executor import _flush_session_db_after_tool_progress
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import transcript_rows
    from agent.conversation_loop import RUN_BUDGET_WRAPUP_NOTICE

    session_db = open_persistence(profile_scope(home=tmp_path))
    try:
        agent = _make_agent(tmp_path, monkeypatch, persistence=session_db, run_budget_seconds=900)
        agent._run_budget_started_at = time.time() - 800  # 89% elapsed
        messages = _tool_messages()

        assert _flush_session_db_after_tool_progress(agent, messages, stage="checkpoint")

        persisted = transcript_rows(session_db, agent.session_id)
        assert any(RUN_BUDGET_WRAPUP_NOTICE in str(row["content"]) for row in persisted)
        assert agent._run_budget_wrapup_injected is True
    finally:
        session_db.close()

# ── turn clock stamping ────────────────────────────────────────────────────

def test_gemini_long_decode_scales_implicit_stale_timeout_by_hops(monkeypatch, tmp_path):
    """One non-streaming stale timer spans every unary long-decode hop: an xhigh budget (262,144 tokens,
    8 hops of 32,768) gets 8x the 600s gemini-4 floor, not 600s for the whole answer. Explicit config
    still wins untouched, and a request without a long-decode budget is unchanged."""
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(tmp_path, monkeypatch, model="gemini-4-argon", provider="gemini", api_key="AQ.dummy",
                        base_url="https://generativelanguage.googleapis.com/v1beta")
    payload = {"messages": [{"role": "user", "content": "hi"}], "model": "gemini-4-argon"}
    assert agent._compute_non_stream_stale_timeout(payload) == 600.0
    long_decode = {**payload, "extra_body": {"max_output_tokens": 262_144}}
    assert agent._compute_non_stream_stale_timeout(long_decode) == 600.0 * 8
    monkeypatch.setenv("HERMES_API_CALL_STALE_TIMEOUT", "120")
    assert agent._compute_non_stream_stale_timeout(long_decode) == 120.0
