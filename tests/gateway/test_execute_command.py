"""Gateway /execute (also the canonical local slash.exec owner's handler, gateway/session_commands.py).

Drives the REAL GatewayRunner._handle_execute_command through the REAL delegate_task background rail
(child build/run stubbed at the spawn seam, as tests/gateway/test_review_command.py does): the planner
chat proposes, accepts, and the executor's completion comes back to the SAME session.
"""

import contextlib
import json
import time
from unittest.mock import MagicMock

import pytest

from agent.subagents import background as ad
from gateway.config import Platform
from gateway.session import SessionSource
from terminal_backends.process_registry import process_registry

SESSION_KEY = "agent:main:local:dm:planner"
PLAN = "# Greeting\n\n1. Add greet() to app.py\n2. Test greet() returns 'hi'\n"
EXECUTORS = {"delegation": {"executors": {"fast": {
    "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "model": "exec-model", "api_key": "k"}}}}


@pytest.fixture(autouse=True)
def _clean_state():
    ad._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()
    yield
    deadline = time.monotonic() + 2.0
    while ad.active_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    ad._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()


def _agent(session_id):
    agent = MagicMock()
    agent._delegate_depth = 0
    agent.session_id = session_id
    agent.provider, agent.model = "custom", "planner-model"
    agent._interrupt_requested = False
    agent._active_children = []
    agent._active_children_lock = None
    return agent


def _runner(cached):
    import threading

    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._agent_cache = {SESSION_KEY: cached} if cached is not None else {}
    runner._agent_cache_lock = threading.Lock()
    runner._session_key_for_source = lambda source: SESSION_KEY
    return runner


class _Event:
    source = SessionSource(platform=Platform.LOCAL, chat_id="planner")

    def __init__(self, args):
        self._args = args

    def get_command_args(self):
        return self._args


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    plan = tmp_path / "ws" / ".hermes" / "plans" / "2026-12-16_120000-greet.md"
    plan.parent.mkdir(parents=True)
    plan.write_text(PLAN, encoding="utf-8")
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: EXECUTORS)
    monkeypatch.setattr("hermes_cli.init_command._resolve_session_cwd", lambda key: str(tmp_path / "ws"))
    return plan


@pytest.mark.asyncio
async def test_accepted_plan_runs_on_the_named_executor_and_returns_to_this_chat(workspace, monkeypatch):
    from agent.subagents import spawn
    built = {}
    child = MagicMock()
    child._delegate_role = "leaf"
    monkeypatch.setattr(spawn, "_build_child_agent", lambda **kw: built.update(kw) or child)
    claims = {"requirements": [{"id": "R1", "status": "done"}, {"id": "R2", "status": "done"}]}
    monkeypatch.setattr(spawn, "_run_single_child", lambda *a, **k: {
        "task_index": 0, "status": "completed", "summary": json.dumps(claims), "api_calls": 1,
        "duration_seconds": 0.1, "model": "exec-model", "exit_reason": "completed"})
    runner = _runner(_agent("planner-sess"))

    proposal = await runner._handle_execute_command(_Event("greet --with fast"))
    assert "Nothing has started" in proposal and "This chat stays on custom/planner-model" in proposal
    started = await runner._handle_execute_command(_Event("accept"))
    assert "Executor 'fast' (custom/exec-model at http://127.0.0.1:9/v1) started" in started

    assert (built["model"], built["override_base_url"]) == ("exec-model", "http://127.0.0.1:9/v1")
    deadline, evt = time.monotonic() + 5.0, None
    while evt is None and time.monotonic() < deadline:
        with contextlib.suppress(Exception):
            evt = process_registry.completion_queue.get(timeout=0.2)
    # Same conversation: the executor's completion is routed to the planner chat's own session key.
    assert evt is not None and evt["type"] == "async_delegation" and evt["session_key"] == SESSION_KEY
    status = await runner._handle_execute_command(_Event("status"))
    assert "State: finished" in status and status.count(" done, no evidence ") == 2


@pytest.mark.asyncio
async def test_evicted_chat_agent_still_hands_off_from_the_session(workspace, monkeypatch):
    """An idle chat whose cached agent was released (idle TTL, /moa) is not a new chat."""
    import gateway.session_cold_review as cold

    async def history(runner, source):
        return "planner-sess", [{"role": "user", "content": "plan it"}]

    @contextlib.contextmanager
    def parent(runner, source, key, session_id):
        yield _agent(session_id)

    monkeypatch.setattr(cold, "cold_review_history", history)
    monkeypatch.setattr(cold, "cold_review_parent", parent)
    out = await _runner(None)._handle_execute_command(_Event("greet --with fast"))
    assert "Proposed: run 2026-12-16_120000-greet.md on executor 'fast'" in out
