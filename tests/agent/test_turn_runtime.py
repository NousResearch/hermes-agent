"""Tests for pluggable whole-turn runtime providers (agent.turn_runtime)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import conversation_loop, turn_runtime
from agent.turn_runtime import TurnRuntimeContext, TurnRuntimeProvider, TurnRuntimeResult
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


class _FakeRuntime(TurnRuntimeProvider):
    def __init__(self, name: str = "fake_acp", *, available: bool = True, fn=None) -> None:
        self._name = name
        self._available = available
        self._fn = fn
        self.seen: list[TurnRuntimeContext] = []

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return self._available

    def run_turn(self, ctx: TurnRuntimeContext) -> TurnRuntimeResult:
        self.seen.append(ctx)
        if self._fn is not None:
            return self._fn(ctx)
        ctx.emit_delta("hel")
        ctx.emit_delta("lo")
        ctx.emit_tool_progress("tool.started", "read", "README.md", {"path": "README.md"})
        return TurnRuntimeResult(response="hello")


def _fake_agent_and_state(*, delegate_home=None):
    deltas: list[str] = []
    progress: list[tuple] = []
    steers = ["follow-up"]
    agent = SimpleNamespace(
        api_mode="chat_completions",
        session_cwd="/tmp/repo",
        session_id="sess-1",
        _profile_name="expert",
        _delegate_profile_home=delegate_home if delegate_home is not None else Path("/profiles/expert"),
        is_subagent=True,
        _interrupt_requested=False,
        _fire_stream_delta=deltas.append,
        tool_progress_callback=lambda *a, **kw: progress.append((a, kw)),
        _drain_pending_steer=lambda: steers.pop(0) if steers else None,
    )
    state = SimpleNamespace(
        original_user_message="review this diff",
        effective_task_id="task-1",
        final_response="",
        failed=False,
        interrupted=False,
        _turn_exit_reason="",
    )
    return agent, state, deltas, progress


@pytest.fixture(autouse=True)
def _reset_registry():
    turn_runtime._reset_for_tests()
    yield
    turn_runtime._reset_for_tests()


def test_real_config_yaml_and_turn_without_loop_integration(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "model:\n  turn_runtime: Fake_ACP\n  turn_runtimes:\n    Fake_ACP:\n      timeout: 60\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    manager = PluginManager(scope_key=str(home))
    ctx = PluginContext(PluginManifest(name="probe", source="user"), manager)
    provider = _FakeRuntime("fake_acp")
    handle = ctx.register_turn_runtime_provider(provider)
    assert handle is not None
    finalized: list[tuple] = []
    monkeypatch.setattr(conversation_loop, "_finalize_from_state", lambda a, s: finalized.append((a, s)) or {"final_response": s.final_response})

    try:
        agent, state, deltas, progress = _fake_agent_and_state(delegate_home="/profiles/expert")
        res = conversation_loop._turn_without_loop(agent, state, "")
        assert res == {"final_response": "hello"}
        assert len(finalized) == 1
        assert state.failed is False
        assert state.interrupted is False
        assert state._turn_exit_reason == "text_response(fake_acp)"
        assert deltas == ["hel", "lo"]
        assert len(progress) == 1
        seen = provider.seen[0]
        assert seen.cwd == "/tmp/repo"
        assert seen.profile_name == "expert"
        assert seen.is_subagent is True
        assert seen.config == {"timeout": 60}
        assert seen.drain_steer() == "follow-up"
        assert seen.is_interrupted() is False
    finally:
        handle.dispose()
    assert turn_runtime.get_provider("fake_acp", scope=str(home)) is None


def test_unset_turn_runtime_is_noop(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    agent, state, _, _ = _fake_agent_and_state()
    assert turn_runtime.run_configured_turn_runtime(agent, state) is False
    assert state.final_response == ""


def test_missing_or_unavailable_turn_runtime_fails_closed(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  turn_runtime: missing_rt\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)

    agent, state, _, _ = _fake_agent_and_state()
    assert turn_runtime.run_configured_turn_runtime(agent, state) is True
    assert state.failed is True
    assert state._turn_exit_reason == "turn_runtime_unavailable(missing_rt)"
    assert "missing_rt" in state.final_response

    turn_runtime.register_provider(_FakeRuntime("missing_rt", available=False))
    agent2, state2, _, _ = _fake_agent_and_state()
    assert turn_runtime.run_configured_turn_runtime(agent2, state2) is True
    assert state2.failed is True
    assert state2._turn_exit_reason == "turn_runtime_unavailable(missing_rt)"


def test_builtin_runtime_names_cannot_be_overridden():
    turn_runtime.register_provider(_FakeRuntime("codex_app_server"))
    assert turn_runtime.get_provider("codex_app_server") is None


def test_interrupt_and_exception_are_normalized(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  turn_runtime: boom\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))

    turn_runtime.register_provider(_FakeRuntime("boom", fn=lambda _ctx: (_ for _ in ()).throw(InterruptedError())))
    agent, state, _, _ = _fake_agent_and_state()
    assert turn_runtime.run_configured_turn_runtime(agent, state) is True
    assert state.interrupted is True
    assert state._turn_exit_reason == "interrupted"

    turn_runtime.register_provider(_FakeRuntime("boom", fn=lambda _ctx: (_ for _ in ()).throw(RuntimeError("crash"))))
    agent2, state2, _, _ = _fake_agent_and_state()
    assert turn_runtime.run_configured_turn_runtime(agent2, state2) is True
    assert state2.failed is True
    assert state2._turn_exit_reason == "turn_runtime_failed(boom)"
    assert "crash" in state2.final_response


def test_invalid_return_type_fails_closed(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  turn_runtime: bad_ret\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))

    turn_runtime.register_provider(_FakeRuntime("bad_ret", fn=lambda _ctx: "not-a-result"))
    agent, state, _, _ = _fake_agent_and_state()
    assert turn_runtime.run_configured_turn_runtime(agent, state) is True
    assert state.failed is True
    assert state._turn_exit_reason == "turn_runtime_failed(bad_ret)"
    assert "TurnRuntimeResult" in state.final_response
