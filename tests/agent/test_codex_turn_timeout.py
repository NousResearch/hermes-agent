"""Codex turn deadlines follow the current profile's agent configuration."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import codex_runtime
from agent.runtime_scope import bind_profile_scope
from agent.transports import codex_app_server_session as session_mod


class _Client:
    def __init__(self, clock, delay):
        self.clock = clock
        self.delay = delay

    def initialize(self, **kwargs):
        return {}

    def request(self, method, params=None, timeout=None):
        if method == "thread/start":
            return {"thread": {"id": "thread"}}
        if method == "turn/start":
            return {"turn": {"id": "turn"}}
        return {}

    def take_server_request(self, timeout=0):
        return None

    def take_notification(self, timeout=0):
        if self.delay:
            self.clock[0] = self.delay
            self.delay = 0
            return None
        return {"method": "turn/completed", "params": {
            "threadId": "thread", "turn": {"id": "turn", "status": "completed"}}}

    def is_alive(self):
        return True

    def stderr_tail(self, n=20):
        return []

    def close(self):
        pass


def _run_turn(monkeypatch, tmp_path, config_text, *, delay=0, next_config=None):
    launch = tmp_path / "launch"
    served = tmp_path / "served"
    launch.mkdir()
    served.mkdir()
    (launch / "config.yaml").write_text("agent:\n  codex_turn_timeout: 7\n")
    config_path = served / "config.yaml"
    config_path.write_text(config_text)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    clock = [0.0]
    client = _Client(clock, delay)
    monkeypatch.setattr(session_mod, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    session = session_mod.CodexAppServerSession(cwd=str(tmp_path), client_factory=lambda **kwargs: client)
    real_run_turn = session.run_turn
    received = []

    def observe_run_turn(*args, **kwargs):
        received.append(kwargs.get("turn_timeout"))
        return real_run_turn(*args, **kwargs)

    monkeypatch.setattr(session, "run_turn", observe_run_turn)
    agent = SimpleNamespace(
        _codex_session=session, model="gpt-5.5", provider="openai-codex", base_url=None,
        _session_db=None, session_api_calls=0, _skill_nudge_interval=0, valid_tool_names=set(),
        _interrupt_requested=False,
    )
    with bind_profile_scope(served, hydrate_secrets=False):
        result = codex_runtime.run_codex_app_server_turn(
            agent, user_message="hello", original_user_message="hello", messages=[], effective_task_id="test")
        assert config_path.read_text() == config_text
        if next_config is not None:
            config_path.write_text(next_config)
            following = codex_runtime.run_codex_app_server_turn(
                agent, user_message="again", original_user_message="again", messages=[], effective_task_id="test")
            assert following["completed"]
    assert config_path.read_text() == (next_config if next_config is not None else config_text)
    return received, result


@pytest.mark.parametrize(("value", "expected"), [
    (None, 1800.0),
    ("3600", 3600.0),
    ("3.5", 3.5),
    ("0", 1800.0),
    ("-1", 1800.0),
    (".inf", 1800.0),
    ("-.inf", 1800.0),
    (".nan", 1800.0),
    ("true", 1800.0),
    ("null", 1800.0),
    ("'3600'", 1800.0),
    ("[]", 1800.0),
    ("{}", 1800.0),
    (str(10**400), 1800.0),
])
def test_codex_timeout_uses_current_profile_and_falls_back_for_invalid_values(monkeypatch, tmp_path, value, expected):
    config_text = "agent: {}\n" if value is None else f"agent:\n  codex_turn_timeout: {value}\n"
    received, result = _run_turn(monkeypatch, tmp_path, config_text)
    assert received == [expected]
    assert result["completed"]


def test_configured_hour_allows_real_session_to_complete_after_half_an_hour(monkeypatch, tmp_path):
    received, result = _run_turn(
        monkeypatch, tmp_path, "agent:\n  codex_turn_timeout: 3600\n", delay=1801,
        next_config="agent:\n  codex_turn_timeout: 42\n")
    assert received == [3600.0, 42.0]
    assert result["completed"]
    assert result["error"] is None
