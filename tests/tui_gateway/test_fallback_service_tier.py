"""A TUI/Desktop agent built on a resolution-time fallback carries that entry's tier policy.

Drives the real ``_make_agent`` (primary AuthError -> ``fallback_providers`` entry), then builds the
first request from the constructor kwargs it produced.
"""
from unittest.mock import patch

from hermes_cli.auth import AuthError
from tests.agent.fallback_policy_wire import first_wire_from_runtime


class _StubAgent:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_make_agent_carries_selected_fallback_policy(monkeypatch, tmp_path):
    from tui_gateway import server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1")
    (tmp_path / "config.yaml").write_text("model:\n  default: primary\n  provider: openai-codex\n", encoding="utf-8")
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_load_fallback_model", lambda: [
        {"provider": "deepseek", "model": "fallback", "service_tier_override": "normal"}])

    def resolve(**kwargs):
        if kwargs.get("requested") != "deepseek":
            raise AuthError("no key")
        return {"provider": "deepseek", "api_key": "k", "base_url": "https://fallback.example/v1",
                "api_mode": "chat_completions"}

    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve), \
         patch("run_agent.AIAgent", _StubAgent):
        agent = server._make_agent("sid", "key", context_cwd_is_launch_artifact=False)

    assert (agent.kwargs["provider"], agent.kwargs["model"]) == ("deepseek", "fallback")
    assert agent.kwargs["fallback_service_tier_override"] == "normal"
    wire, snapshot = first_wire_from_runtime(agent.kwargs)
    assert snapshot["fallback_service_tier_override"] == "normal"
    assert "service_tier" not in wire and "speed" not in wire
    assert "service_tier" not in wire["extra_body"] and "speed" not in wire["extra_body"]
    assert wire["extra_body"]["marker"] == "keep"
