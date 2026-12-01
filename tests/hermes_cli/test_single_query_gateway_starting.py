"""A cold gateway is a retryable startup outcome, not a model failure (#161973)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import cli
from hermes_cli.gateway_client import GatewayUnavailableError


@pytest.mark.parametrize("quiet,stream_json", [(False, False), (True, False), (True, True)])
def test_one_shot_reports_gateway_still_starting(monkeypatch, capsys, quiet, stream_json):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_GOAL_MODE", raising=False)
    monkeypatch.setattr(cli, "_should_seed_interactive", lambda *a: False)
    monkeypatch.setattr(cli, "_collect_query_images", lambda q, i: (q, []))
    monkeypatch.setattr(cli, "_collect_kanban_task_images", lambda imgs: [])
    monkeypatch.setattr(cli, "_finalize_single_query", lambda c: None)
    client = cli.HermesCLI.__new__(cli.HermesCLI)
    client.agent = None
    client.session_id = "cold-start"
    client.model = "test-model"
    client._session_db = MagicMock()
    client._active_agent_route_signature = None
    client.finalize_preloaded_skills = lambda: None
    client._install_tool_callbacks = lambda: None
    client._ensure_runtime_credentials = lambda: True
    client._claim_active_session = lambda *a, **k: True
    client._resolve_turn_agent_config = lambda q: {
        "model": "test-model", "runtime": {}, "signature": None,
    }
    client.console = SimpleNamespace(print=lambda *a, **k: None)
    client._show_security_advisories = lambda: None
    client._print_exit_summary = lambda **k: None
    client._last_turn_result = None
    opens = []

    def starting():
        opens.append(True)
        raise GatewayUnavailableError("Gateway starting: deadline", "starting", "deadline")

    def chat(*a, **k):
        assert client._init_agent() is False

    client._ensure_gateway_session = starting
    client.chat = chat
    with pytest.raises(SystemExit) as exited:
        cli._run_single_query_mode(client, "do the work", None, quiet, True, stream_json=stream_json)
    assert exited.value.code == 75
    assert len(opens) == 1  # No prompt replay or new unbounded startup wait.
    captured = capsys.readouterr()
    assert "Gateway starting: deadline" in captured.err
    if stream_json:
        import json
        records = [json.loads(line) for line in captured.out.splitlines()]
        assert records[-1]["type"] == "result"
        assert records[-1]["exit_code"] == 75


@pytest.mark.parametrize("state", ["inaccessible", "failed", "absent"])
def test_final_gateway_refusal_keeps_generic_exit_code(monkeypatch, state):
    client = cli.HermesCLI.__new__(cli.HermesCLI)
    client.agent = None
    client._session_db = MagicMock()
    client.finalize_preloaded_skills = lambda: None
    client._install_tool_callbacks = lambda: None
    client._ensure_runtime_credentials = lambda: True

    def refuse():
        raise GatewayUnavailableError("Gateway refused", state, "refused")

    client._ensure_gateway_session = refuse
    assert client._init_agent() is False
    assert not getattr(client, "_gateway_starting", False)
