"""`hermes chat -q --max-budget-usd` (classic, not -Q) keeps the spend ceiling, exit code and record.

Only the -Q driver used to bind the invocation's ceiling onto its agent, so a non-quiet -q run submitted
its admissions with no ``spend_ceiling`` at all: no ceiling, no --require-pricing refusal, exit 0.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import cli
from agent.spend_ceiling import SPEND_CEILING_EXIT_CODE
from hermes_cli.cli_agent_setup_mixin import CLIAgentSetupMixin

_STOP = {"stop": "ceiling", "ceiling_usd": 0.05, "estimated_usd": 0.051, "overshoot_usd": 0.001, "model_calls": 2}


@pytest.fixture(autouse=True)
def _plain_env(monkeypatch):
    for name in ("HERMES_KANBAN_GOAL_MODE", "HERMES_KANBAN_TASK", "HERMES_TURN_AUTHOR"):
        monkeypatch.delenv(name, raising=False)


def test_agent_built_for_any_one_shot_path_carries_the_invocation_ceiling(monkeypatch):
    """The ceiling is bound where the client agent is built, before either -q or -Q can submit."""
    from hermes_cli import gateway_agent, gateway_tools

    client_type = gateway_agent.GatewayAgent
    monkeypatch.setattr(gateway_agent, "GatewayAgent", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(gateway_tools, "bind", lambda agent: None)
    host = MagicMock(agent=None, _spend_ceiling=(0.05, True), _resumed=False, _pending_title=None,
                     _single_query_mode=True, _pending_one_turn_model_restore=None)
    host._ensure_runtime_credentials.return_value = True
    assert CLIAgentSetupMixin._init_agent(host) is True
    assert (host.agent.spend_ceiling_usd, host.agent.spend_ceiling_strict) == (0.05, True)
    client_type._tally_spend(host.agent, {"spend_ceiling": {"estimated_usd": 0.04}})
    client_type._tally_spend(host.agent, {"api_calls": 1})
    vars(host)["agent"] = None  # e.g. a one-turn model override rebuilds the client
    assert CLIAgentSetupMixin._init_agent(host) is True
    assert host.agent.spend_ceiling_prior_usd == 0.04
    assert host.agent.spend_ceiling_prior_unmetered is True


def test_nonquiet_one_shot_stopped_by_the_ceiling_exits_6_with_its_record(monkeypatch, capsys):
    """Same stop contract as -Q, and a ceiling-bearing -q on a TTY stays one-shot (never an interactive seed)."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli, "_collect_query_images", lambda q, i: (q, []))
    monkeypatch.setattr(cli, "_collect_kanban_task_images", lambda imgs: [])
    monkeypatch.setattr(cli, "_finalize_single_query", lambda c: None)
    stub = SimpleNamespace(
        _spend_ceiling=(0.05, False), _single_query_mode=False,
        _claim_active_session=lambda *a, **k: True, console=SimpleNamespace(print=lambda *a, **k: None),
        _show_security_advisories=lambda: None, chat=lambda *a, **k: "Spend ceiling reached",
        _print_exit_summary=lambda **k: None, run=lambda: pytest.fail("seeded an interactive session"),
        _last_turn_result={"final_response": "Spend ceiling reached", "completed": False, "spend_ceiling": dict(_STOP)},
    )
    with pytest.raises(SystemExit) as exc:
        cli._run_single_query_mode(stub, "do the thing", None, False, False)
    assert exc.value.code == SPEND_CEILING_EXIT_CODE
    records = [json.loads(line.split(": ", 1)[1]) for line in capsys.readouterr().err.splitlines()
               if line.startswith("spend_ceiling: ")]
    assert records == [_STOP]
