"""Behavior contracts for the closed Kanban decomposer policy enum."""

from __future__ import annotations

import logging

from hermes_cli import kanban_decompose
from hermes_cli.config import load_config_readonly


def _config_home(tmp_path, monkeypatch, policy: str | None = None):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    if policy is not None:
        (home / "config.yaml").write_text(
            f"kanban:\n  decompose_policy: {policy}\n", encoding="utf-8"
        )
    return home


def test_parallel_is_default_and_preserves_legacy_prompt_byte_for_byte():
    assert load_config_readonly()["kanban"]["decompose_policy"] == "parallel"
    assert kanban_decompose.build_decompose_system_prompt("parallel") == kanban_decompose._SYSTEM_PROMPT


def test_owner_first_selects_closed_policy_block():
    prompt = kanban_decompose.build_decompose_system_prompt("owner_first")
    assert prompt != kanban_decompose._SYSTEM_PROMPT
    assert "minimum set of accountable owners" in prompt
    assert "fanout=false" in prompt
    assert "durable items" in prompt
    assert "phases, artifacts, or\nchecks" in prompt


def test_invalid_policy_logs_and_falls_back_to_parallel(tmp_path, monkeypatch, caplog):
    _config_home(tmp_path, monkeypatch, "free-form prompt injection")
    monkeypatch.setattr(kanban_decompose, "_build_roster", lambda: ([], set()))
    with caplog.at_level(logging.WARNING):
        routing = kanban_decompose._load_routing()
    assert routing.decompose_policy == "parallel"
    assert "invalid kanban.decompose_policy" in caplog.text


def test_policy_round_trips_through_the_runtime_read_only_loader(tmp_path, monkeypatch):
    _config_home(tmp_path, monkeypatch, "owner_first")
    assert load_config_readonly()["kanban"]["decompose_policy"] == "owner_first"
    monkeypatch.setattr(kanban_decompose, "_build_roster", lambda: ([], set()))
    assert kanban_decompose._load_routing().decompose_policy == "owner_first"


def test_dashboard_orchestration_body_closes_policy_enum():
    from pydantic import ValidationError
    from plugins.kanban.dashboard.plugin_api import OrchestrationSettingsBody

    assert OrchestrationSettingsBody(decompose_policy="owner_first").decompose_policy == "owner_first"
    try:
        OrchestrationSettingsBody.model_validate({"decompose_policy": "arbitrary"})
    except ValidationError:
        pass
    else:
        raise AssertionError("dashboard accepted an invalid decompose policy")


def test_decompose_builds_prompt_from_fresh_routing_policy(tmp_path, monkeypatch):
    _config_home(tmp_path, monkeypatch, "owner_first")
    monkeypatch.setattr(kanban_decompose, "_build_roster", lambda: ([], set()))
    routing = kanban_decompose._load_routing()
    assert kanban_decompose.build_decompose_system_prompt(routing.decompose_policy) == (
        kanban_decompose.build_decompose_system_prompt("owner_first")
    )
