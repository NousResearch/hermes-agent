"""Behavior contracts for the closed Kanban decomposer policy enum."""

from __future__ import annotations

import logging

import pytest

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


def test_owner_first_replaces_fragmentation_rules_and_orders_contract():
    parallel = kanban_decompose.build_decompose_system_prompt("parallel")
    owner_first = kanban_decompose.build_decompose_system_prompt("owner_first")
    assert owner_first != kanban_decompose._SYSTEM_PROMPT

    parallel_contract = " ".join(parallel.split())
    owner_first_contract = " ".join(owner_first.split())
    fragmentation_rules = (
        "Prefer parallelism.",
        "Use 2-6 tasks for normal work.",
        "Don't cram everything into 1 task.",
    )
    for rule in fragmentation_rules:
        assert rule in parallel_contract
        assert rule not in owner_first_contract

    decision = "Decision: choose the minimum set of accountable owners"
    single_shape = '"fanout": false'
    graph_shape = '"fanout": true'
    assert decision in owner_first
    assert owner_first.index(decision) < owner_first.index(single_shape) < owner_first.index(graph_shape)
    assert "owner owns the outcome end to end" in owner_first_contract
    assert "market research + offer design" in owner_first_contract
    assert "API contract + consuming interface" in owner_first_contract
    assert "Do not create cards only for phases, artifacts, or checks" in owner_first_contract
    assert "parents" in owner_first_contract
    assert "Each child task body" in owner_first_contract


def test_invalid_policy_logs_and_falls_back_to_parallel(tmp_path, monkeypatch, caplog):
    _config_home(tmp_path, monkeypatch, "free-form prompt injection")
    monkeypatch.setattr(kanban_decompose, "_build_roster", lambda: ([], set()))
    with caplog.at_level(logging.WARNING):
        routing = kanban_decompose._load_routing()
    assert routing.decompose_policy == "parallel"
    assert "invalid kanban.decompose_policy" in caplog.text


@pytest.mark.parametrize(
    "invalid_policy",
    [
        7,
        {"kind": "dict", "secret": "SENTINEL_SECRET"},
        ["list", "SENTINEL_SECRET"],
        "owner\u202e_first\nSENTINEL_SECRET",
        "SENTINEL_SECRET" + ("x" * 100_000),
    ],
    ids=["int", "dict", "list", "bidi-newline", "long-secret-like"],
)
def test_invalid_policy_falls_back_without_logging_value_or_bidi(
    invalid_policy, caplog
):
    caplog.set_level(logging.WARNING)

    prompt = kanban_decompose.build_decompose_system_prompt(invalid_policy)

    assert prompt == kanban_decompose._SYSTEM_PROMPT
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert "invalid kanban.decompose_policy" in record.message
    assert "SENTINEL_SECRET" not in record.message
    assert "\\u202e" not in record.message
    assert "\\n" not in record.message
    assert len(record.message) <= kanban_decompose._MAX_INVALID_POLICY_LOG_LENGTH
    assert f"/{kanban_decompose._MAX_INVALID_POLICY_SIZE}" in record.message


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
