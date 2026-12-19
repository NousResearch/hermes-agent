"""A prompt the decision model forced reaches a person, never the smart guardian.

In smart approval mode the ordinary pending-findings path used to ask without ``by_model``, so the
guardian LLM could approve a command the model had just asked a person about. Every ask for a
model-forced prompt must skip the guardian, while an ordinary smart-mode ask still goes to it.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from approval import context as approval_context
from approval import decision_model, gate

SESSION = "test-decision-model-smart-forced-prompt"
RECURSIVE = "recursive delete"
HIGH = "decision model gate score 0.90 is at or above the prompt threshold 0.70"


@pytest.fixture(autouse=True)
def _gate_state(monkeypatch):
    """Interactive CLI, isolated session/allowlist state; the approval mode is set per test."""
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    for name in ("HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                 "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    monkeypatch.setattr(gate, "save_permanent_allowlist", lambda *_a, **_k: None)
    token = approval_context.set_current_session_key(SESSION)
    gate.clear_session(SESSION)
    gate._permanent_approved.clear()
    yield
    gate.clear_session(SESSION)
    gate._permanent_approved.clear()
    approval_context.reset_current_session_key(token)


def _config(**overrides) -> dict:
    block = {
        "enabled": True, "enforce": True,
        "policy": ["Never delete files outside the workspace."],
        "pass_threshold": 0.2, "prompt_threshold": 0.7, "prompt_band": True,
        "auto_pass_classes": [], "read_prefixes": ["make"],
    }
    block.update(overrides)
    return {"mode": "manual", "decision_model": block}


def _use_config(monkeypatch, config: dict) -> None:
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: config)


def _score(monkeypatch, gate_score: float) -> None:
    """Stub the scorer: the request never leaves the process and always answers *gate_score*."""

    def fake_score(command, config, *, on_error=None):
        return {"gate": gate_score, "rules": {"rule_0": 0.01}, "latency_ms": 2,
                "model": "stub-model",
                "policy_sha256": decision_model.policy_digest(config.get("policy") or [])}

    monkeypatch.setattr(decision_model, "score_command", fake_score)


def _log(monkeypatch, tmp_path) -> list[dict]:
    records: list[dict] = []
    directory = tmp_path / "home"
    write = decision_model.append_log

    def fake_append(record, home=None):
        records.append(record)
        return write(record, home=directory)

    monkeypatch.setattr(decision_model, "append_log", fake_append)
    return records


def _smart_approves(monkeypatch) -> tuple[list, list]:
    """Smart mode with a guardian that always APPROVEs; record its calls and the human prompts."""
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    verdicts: list = []
    prompts: list = []

    def fake_verdict(command, description, pattern_key, pattern_keys, session_key):
        verdicts.append((command, pattern_key))
        return "approve"

    def fake_prompt(command, description, **kwargs):
        prompts.append((command, description))
        return "deny"

    monkeypatch.setattr(gate, "_smart_verdict", fake_verdict)
    monkeypatch.setattr(gate, "prompt_dangerous_approval", fake_prompt)
    return verdicts, prompts


def _guards(command: str) -> dict:
    return gate.check_all_command_guards(
        command, "local", approval_callback=MagicMock(return_value="deny"))


def test_a_model_forced_prompt_goes_to_a_person_not_the_guardian(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config())
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)

    result = _guards("rm -rf build")

    assert result["approved"] is False
    assert "smart_approved" not in result
    assert verdicts == []
    assert len(prompts) == 1
    assert HIGH in prompts[0][1]


def test_a_model_forced_prompt_over_a_session_grant_goes_to_a_person(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config())
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)
    gate.approve_session(SESSION, RECURSIVE)

    result = _guards("rm -rf build")

    assert result["approved"] is False
    assert "smart_approved" not in result
    assert verdicts == []
    assert len(prompts) == 1


def test_an_ordinary_smart_mode_ask_still_uses_the_guardian(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(prompt_band=False))
    _score(monkeypatch, 0.5)
    _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)

    result = _guards("rm -rf build")

    assert result["approved"] is True
    assert result["smart_approved"] is True
    assert len(verdicts) == 1
    assert prompts == []
