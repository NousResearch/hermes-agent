"""A log-only prompt band never changes which decision-maker runs in smart mode.

Under ``enforce: false`` the decision model only writes its opinion into the record and the card;
it decides nothing. A score at or above the prompt threshold in that mode must therefore not be
reported as a model-forced prompt, or the smart guardian is skipped and a log-only configuration
changes who answers. Every command is synthetic and an ``install.example`` fetch is never run.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from approval import context as approval_context
from approval import decision_model, decision_model_feedback, gate

SESSION = "test-decision-model-logonly-prompt-band"
RECURSIVE = "recursive delete"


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


@pytest.mark.parametrize("overrides", [{"enforce": False}, {"enabled": False}],
                         ids=["log_only", "model_disabled"])
def test_a_log_only_prompt_band_leaves_the_guardian_in_charge(monkeypatch, tmp_path, overrides):
    _use_config(monkeypatch, _config(**overrides))
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)

    result = _guards("rm -rf build")

    assert result["approved"] is True
    assert result["smart_approved"] is True
    assert len(verdicts) == 1
    assert prompts == []


def test_a_log_only_prompt_band_never_forces_a_human_ask(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=False))
    _score(monkeypatch, 0.9)
    records = _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)

    result = _guards("rm -rf build")

    assert result["approved"] is True
    assert prompts == []
    assert len(verdicts) == 1
    assert records[0]["disposition"] == "prompted_by_model"


def test_a_log_only_prompt_band_over_a_held_class_leaves_the_guardian_in_charge(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    decision_model_feedback.clear()
    decision_model_feedback._forget_file_state()
    decision_model_feedback.mark_wrong(SESSION, [RECURSIVE], verdict_id="1a2b3c4d")
    _use_config(monkeypatch, _config(enforce=False))
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)

    result = _guards("rm -rf build")

    assert result["approved"] is True
    assert result["smart_approved"] is True
    assert len(verdicts) == 1
    assert prompts == []


def test_an_enforced_prompt_band_still_asks_a_person_not_the_guardian(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True))
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)

    result = _guards("rm -rf build")

    assert result["approved"] is False
    assert "smart_approved" not in result
    assert verdicts == []
    assert len(prompts) == 1
