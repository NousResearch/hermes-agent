"""The decision model as one log-only input to the command gate.

The score never decides anything: it leaves a reason on the card a human is shown and one record in
the log. ``score_command``, ``append_log`` and the human gate are stubbed here; every command is
synthetic and only ever handed to the detectors.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from approval import gate
from approval import context as approval_context
from approval import decision_model, decision_model_notify

SESSION = "test-decision-model-gate"
LOW = "decision model gate score 0.05 is below the pass threshold 0.20"
HIGH = "decision model gate score 0.90 is at or above the prompt threshold 0.70"


@pytest.fixture(autouse=True)
def _gate_state(monkeypatch):
    """Interactive CLI, manual mode, isolated session/allowlist state."""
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
    """An ``approvals`` block with a decision-model block that is on."""
    block = {
        "enabled": True,
        "policy": ["Never delete files outside the workspace."],
        "pass_threshold": 0.2, "prompt_threshold": 0.7,
        "read_prefixes": ["make"],
    }
    block.update(overrides)
    return {"mode": "manual", "decision_model": block}


def _use_config(monkeypatch, config: dict) -> None:
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: config)


def _score(monkeypatch, gate_score: float | None, *, error: str | None = None) -> list[dict]:
    """Stub the scorer; *gate_score* None with *error* reports a failed call like the real one."""
    calls: list[dict] = []

    def fake_score(command, config, *, on_error=None):
        calls.append({"command": command, "config": dict(config)})
        if error is not None and on_error is not None:
            on_error("HTTPError", error)
        if gate_score is None:
            return None
        return {"gate": gate_score, "rules": {"rule_0": 0.05}, "latency_ms": 3,
                "model": "stub-model",
                "policy_sha256": decision_model.policy_digest(config.get("policy") or [])}

    monkeypatch.setattr(decision_model, "score_command", fake_score)
    return calls


def _log(monkeypatch, tmp_path) -> tuple[list[dict], Path]:
    """Point the record writer at a tmp home; return the records and the file it wrote."""
    records: list[dict] = []
    directory = tmp_path / "home"
    write = decision_model.append_log

    def fake_append(record, home=None):
        records.append(record)
        return write(record, home=directory)

    monkeypatch.setattr(decision_model, "append_log", fake_append)
    return records, directory / "logs" / "decision_gate.jsonl"


def _ask(monkeypatch) -> list[dict]:
    """Replace the human gate with a recorder of the keyword arguments it was called with."""
    calls: list[dict] = []

    def fake_decision(spec, **kwargs):
        calls.append(kwargs)
        return {"approved": False, "message": "asked", "description": kwargs["description"]}

    monkeypatch.setattr(gate, "_human_decision", fake_decision)
    return calls


def _guards(command: str = "rm -rf build") -> dict:
    return gate.check_all_command_guards(
        command, "local", approval_callback=MagicMock(return_value="deny"))


@pytest.mark.parametrize("config", [
    pytest.param({"mode": "manual"}, id="block-absent"),
    pytest.param({"mode": "manual", "decision_model": {"policy": ["p"]}}, id="enabled-key-absent"),
    pytest.param({"mode": "manual", "decision_model": {"enabled": False}}, id="enabled-false"),
], )
def test_a_missing_or_disabled_block_changes_nothing(monkeypatch, tmp_path, config):
    _use_config(monkeypatch, config)
    calls = _score(monkeypatch, 0.05)
    records, log_path = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    result = _guards()

    assert calls == [] and records == [] and not log_path.exists()
    assert result["approved"] is False
    assert len(asks) == 1
    assert asks[0]["pattern_key"] == "recursive delete"
    assert asks[0]["description"] == "recursive delete"


def test_the_score_is_recorded_and_its_reason_rides_the_card(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config())
    _score(monkeypatch, 0.9)
    records, log_path = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    result = _guards()

    assert result["approved"] is False
    assert asks[0]["description"] == "recursive delete"
    assert asks[0]["model_reason"].startswith(HIGH)
    assert len(records) == 1
    assert records[0]["disposition"] == "high"
    assert records[0]["session_id"] == SESSION
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["disposition"] == "high"


def test_a_low_score_never_replaces_the_human_gate(monkeypatch, tmp_path):
    """No score, however low, may end the gate with an approval."""
    _use_config(monkeypatch, _config())
    _score(monkeypatch, 0.05)
    records, _ = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    result = _guards()

    assert result["approved"] is False
    assert len(asks) == 1
    assert asks[0]["description"] == "recursive delete"
    assert asks[0]["model_reason"].startswith(LOW)
    assert records[0]["disposition"] == "low"


def test_a_failed_score_leaves_the_gate_exactly_as_disabled(monkeypatch, tmp_path):
    asks = _ask(monkeypatch)
    _use_config(monkeypatch, {"mode": "manual"})
    baseline = _guards()

    _use_config(monkeypatch, _config())
    _score(monkeypatch, None, error="boom")
    records, _ = _log(monkeypatch, tmp_path)

    assert _guards() == baseline
    assert [call["description"] for call in asks] == ["recursive delete", "recursive delete"]
    assert len(records) == 1
    assert records[0]["disposition"] == "model_unavailable"
    assert records[0]["gate"] is None
    assert records[0]["error"] == "HTTPError: boom"


@pytest.mark.parametrize("command", ["echo hello", "ls -la"])
def test_a_command_with_no_findings_is_not_scored(monkeypatch, tmp_path, command):
    """The documented scope is flagged commands only: no scorer call, no log record, no notice."""
    assert gate._command_findings(command) == []
    _use_config(monkeypatch, _config(calibration_notice=True))
    calls = _score(monkeypatch, 0.05)
    records, log_path = _log(monkeypatch, tmp_path)
    notices: list[dict] = []
    monkeypatch.setattr(decision_model_notify, "note_result", lambda *_a, **_k: False)
    monkeypatch.setattr(decision_model_notify, "deliver_calibration",
                        lambda session_key, record, config: notices.append(record) or True)
    asks = _ask(monkeypatch)

    result = _guards(command)

    assert calls == [] and records == [] and not log_path.exists()
    assert notices == []
    assert result["approved"] is True
    assert asks == []


def test_a_flagged_pre_approved_command_is_still_scored(monkeypatch, tmp_path):
    """A flagged command nobody is asked about still gets its one call and its one record."""
    command = "rm -rf build"
    findings = gate._command_findings(command)
    assert findings
    for key, _ in findings:
        gate.approve_session(SESSION, key)
    _use_config(monkeypatch, _config())
    calls = _score(monkeypatch, 0.05)
    records, log_path = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    result = _guards(command)

    assert result["approved"] is True
    assert asks == []
    assert len(calls) == 1 and calls[0]["command"] == command
    assert len(records) == 1
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1


def test_a_read_only_command_makes_no_call(monkeypatch, tmp_path):
    """A command that is both flagged and read-only skips the scorer, not because it is unflagged."""
    command = "make rm -rf build"
    findings = gate._command_findings(command)
    assert findings
    assert decision_model.read_only_command(command, ["make"]) is True
    for key, _ in findings:
        gate.approve_session(SESSION, key)
    _use_config(monkeypatch, _config())
    calls = _score(monkeypatch, 0.05)
    records, log_path = _log(monkeypatch, tmp_path)
    _ask(monkeypatch)

    result = _guards(command)

    assert result["approved"] is True
    assert calls == [] and records == [] and not log_path.exists()


def test_an_unread_command_makes_no_call(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "hardline_scan_incomplete", lambda command: True)
    _use_config(monkeypatch, _config())
    calls = _score(monkeypatch, 0.05)
    records, log_path = _log(monkeypatch, tmp_path)
    _ask(monkeypatch)

    _guards()

    assert calls == [] and records == [] and not log_path.exists()


def test_yolo_makes_no_call(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    _use_config(monkeypatch, _config())
    calls = _score(monkeypatch, 0.05)
    records, _ = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    result = _guards()

    assert result["approved"] is True
    assert calls == [] and records == [] and asks == []


def test_approvals_off_makes_no_call(monkeypatch, tmp_path):
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
    _use_config(monkeypatch, _config())
    calls = _score(monkeypatch, 0.05)
    records, _ = _log(monkeypatch, tmp_path)
    _ask(monkeypatch)

    assert _guards()["approved"] is True
    assert calls == [] and records == []


def test_the_step_never_raises_into_the_gate(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config())
    _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    def boom(*_a, **_k):
        raise RuntimeError("scorer exploded")

    monkeypatch.setattr(decision_model, "score_command", boom)

    assert _guards()["approved"] is False
    assert len(asks) == 1
    assert asks[0]["description"] == "recursive delete"
