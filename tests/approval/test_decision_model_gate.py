"""The decision model as one input to the command gate.

The model may pass a command (``enforce`` only), ask for a person, or, in log-only mode, leave a
reason on the card and one record in the log. ``score_command``, ``append_log`` and the human gate
are stubbed here; every command is synthetic and only ever handed to the detectors.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from approval import gate
from approval import context as approval_context
from approval import decision_model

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
    """An ``approvals`` block with a decision-model block that is on and log-only by default."""
    block = {
        "enabled": True, "enforce": False,
        "policy": ["Never delete files outside the workspace."],
        "pass_threshold": 0.2, "prompt_threshold": 0.7, "prompt_band": True,
        "auto_pass_classes": [], "read_prefixes": ["make"],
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


def _hooks(monkeypatch) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(approval_context, "_fire_approval_hook",
                        lambda name, **kwargs: calls.append((name, kwargs)))
    return calls


def _guards(command: str = "rm -rf build") -> dict:
    return gate.check_all_command_guards(
        command, "local", approval_callback=MagicMock(return_value="deny"))


@pytest.mark.parametrize("config", [
    pytest.param({"mode": "manual"}, id="block-absent"),
    pytest.param({"mode": "manual", "decision_model": {"enforce": True}}, id="enabled-key-absent"),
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


def test_log_only_mode_records_the_verdict_and_puts_the_reason_on_the_card(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=False))
    _score(monkeypatch, 0.9)
    records, log_path = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    result = _guards()

    assert result["approved"] is False
    assert asks[0]["description"] == "recursive delete"
    assert asks[0]["model_reason"].startswith(HIGH)
    assert len(records) == 1
    assert records[0]["disposition"] == "prompted_by_model"
    assert records[0]["enforce"] is False
    assert records[0]["session_id"] == SESSION
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["disposition"] == "prompted_by_model"


def test_enforce_a_listed_auto_pass_class_is_approved_by_model(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True, auto_pass_classes=["recursive delete"]))
    _score(monkeypatch, 0.05)
    records, _ = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)
    hooks = _hooks(monkeypatch)

    result = _guards()

    assert result["approved"] is True
    assert result["decision_model_approved"] is True
    assert result["description"] == "recursive delete"
    assert asks == []
    assert len(records) == 1
    assert records[0]["disposition"] == "passed_by_model"
    assert records[0]["enforce"] is True
    assert [name for name, _ in hooks] == ["post_approval_response"]
    payload = hooks[0][1]
    assert payload["choice"] == "decision_model_pass"
    assert payload["decided_by"] == "decision_model"
    assert payload["surface"] == "decision_model"
    assert payload["pattern_key"] == "recursive delete"
    assert payload["pattern_keys"] == ["recursive delete"]
    assert payload["session_key"] == SESSION
    assert payload["command"] == "rm -rf build"


def test_enforce_an_unlisted_class_keeps_the_human_gate(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True))
    _score(monkeypatch, 0.05)
    records, _ = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)
    hooks = _hooks(monkeypatch)

    result = _guards()

    assert result["approved"] is False
    assert len(asks) == 1
    assert asks[0]["description"] == "recursive delete"
    assert "is not an auto-pass class" in asks[0]["model_reason"]
    assert records[0]["disposition"] == "existing"
    assert hooks == []


def test_enforce_a_prompt_band_verdict_asks_even_over_a_session_grant(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True))
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)
    gate.approve_session(SESSION, "recursive delete")

    result = _guards()

    assert result["approved"] is False
    assert len(asks) == 1
    assert asks[0]["pattern_key"] == "recursive delete"
    assert asks[0]["pattern_keys"] == ["recursive delete"]
    assert asks[0]["description"] == "recursive delete"
    assert HIGH in asks[0]["model_reason"]
    # The model forced this prompt: the guardian LLM is skipped, a person answers.
    assert asks[0]["smart"] is False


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


def test_a_model_forced_prompt_reaches_a_human_not_the_guardian(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True))
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)

    result = _guards("git push origin main")

    assert result["approved"] is False
    assert "smart_approved" not in result
    # The guardian never saw the command; the person was asked.
    assert verdicts == []
    assert len(prompts) == 1
    assert HIGH in prompts[0][1]


def test_without_a_model_prompt_the_guardian_still_approves_in_smart_mode(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True, prompt_band=False))
    _score(monkeypatch, 0.5)
    _log(monkeypatch, tmp_path)
    verdicts, prompts = _smart_approves(monkeypatch)

    result = _guards()

    # A score between the thresholds is no model prompt, so the guardian path is unchanged.
    assert result["approved"] is True
    assert result["smart_approved"] is True
    assert [key for _, key in verdicts] == ["recursive delete"]
    assert prompts == []


def test_an_unflagged_prompt_band_verdict_asks_under_the_model_key(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True))
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    result = _guards("git push origin main")

    assert result["approved"] is False
    assert len(asks) == 1
    assert asks[0]["pattern_key"] == "decision_model"
    assert asks[0]["pattern_keys"] == ["decision_model"]
    assert asks[0]["description"] == "decision model asked for a human"
    assert HIGH in asks[0]["model_reason"]


def test_an_answer_on_the_model_key_covers_one_run_and_persists_nothing(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True))
    _score(monkeypatch, 0.9)
    _log(monkeypatch, tmp_path)
    answers: list[dict] = []
    saved: list = []

    def answer_once(command, description, **kwargs):
        answers.append(kwargs)
        return "always" if len(answers) == 1 else "deny"

    monkeypatch.setattr(gate, "prompt_dangerous_approval", answer_once)
    monkeypatch.setattr(gate, "save_permanent_allowlist", lambda grants: saved.append(grants))

    first = _guards("git push origin main")
    second = _guards("git push origin main")

    # An older client offering session/always still gets its one run, but the card offers neither...
    assert first["approved"] is True
    assert answers[0]["allow_session"] is False
    assert answers[0]["allow_permanent"] is False
    # ...and nothing is stored under the model's key, so the next command asks again.
    assert gate._approval_scope(SESSION, "decision_model") is None
    assert gate._permanent_approved == set()
    assert saved == []
    assert second["approved"] is False
    assert len(answers) == 2


def test_a_failed_score_leaves_the_gate_exactly_as_disabled(monkeypatch, tmp_path):
    asks = _ask(monkeypatch)
    _use_config(monkeypatch, {"mode": "manual"})
    baseline = _guards()

    _use_config(monkeypatch, _config(enforce=True))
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
    monkeypatch.setattr(gate.decision_model_notify, "note_result", lambda *_a, **_k: False)
    monkeypatch.setattr(gate.decision_model_notify, "deliver_calibration",
                        lambda session_key, record, config: notices.append(record) or True)
    asks = _ask(monkeypatch)

    result = _guards(command)

    assert calls == [] and records == [] and not log_path.exists()
    assert notices == []
    assert result["approved"] is True
    assert asks == []


def test_under_enforce_an_unflagged_command_is_still_scored(monkeypatch, tmp_path):
    """Under enforce the prompt band asks a person on an unflagged command, so it is still scored."""
    command = "git push origin main"
    assert gate._command_findings(command) == []
    _use_config(monkeypatch, _config(enforce=True))
    calls = _score(monkeypatch, 0.05)
    records, log_path = _log(monkeypatch, tmp_path)
    _ask(monkeypatch)

    result = _guards(command)

    assert result["approved"] is True
    assert len(calls) == 1 and calls[0]["command"] == command
    assert len(records) == 1 and len(log_path.read_text(encoding="utf-8").splitlines()) == 1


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
    _use_config(monkeypatch, _config(enforce=True))
    calls = _score(monkeypatch, 0.05)
    records, log_path = _log(monkeypatch, tmp_path)
    _ask(monkeypatch)

    result = _guards(command)

    assert result["approved"] is True
    assert calls == [] and records == [] and not log_path.exists()


def test_an_unread_command_makes_no_call(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "hardline_scan_incomplete", lambda command: True)
    _use_config(monkeypatch, _config(enforce=True))
    calls = _score(monkeypatch, 0.05)
    records, log_path = _log(monkeypatch, tmp_path)
    _ask(monkeypatch)

    _guards()

    assert calls == [] and records == [] and not log_path.exists()


def test_yolo_makes_no_call(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    _use_config(monkeypatch, _config(enforce=True))
    calls = _score(monkeypatch, 0.05)
    records, _ = _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    result = _guards()

    assert result["approved"] is True
    assert calls == [] and records == [] and asks == []


def test_approvals_off_makes_no_call(monkeypatch, tmp_path):
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
    _use_config(monkeypatch, _config(enforce=True))
    calls = _score(monkeypatch, 0.05)
    records, _ = _log(monkeypatch, tmp_path)
    _ask(monkeypatch)

    assert _guards()["approved"] is True
    assert calls == [] and records == []


def test_the_step_never_raises_into_the_gate(monkeypatch, tmp_path):
    _use_config(monkeypatch, _config(enforce=True))
    _log(monkeypatch, tmp_path)
    asks = _ask(monkeypatch)

    def boom(*_a, **_k):
        raise RuntimeError("scorer exploded")

    monkeypatch.setattr(decision_model, "score_command", boom)

    assert _guards()["approved"] is False
    assert len(asks) == 1
    assert asks[0]["description"] == "recursive delete"
