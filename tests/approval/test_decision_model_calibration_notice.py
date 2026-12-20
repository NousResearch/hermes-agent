"""Calibration notice: every scored command that runs without a prompt is shown with its id."""
from __future__ import annotations

import pytest

from approval import decision_model_notify, gate
from approval.decision_model_notify import notice_calibration

POLICY = ["Deleting anything outside the workspace requires approval.", "Read-only checks are allowed."]
RECORD = {
    "id": "ab12cd34", "command": "mkdir -p build", "gate": 0.02,
    "rules": {"rule_0": 0.01, "rule_1": 0.08},
}


def test_the_notice_names_the_rule_by_its_text_and_carries_the_id():
    text = notice_calibration(RECORD, {"policy": POLICY})
    lines = text.splitlines()
    assert lines[0] == "**Decision model 0.02 (low, asks at 0.50): ran without asking you**"
    assert lines[1:4] == ["```", "mkdir -p build", "```"]
    assert lines[4] == '**Why:** no rule applied; nearest "Read-only checks are allowed." scored 0.08'
    assert lines[5].startswith("**Log:** `ab12cd34` in decision_gate.jsonl") and "/gate wrong ab12cd34" in lines[5]


def test_an_unscored_or_rule_less_record_still_renders():
    text = notice_calibration({"id": "x", "command": "make", "gate": None, "rules": {}}, {"policy": POLICY})
    assert "unscored" in text and "no policy rule scored" in text and "/gate wrong x" in text


def _patched(monkeypatch, tmp_path, *, calibration: bool, pending, result):
    monkeypatch.setattr(gate.approval_context, "_get_approval_config",
                        lambda: {"decision_model": {"enabled": True, "auto_pass_classes": ["recursive delete"],
                                                    "prompt_band": False, "calibration_notice": calibration,
                                                    "pass_threshold": 0.2, "prompt_threshold": 0.5,
                                                    "policy": POLICY}})
    monkeypatch.setattr(gate.decision_model, "score_command",
                        lambda command, config, on_error=None: result)
    monkeypatch.setattr(gate.decision_model, "append_log", lambda record, home=None: None)
    monkeypatch.setattr(gate.decision_model_notify, "note_result", lambda answered, session_key="": False)
    sent = []
    monkeypatch.setattr(gate.decision_model_notify, "deliver_calibration",
                        lambda session_key, record, config: sent.append(record) or True)


def test_with_the_setting_off_nothing_is_sent(monkeypatch, tmp_path):
    sent = []
    _patched(monkeypatch, tmp_path, calibration=False, pending=None, result={"gate": 0.02, "rules": {}})
    monkeypatch.setattr(gate.decision_model_notify, "deliver_calibration",
                        lambda session_key, record, config: sent.append(record) or True)
    gate._decision_model_step("rm -rf build", [("recursive delete", "recursive delete")], None, False, "session-1")
    assert sent == []


def test_the_notice_is_sent_for_a_command_that_runs_without_a_prompt(monkeypatch, tmp_path):
    sent = []
    _patched(monkeypatch, tmp_path, calibration=True, pending=None, result={"gate": 0.02, "rules": {}})
    monkeypatch.setattr(gate.decision_model_notify, "deliver_calibration",
                        lambda session_key, record, config: sent.append(record) or True)
    gate._decision_model_step("rm -rf build", [("recursive delete", "recursive delete")], None, False, "session-1")
    assert len(sent) == 1 and sent[0]["disposition"] == "passed_by_model"


def test_no_notice_when_a_card_or_the_pass_notice_already_covers_it(monkeypatch, tmp_path):
    sent = []
    _patched(monkeypatch, tmp_path, calibration=True, pending=(["recursive delete"], "recursive delete"),
             result={"gate": 0.9, "rules": {}})
    monkeypatch.setattr(gate.decision_model_notify, "deliver_calibration",
                        lambda session_key, record, config: sent.append(record) or True)
    gate._decision_model_step("rm -rf build", [("recursive delete", "recursive delete")],
                              (["recursive delete"], "recursive delete"), False, "session-1")
    assert sent == []


def _capture(monkeypatch, *, calibration=True):
    """Patch the gate's decision-model seams and return the delivered notices and the logged records."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    monkeypatch.setattr(gate.approval_context, "_get_approval_config",
                        lambda: {"decision_model": {"enabled": True, "auto_pass_classes": ["recursive delete"],
                                                    "prompt_band": False, "calibration_notice": calibration,
                                                    "pass_threshold": 0.2, "prompt_threshold": 0.5,
                                                    "policy": POLICY}})
    monkeypatch.setattr(gate.decision_model, "score_command",
                        lambda command, config, on_error=None: {"gate": 0.02, "rules": {}})
    delivered, logged = [], []
    monkeypatch.setattr(gate.decision_model, "append_log", lambda record, home=None: logged.append(record))
    monkeypatch.setattr(gate.decision_model_notify, "note_result", lambda answered, session_key="": False)
    monkeypatch.setattr(gate.decision_model_notify, "deliver_calibration",
                        lambda session_key, record, config: delivered.append(record) or True)
    return delivered, logged


SECRET_COMMAND = 'python upload.py --token sk-proj-abc123xyz4567890abcdef'


def test_the_notice_masks_a_secret_in_the_command_but_the_log_record_keeps_it(monkeypatch):
    delivered, logged = _capture(monkeypatch)

    gate._decision_model_step(SECRET_COMMAND, [("recursive delete", "recursive delete")], None, False, "session-1")

    assert len(logged) == 1 and logged[0]["command"] == SECRET_COMMAND
    assert len(delivered) == 1
    assert delivered[0]["command"] != SECRET_COMMAND
    assert "sk-proj-abc123xyz4567890abcdef" not in delivered[0]["command"]
    assert "sk-proj-abc123xyz4567890abcdef" not in notice_calibration(delivered[0], {"policy": POLICY})
    # Only the command differs; the notice still answers the record by its id.
    assert delivered[0]["id"] == logged[0]["id"]


def test_a_redaction_failure_skips_the_notice_instead_of_sending_raw_text(monkeypatch):
    delivered, logged = _capture(monkeypatch)

    def boom(*_args, **_kwargs):
        raise RuntimeError("redaction is unavailable")

    from approval import decision_model_gate

    monkeypatch.setattr(decision_model_gate, "redact_sensitive_text", boom)

    gate._decision_model_step(SECRET_COMMAND, [("recursive delete", "recursive delete")], None, False, "session-1")

    assert delivered == []
    assert len(logged) == 1 and logged[0]["command"] == SECRET_COMMAND
