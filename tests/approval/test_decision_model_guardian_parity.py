"""Log-only decision model: the smart guardian is asked exactly what it is asked without the model.

The decision model's reason is for the person who answers the prompt. It must never reach the
guardian LLM, whose verdict would otherwise depend on text a run without the model never shows it,
and the result the agent reads must be the same with the model on and off. The scorer, the record
writer and the guardian are stubbed; every command is synthetic.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import hermes_yaml as yaml

from approval import context as approval_context
from approval import decision_model
from approval import gate
from approval import prompt as approval_prompt

SESSION = "test-guardian-parity"
COMMAND = "rm -rf build"
DESCRIPTION = "recursive delete"
LOW = "decision model gate score 0.05 is below the pass threshold 0.20"


@pytest.fixture(autouse=True)
def _interactive_session(monkeypatch):
    """An interactive session in smart mode, with isolated session state and no persisted grants."""
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    for name in ("HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                 "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    monkeypatch.setattr(gate, "save_permanent_allowlist", lambda *_a, **_k: None)
    token = approval_context.set_current_session_key(SESSION)
    gate.clear_session(SESSION)
    gate._permanent_approved.clear()
    gate._gateway_queues.clear()
    gate._gateway_notify_cbs.clear()
    yield
    gate._gateway_queues.clear()
    gate._gateway_notify_cbs.clear()
    gate.clear_session(SESSION)
    gate._permanent_approved.clear()
    approval_context.reset_current_session_key(token)


def _model_on(**extra) -> dict:
    """A smart-mode ``approvals`` block whose decision model is on."""
    return {
        "mode": "smart",
        "decision_model": {
            "enabled": True,
            "policy": ["Never delete files outside the workspace."],
            "pass_threshold": 0.2, "prompt_threshold": 0.7,
            "read_prefixes": ["make"],
        },
        **extra,
    }


def _use_config(monkeypatch, config: dict) -> None:
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: config)


def _stub_result() -> dict:
    """What the stubbed scorer answers: a low score with one low-scoring rule."""
    policy_digest = decision_model.policy_digest(_model_on()["decision_model"]["policy"])
    return {"gate": 0.05, "rules": {"rule_0": 0.05}, "latency_ms": 3,
            "model": "stub-model", "policy_sha256": policy_digest}


def _reason() -> str:
    """The reason the gate derives from ``_stub_result`` under the on-config.

    The enforced ``decide`` signature: the command, the gate's own finding list, log-only (no
    ``enforce`` in the block) and no independent class scan, exactly as the decision step calls it.
    """
    findings = gate._command_findings(COMMAND)
    assert [key for key, _ in findings] == [DESCRIPTION]
    return decision_model.decide(_stub_result(), COMMAND, findings, _model_on()["decision_model"],
                                 enforce=False).reason


def _score_low(monkeypatch, tmp_path) -> None:
    """A scorer that answers with a low score; its one record goes to a temporary home."""

    def fake_score(command, config, *, on_error=None):
        return _stub_result()

    monkeypatch.setattr(decision_model, "score_command", fake_score)
    monkeypatch.setattr(decision_model, "append_log", lambda record, home=None: tmp_path / "home")


def _guardian(monkeypatch) -> list[dict]:
    """Replace the guardian LLM with a recorder that always leaves the decision to a person."""
    seen: list[dict] = []

    def fake_verdict(command, description, pattern_key, pattern_keys, session_key):
        seen.append({"command": command, "description": description, "pattern_key": pattern_key,
                     "pattern_keys": list(pattern_keys), "session_key": session_key})
        return "escalate"

    monkeypatch.setattr(gate, "_smart_verdict", fake_verdict)
    return seen


def test_the_guardian_sees_the_same_text_with_the_model_on_and_off(monkeypatch, tmp_path):
    """A low score and its reason change nothing the guardian is asked; the person still reads the reason."""
    reason = _reason()
    assert reason.startswith(LOW)
    seen = _guardian(monkeypatch)
    _use_config(monkeypatch, {"mode": "smart"})
    callback_off = MagicMock(return_value="deny")

    result_off = gate.check_all_command_guards(COMMAND, "local", approval_callback=callback_off)

    _score_low(monkeypatch, tmp_path)
    _use_config(monkeypatch, _model_on())
    callback_on = MagicMock(return_value="deny")

    result_on = gate.check_all_command_guards(COMMAND, "local", approval_callback=callback_on)

    # Guardian: one call per run, byte-identical arguments, no trace of the model's reason.
    assert len(seen) == 2
    assert seen[0] == seen[1]
    assert seen[1]["description"] == DESCRIPTION
    assert seen[1]["command"] == COMMAND
    # Person on the CLI: the model's reason follows the pattern description only once a person is
    # asked; without the model the same person reads the pattern description alone.
    assert callback_off.call_args.args[1] == DESCRIPTION
    assert callback_on.call_args.args[1] == f"{DESCRIPTION}; {reason}"
    # Agent: the same result either way.
    assert result_on == result_off


def test_the_gateway_card_carries_the_reason_the_guardian_never_saw(monkeypatch, tmp_path):
    """The gateway approval card is built for the person; the guardian is asked the pattern text alone."""
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    cards: list[dict] = []
    gate.register_gateway_notify(SESSION, cards.append)
    reason = _reason()
    seen = _guardian(monkeypatch)
    _score_low(monkeypatch, tmp_path)
    # Nobody answers the card: the wait ends on its short timeout.
    _use_config(monkeypatch, _model_on(timeout=0.05))

    result = gate.check_all_command_guards(COMMAND, "local")

    assert result["approved"] is False
    assert len(seen) == 1 and seen[0]["description"] == DESCRIPTION
    assert len(cards) == 1
    assert cards[0]["description"] == f"{DESCRIPTION}; {reason}"


def test_a_selected_transport_is_shown_the_reason_the_guardian_never_saw(monkeypatch, tmp_path):
    """A plugin approval transport reads the same text the built-in prompt does."""
    monkeypatch.setattr(approval_context, "_get_approval_transport_config", lambda: ("phone", None))
    requests: list = []
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: SimpleNamespace(
        get_approval_transport=lambda name: SimpleNamespace(
            present=lambda request: requests.append(request) or request.respond("deny"))))
    reason = _reason()
    seen = _guardian(monkeypatch)
    _score_low(monkeypatch, tmp_path)
    _use_config(monkeypatch, _model_on())

    result = gate.check_all_command_guards(COMMAND, "local", approval_callback=MagicMock(return_value="deny"))

    assert result["approved"] is False
    assert len(seen) == 1 and seen[0]["description"] == DESCRIPTION
    assert [request.description for request in requests] == [f"{DESCRIPTION}; {reason}"]


# --- Slash entry and locale text ------------------------------------------------------------------------

_EN = Path(__file__).resolve().parents[2] / "locales" / "en.yaml"


def _english() -> dict:
    return yaml.safe_load(_EN.read_text(encoding="utf-8"))


def test_the_slash_description_offers_only_the_gate_verbs_the_handler_answers():
    """This branch ships ``/gate``, so its slash entry names exactly the verbs the handler answers:
    ``ok``, ``wrong`` and ``status``; no ``cancel`` verb is offered anywhere a person reads."""
    from hermes_cli.commands import resolve_command

    gate_def = resolve_command("gate")
    assert gate_def is not None
    assert set(gate_def.subcommands) == {"ok", "wrong", "status"}
    assert "ok" in gate_def.description and "wrong" in gate_def.description
    assert "ok" in gate_def.args_hint and "wrong" in gate_def.args_hint
    assert "status" in gate_def.description
    for text in (gate_def.description, gate_def.args_hint):
        assert "cancel" not in text.lower()
    # The catalog a person reads the list from offers the same command.
    assert _english()["slash"]["gate"]["description"] == gate_def.description


def test_the_model_down_notice_claims_no_change_to_approvals():
    """Whether enforced or log-only, the notice of a silent model must not say approvals changed.

    In log-only mode approvals never leave the normal prompt, so a notice that they are "back to the
    normal prompt" would describe something that did not happen.
    """
    from approval.decision_model_notify import notice_model_down

    header, _, body = notice_model_down().partition("\n")
    assert header == "**Decision model: not answering**"
    assert "last 5 commands" in body
    assert "approvals are unchanged" in body.lower()
    assert "back to the normal prompt" not in body.lower()
