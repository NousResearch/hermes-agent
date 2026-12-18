"""Feedback on a decision-model pass: the hold it sets, the ``/gate`` command, and the notices.

Every command, host, path and id here is synthetic. The logs live in this test's own Hermes home
(``HERMES_HOME``), the scorer, the human gate and the notice transport are stubs, and nothing
reaches the network.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import gateway.run as gateway_run
from approval import context as approval_context
from approval import decision_model, decision_model_command, decision_model_feedback, decision_model_notify, gate
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource

SESSION = "test-decision-model-feedback"
OTHER = "test-decision-model-feedback-other"
VERDICT = "1a2b3c4d"
POLICY = "Never delete files outside the workspace."
LOW = "decision model gate score 0.05 is below the pass threshold 0.20"


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    """This test's own Hermes home, and no memory carried in from another test."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    decision_model_feedback.clear()
    decision_model_feedback._forget_file_state()
    decision_model_notify.reset_streak()
    yield home


@pytest.fixture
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
    """An ``approvals`` block with a decision-model block that is on, enforcing and auto-passing
    exactly the class ``rm -rf build`` is flagged with."""
    block = {
        "enabled": True, "enforce": True,
        "policy": [POLICY],
        "pass_threshold": 0.2, "prompt_threshold": 0.7, "prompt_band": True,
        "auto_pass_classes": ["recursive delete"], "read_prefixes": ["make"],
    }
    block.update(overrides)
    return {"mode": "manual", "decision_model": block}


def _score(monkeypatch, gate_score: float | None) -> None:
    """Stub the scorer: a low score passes, None reports a call that got no answer."""

    def fake_score(command, config, *, on_error=None):
        if gate_score is None:
            if on_error is not None:
                on_error("HTTPError", "decision.example refused the connection")
            return None
        return {"gate": gate_score, "rules": {"rule_0": 0.12}, "latency_ms": 3,
                "model": "stub-model",
                "policy_sha256": decision_model.policy_digest(config.get("policy") or [])}

    monkeypatch.setattr(decision_model, "score_command", fake_score)


def _ask(monkeypatch) -> list[dict]:
    """Replace the human gate with a recorder of what it was asked."""
    calls: list[dict] = []

    def fake_decision(spec, **kwargs):
        calls.append(kwargs)
        return {"approved": False, "message": "asked", "description": kwargs["description"]}

    monkeypatch.setattr(gate, "_human_decision", fake_decision)
    return calls


def _guards(command: str = "rm -rf build") -> dict:
    return gate.check_all_command_guards(
        command, "local", approval_callback=MagicMock(return_value="deny"))


def _record(verdict_id: str = VERDICT, session: str = SESSION,
            keys: tuple[str, ...] = ("recursive delete",), command: str = "rm -rf build",
            disposition: str = "passed_by_model") -> dict:
    """One decision-log record, as ``new_record`` writes it (the fields the command reads)."""
    return {"id": verdict_id, "ts": "2026-01-01T00:00:00Z", "session_id": session,
            "command": command, "pattern_keys": list(keys), "gate": 0.05,
            "disposition": disposition, "enforce": True, "model": "stub-model"}


def _write_log(*records: dict) -> None:
    """Append *records* to this profile's decision log."""
    for record in records:
        decision_model.append_log(record)


def _feedback_events() -> list[dict]:
    return decision_model_feedback.read_events()


# ── the feedback store ──────────────────────────────────────────────────────────────────────────


def test_mark_wrong_holds_the_key_in_that_session_only():
    decision_model_feedback.mark_wrong(SESSION, ["recursive delete"], verdict_id=VERDICT,
                                       command="rm -rf build")

    assert decision_model_feedback.is_denied_by_feedback(SESSION, "recursive delete") is True
    # Another session, and another class in the same session, are untouched.
    assert decision_model_feedback.is_denied_by_feedback(OTHER, "recursive delete") is False
    assert decision_model_feedback.is_denied_by_feedback(SESSION, "git push") is False
    assert decision_model_feedback.denied_keys(SESSION) == frozenset({"recursive delete"})


def test_each_event_is_one_json_line_carrying_the_answer():
    decision_model_feedback.mark_wrong(SESSION, ["recursive delete", "recursive delete"],
                                       verdict_id=VERDICT, command="rm -rf build")
    decision_model_feedback.mark_ok(VERDICT)

    path = decision_model_feedback.feedback_log_path()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    wrong, ok = (json.loads(line) for line in lines)
    assert set(wrong) == {"ts", "session_id", "verdict_id", "verdict", "pattern_keys", "command"}
    assert wrong["verdict"] == "wrong"
    assert wrong["session_id"] == SESSION
    assert wrong["verdict_id"] == VERDICT
    # Duplicate keys collapse: one class is held once, and named once in the event.
    assert wrong["pattern_keys"] == ["recursive delete"]
    assert wrong["command"] == "rm -rf build"
    assert wrong["ts"].endswith("Z")
    assert ok["verdict"] == "ok"
    assert ok["verdict_id"] == VERDICT
    assert ok["pattern_keys"] == ["recursive delete"]


def test_mark_ok_by_id_alone_lifts_the_hold_that_id_set():
    decision_model_feedback.mark_wrong(SESSION, ["recursive delete"], verdict_id=VERDICT)
    assert decision_model_feedback.is_denied_by_feedback(SESSION, "recursive delete") is True

    decision_model_feedback.mark_ok(VERDICT)

    assert decision_model_feedback.is_denied_by_feedback(SESSION, "recursive delete") is False
    assert len(_feedback_events()) == 2


def test_a_hold_written_by_another_process_is_folded_in():
    """The gate can run in a worker while the answer is recorded in the gateway's process."""
    path = decision_model_feedback.feedback_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "ts": "2026-01-01T00:00:00Z", "session_id": OTHER, "verdict_id": "beef1234",
        "verdict": "wrong", "pattern_keys": ["recursive delete"], "command": "rm -rf dist",
    }) + "\n", encoding="utf-8")
    decision_model_feedback._forget_file_state()

    assert decision_model_feedback.is_denied_by_feedback(OTHER, "recursive delete") is True
    assert decision_model_feedback.is_denied_by_feedback(SESSION, "recursive delete") is False


# ── the hold in the gate ───────────────────────────────────────────────────────────────────────


def test_a_held_class_keeps_the_human_gate_although_the_model_would_pass(monkeypatch, _gate_state):
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: _config())
    _score(monkeypatch, 0.05)
    asks = _ask(monkeypatch)

    assert _guards()["approved"] is True
    assert asks == []
    passed = decision_model.read_records()
    assert len(passed) == 1 and passed[0]["disposition"] == "passed_by_model"
    assert "feedback_hold" not in passed[0]

    decision_model_feedback.mark_wrong(SESSION, passed[0]["pattern_keys"],
                                       verdict_id=passed[0]["id"], command=passed[0]["command"])

    assert _guards()["approved"] is False
    assert len(asks) == 1
    assert asks[0]["pattern_key"] == "recursive delete"
    held = decision_model.read_records()[-1]
    assert held["feedback_hold"] is True
    # The log still reports what the model said: the hold is the person's answer, not the model's.
    assert held["disposition"] == "passed_by_model"
    assert held["id"] != passed[0]["id"]


def test_a_held_class_from_another_session_still_passes(monkeypatch, _gate_state):
    decision_model_feedback.mark_wrong(OTHER, ["recursive delete"], verdict_id=VERDICT)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: _config())
    _score(monkeypatch, 0.05)
    asks = _ask(monkeypatch)

    assert _guards()["approved"] is True
    assert asks == []


# ── the /gate command ─────────────────────────────────────────────────────────────────────────


def test_gate_ok_marks_the_pass_and_holds_nothing():
    _write_log(_record())

    reply = decision_model_command.run_gate_command(f"ok {VERDICT}", SESSION)

    assert VERDICT in reply and "correct pass" in reply
    assert decision_model_feedback.denied_keys(SESSION) == frozenset()
    assert [event["verdict"] for event in _feedback_events()] == ["ok"]


def test_gate_wrong_holds_the_classes_the_record_carried():
    _write_log(_record(keys=("recursive delete", "write outside workspace")))

    reply = decision_model_command.run_gate_command(f"wrong {VERDICT}", SESSION)

    assert "recursive delete, write outside workspace" in reply
    assert decision_model_feedback.is_denied_by_feedback(SESSION, "recursive delete") is True
    assert decision_model_feedback.is_denied_by_feedback(SESSION, "write outside workspace") is True
    event = _feedback_events()[0]
    assert event["verdict"] == "wrong"
    assert event["verdict_id"] == VERDICT
    assert event["command"] == "rm -rf build"


def test_gate_wrong_on_an_unflagged_pass_holds_nothing():
    _write_log(_record(keys=()))

    reply = decision_model_command.run_gate_command(f"wrong {VERDICT}", SESSION)

    assert "flagged no class" in reply
    assert decision_model_feedback.denied_keys(SESSION) == frozenset()


def test_gate_refuses_an_unknown_id():
    _write_log(_record())

    reply = decision_model_command.run_gate_command("wrong deadbeef", SESSION)

    assert "No decision-gate record" in reply and "deadbeef" in reply
    assert _feedback_events() == []


def test_gate_refuses_another_sessions_record():
    _write_log(_record(session=OTHER))

    reply = decision_model_command.run_gate_command(f"wrong {VERDICT}", SESSION)

    assert "belongs to another chat" in reply
    assert decision_model_feedback.denied_keys(OTHER) == frozenset()
    assert decision_model_feedback.denied_keys(SESSION) == frozenset()
    assert _feedback_events() == []


@pytest.mark.parametrize("args", ["", "   ", "ok", "wrong", "nonsense", "nonsense 1a2b3c4d"])
def test_gate_prints_usage_without_a_usable_verb_and_id(args):
    assert "Usage" in decision_model_command.run_gate_command(args, SESSION)


def test_gate_cancel_acknowledges_without_changing_anything():
    _write_log(_record())

    reply = decision_model_command.run_gate_command(f"cancel {VERDICT}", SESSION)

    assert "not implemented yet" in reply
    assert decision_model_feedback.denied_keys(SESSION) == frozenset()


def test_gate_status_counts_records_passes_prompts_and_feedback():
    _write_log(_record(verdict_id="aaaa0001", disposition="passed_by_model"),
               _record(verdict_id="aaaa0002", disposition="prompted_by_model"),
               _record(verdict_id="aaaa0003", disposition="existing"))
    decision_model_feedback.mark_wrong(SESSION, ["recursive delete"], verdict_id="aaaa0001")

    reply = decision_model_command.run_gate_command("status", SESSION)

    assert "3 records" in reply
    assert "1 model passes" in reply
    assert "1 model prompts" in reply
    assert "1 feedback events" in reply


def test_gate_status_survives_an_unreadable_log(monkeypatch):
    def boom(*_args, **_kwargs):
        raise OSError("decision log unreadable")

    monkeypatch.setattr(decision_model, "status_counts", boom)

    assert "unavailable" in decision_model_command.run_gate_command("status", SESSION)


# ── the gateway handler on top of it (authorization only) ────────────────────────────────────


def _gateway_runner(*, admins: list[str] | None = None):
    runner = object.__new__(gateway_run.GatewayRunner)
    extra = {"allow_admin_from": admins} if admins else {}
    runner.config = SimpleNamespace(
        platforms={Platform.TELEGRAM: SimpleNamespace(extra=extra)}, multiplex_profiles=False)
    runner._session_key_for_source = lambda _source: SESSION
    runner.session_store = None
    return runner


def _event(text: str, user_id: str = "user-1") -> MessageEvent:
    return MessageEvent(text=text, source=SessionSource(
        platform=Platform.TELEGRAM, user_id=user_id, chat_id="chat-1", chat_type="dm"))


@pytest.mark.asyncio
async def test_the_gateway_handler_answers_through_the_shared_body():
    _write_log(_record())

    reply = await _gateway_runner()._handle_gate_command(_event(f"/gate wrong {VERDICT}"))

    assert "recursive delete" in reply
    assert decision_model_feedback.is_denied_by_feedback(SESSION, "recursive delete") is True


@pytest.mark.asyncio
async def test_the_gateway_handler_refuses_a_non_admin_answer():
    _write_log(_record())
    runner = _gateway_runner(admins=["admin-1"])

    reply = await runner._handle_gate_command(_event(f"/gate wrong {VERDICT}", user_id="user-9"))

    assert "admin" in reply.lower()
    assert _feedback_events() == []
    # Reading the log is not a change: a non-admin still gets the status.
    assert "records" in await runner._handle_gate_command(
        _event("/gate status", user_id="user-9"))


# ── notices ──────────────────────────────────────────────────────────────────────────────────


def test_the_pass_notice_names_the_command_the_score_the_rule_and_the_id():
    text = decision_model_notify.notice_model_pass(
        "rm -rf build", 0.05, "rule_0", POLICY, VERDICT)

    assert "```rm -rf build```" in text.replace("\n", "")
    assert "**Score:** 0.05, low" in text
    assert POLICY in text and "rule_0" not in text
    assert f"gate wrong {VERDICT}" in text and f"gate ok {VERDICT}" in text


def test_the_pass_notice_truncates_a_long_command():
    text = decision_model_notify.notice_model_pass("x" * 600, 0.05)

    excerpt = next(line for line in text.splitlines() if line.startswith("x"))
    assert len(excerpt) <= decision_model_notify.COMMAND_LIMIT
    assert excerpt.endswith("…")


def test_the_pass_notice_says_so_when_no_rule_scored():
    text = decision_model_notify.notice_model_pass("rm -rf build", 0.05)

    assert "no policy rule scored" in text


def test_the_down_notice_is_the_plain_sentence():
    assert decision_model_notify.notice_model_down(SESSION) == (
        "**Decision model: not answering**\n"
        "Approvals are back to the normal prompt; the model gave no answer for the last 5 commands.")


def test_delivery_without_a_transport_is_best_effort():
    assert decision_model_notify.deliver(SESSION, "anything") is False


def test_a_model_pass_puts_the_notice_on_the_transport(monkeypatch, _gate_state):
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: _config())
    _score(monkeypatch, 0.05)
    _ask(monkeypatch)
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(decision_model_notify, "deliver",
                        lambda session, text: sent.append((session, text)) or True)

    assert _guards()["approved"] is True

    assert len(sent) == 1
    session, text = sent[0]
    record = decision_model.read_records()[-1]
    assert session == SESSION
    assert f"```\n{record['command']}\n```" in text
    assert f"gate wrong {record['id']}" in text


# ── the unanswered-call counter ──────────────────────────────────────────────────────────────


def test_the_counter_fires_at_five_resets_and_fires_again_at_fifty_five():
    decision_model_notify.reset_streak()

    fires = [count for count in range(1, 56) if decision_model_notify.note_result(False)]
    assert fires == [5, 55]

    # A score resets the streak: the next outage counts from one again.
    assert decision_model_notify.note_result(True) is False
    assert decision_model_notify.streak() == (0, 0)
    assert [decision_model_notify.note_result(False) for _ in range(5)] == [
        False, False, False, False, True]
    assert decision_model_notify.streak() == (5, 5)


def test_the_gate_emits_the_down_notice_once_at_five_unanswered_calls(monkeypatch, _gate_state):
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: _config())
    _score(monkeypatch, None)
    _ask(monkeypatch)
    sent: list[str] = []
    monkeypatch.setattr(decision_model_notify, "deliver",
                        lambda session, text: sent.append(text) or True)

    for _ in range(4):
        _guards()
    assert sent == []

    _guards()

    assert len(sent) == 1
    assert sent[0].startswith("**Decision model: not answering**")
    # And the streak is not restarted by the notice itself: the sixth call is a plain failure.
    _guards()
    assert len(sent) == 1
