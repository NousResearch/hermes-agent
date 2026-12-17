"""An expired approval can still become a rule for next time, without running the expired action.

The approval wait times out unanswered and the command is refused. Saving the rule it proposed
(``approval.save_rule``) writes this profile's ``command_allowlist`` entry and nothing else: the old
tool result stays a refusal, a late answer to the old request is still rejected, the record cannot
be spent twice, and the next matching command runs under the new rule without a prompt.
"""
import threading

import pytest

from approval import context as approval_context
from approval import gate
from tui_gateway import server

SESSION_KEY = "expired-rule-fixture"
SID = "sid-expired-rule"


@pytest.fixture
def gateway_session(monkeypatch):
    gate._gateway_queues.clear()
    gate._gateway_notify_cbs.clear()
    gate._session_approved.clear()
    gate.clear_session(SESSION_KEY)
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 1})
    ready = threading.Event()
    ready.set()
    with server._sessions_lock:
        server._sessions[SID] = {"agent": object(), "agent_ready": ready, "session_key": SESSION_KEY,
                                 "history": []}
    gate.load_permanent_allowlist()
    yield
    with server._sessions_lock:
        server._sessions.pop(SID, None)
    gate.clear_session(SESSION_KEY)
    gate._gateway_queues.clear()
    gate._gateway_notify_cbs.clear()
    gate._permanent_approved.clear()
    gate._permanent_baseline_by_home.clear()


def _rpc(method, **params):
    return server.handle_request({"id": "t", "method": method, "params": {"session_id": SID, **params}})


def _expire(command):
    prompts = []
    gate.register_gateway_notify(SESSION_KEY, prompts.append)
    result = gate.check_all_command_guards(command, "local")  # nobody answers: times out
    assert result["approved"] is False and result["outcome"] == "timeout"
    assert len(prompts) == 1
    return prompts[0], result


def _saved_rules():
    from hermes_cli.config import load_config
    return set(load_config().get("command_allowlist") or [])


def test_expired_card_saves_its_rule_without_reviving_the_action(gateway_session):
    prompt, refused = _expire("rm -rf build/")
    proposal = prompt["rule_proposal"]
    assert proposal == {"kind": "command_patterns", "scope": "profile", "pattern_keys": prompt["pattern_keys"]}
    request_id = prompt["request_id"]

    # A late answer to the expired request is refused and saves nothing.
    assert _rpc("approval.respond", choice="always", request_id=request_id)["result"] == {"resolved": 0}
    assert not _saved_rules() & set(proposal["pattern_keys"])

    saved = _rpc("approval.save_rule", request_id=request_id)["result"]
    assert saved == {"status": "saved", "pattern_keys": proposal["pattern_keys"]}
    assert set(proposal["pattern_keys"]) <= _saved_rules()
    assert refused["approved"] is False  # the expired call stays refused
    assert _rpc("approval.save_rule", request_id=request_id)["result"]["status"] == "already_saved"

    # The next matching request resolves under the new rule: no prompt.
    gate.register_gateway_notify(SESSION_KEY, lambda data: pytest.fail("prompted again"))
    assert gate.check_all_command_guards("rm -rf dist/", "local")["approved"] is True


def test_no_rule_offered_for_a_one_run_class_or_from_another_session(gateway_session):
    prompt, _ = _expire("rm -rf build/")
    other = "sid-other-session"
    with server._sessions_lock:
        server._sessions[other] = dict(server._sessions[SID], session_key="another-chat")
    try:
        result = server.handle_request({"id": "t", "method": "approval.save_rule",
                                        "params": {"session_id": other, "request_id": prompt["request_id"]}})
    finally:
        with server._sessions_lock:
            server._sessions.pop(other, None)
    assert result["result"]["status"] == "unknown"

    # A command the scanner could not read to the end is one run only: nothing to save.
    from approval.detection.patterns import _SCAN_INCOMPLETE_DESCRIPTION
    from approval.expired_rules import rule_proposal
    assert rule_proposal(["recursive delete", _SCAN_INCOMPLETE_DESCRIPTION], allow_permanent=True) is None
    assert rule_proposal(["recursive delete"], allow_permanent=False) is None
    assert _rpc("approval.save_rule", request_id="never-issued")["result"]["status"] == "unknown"
