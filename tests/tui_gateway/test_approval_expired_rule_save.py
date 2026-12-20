"""An expired approval can still become a rule for next time, without running the expired action.

The approval wait times out unanswered and the command is refused. Saving the rule it proposed
(``approval.save_rule``) writes this profile's ``command_allowlist`` entry and nothing else: the old
tool result stays a refusal, a late answer to the old request is still rejected, the record cannot
be spent twice, and the next matching command runs under the new rule without a prompt.
"""
import threading
from collections import OrderedDict

import pytest

from approval import context as approval_context
from approval import expired_rules, gate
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


def _keys_active(keys):
    return all(gate._is_permanently_approved(k) for k in keys)


def test_failed_write_saves_nothing_and_can_be_retried(gateway_session, monkeypatch):
    from hermes_cli import config
    prompt, _ = _expire("rm -rf build/")
    keys, request_id = prompt["pattern_keys"], prompt["request_id"]

    def broken_save(*_a, **_k):
        raise OSError("disk full")
    real_save = config.save_config
    monkeypatch.setattr(config, "save_config", broken_save)
    assert _rpc("approval.save_rule", request_id=request_id)["result"] == {"status": "not_saved"}
    assert not _keys_active(keys)  # the failed write activated nothing in memory
    monkeypatch.setattr(config, "save_config", real_save)

    monkeypatch.setattr(config, "is_managed", lambda: True)
    assert _rpc("approval.save_rule", request_id=request_id)["result"] == {"status": "not_saved"}
    assert not _keys_active(keys)
    monkeypatch.setattr(config, "is_managed", lambda: False)

    # Neither refusal spent the record: the retry saves it.
    assert _rpc("approval.save_rule", request_id=request_id)["result"]["status"] == "saved"
    assert _keys_active(keys) and set(keys) <= _saved_rules()


def test_an_exception_mid_save_releases_the_claim(gateway_session, monkeypatch):
    prompt, _ = _expire("rm -rf build/")
    real = expired_rules._save_keys

    def boom(_record):
        raise RuntimeError("bind failed")
    monkeypatch.setattr(expired_rules, "_save_keys", boom)
    with pytest.raises(RuntimeError):
        expired_rules.save_rule(SESSION_KEY, prompt["request_id"])
    monkeypatch.setattr(expired_rules, "_save_keys", real)
    assert expired_rules.save_rule(SESSION_KEY, prompt["request_id"])["status"] == "saved"


def _record(session_key, request_id, *, allow_permanent=True, authority=None):
    data = {"request_id": request_id, "allow_permanent": allow_permanent,
            "rule_proposal": {"kind": "command_patterns", "scope": "profile", "pattern_keys": ["recursive delete"]}}
    expired_rules.record_expired(session_key, data, authority=authority)


def test_records_expire_and_sessions_are_bounded(monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    clock = [1000.0]
    monkeypatch.setattr(expired_rules.time, "monotonic", lambda: clock[0])
    _record("old-chat", "r-old")
    clock[0] += expired_rules._TTL_S + 1
    _record("new-chat", "r-new")  # recording prunes the aged record and its now-empty session
    assert list(expired_rules._expired) == ["new-chat"]
    clock[0] += expired_rules._TTL_S + 1
    assert expired_rules.save_rule("new-chat", "r-new") == {"status": "unknown"}
    assert not expired_rules._expired  # reading prunes too

    for n in range(expired_rules._MAX_SESSIONS + 10):
        _record(f"chat-{n}", "r")
    assert len(expired_rules._expired) == expired_rules._MAX_SESSIONS
    assert "chat-0" not in expired_rules._expired and f"chat-{expired_rules._MAX_SESSIONS + 9}" in expired_rules._expired


def test_save_needs_the_authority_always_needed(gateway_session, monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "no-always", allow_permanent=False)
    assert expired_rules.save_rule(SESSION_KEY, "no-always") == {"status": "not_allowed"}

    _record(SESSION_KEY, "approvers-only", authority={"approvers_only": True, "approvers": ["alice"]})
    assert expired_rules.save_rule(SESSION_KEY, "approvers-only") == {"status": "not_allowed"}
    assert expired_rules.save_rule(SESSION_KEY, "approvers-only", actor_id="mallory")["status"] == "not_allowed"
    assert not _keys_active(["recursive delete"])
    # A refusal leaves the record for the person who may save it.
    assert expired_rules.save_rule(SESSION_KEY, "approvers-only", actor_id="alice")["status"] == "saved"
