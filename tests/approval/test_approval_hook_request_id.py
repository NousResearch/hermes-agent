"""Approval observer correlation contract (upstream #149452)."""

import hashlib
import json
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from approval import context, gate, gateway_wait, prompt, smart
from tests.tools.test_approval_plugin_hooks import isolated_session as _isolated_session
from tools.file_tools_write_guards import _request_protected_instruction_approval

isolated_session = _isolated_session

_PRE = "pre_approval_request"
_POST = "post_approval_response"
_COMMAND = "rm -rf /tmp/approval-hook-request-id"


def _answer_once(*_args, **_kwargs):
    return "once"


@pytest.fixture
def cli_prompt(isolated_session, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(context, "_get_approval_transport_config", lambda: ("builtin", None))
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: _answer_once)
    return lambda: gate.check_all_command_guards(_COMMAND, "local", approval_callback=_answer_once)


@pytest.fixture
def hook_calls(monkeypatch):
    captured = []

    def invoke(name, **kwargs):
        if name in (_PRE, _POST):
            captured.append((name, kwargs))
        return []

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", invoke)
    return captured


def _matching_pair(calls):
    assert [name for name, _ in calls] == [_PRE, _POST]
    pre, post = (kwargs for _, kwargs in calls)
    assert re.fullmatch(r"[0-9a-f]{32}", pre["request_id"])
    assert re.fullmatch(r"[0-9a-f]{64}", pre["request_digest"])
    assert post["request_id"] == pre["request_id"]
    assert post["request_digest"] == pre["request_digest"]
    return pre


def _expected_digest(kwargs):
    canonical = json.dumps(
        {key: kwargs[key] for key in ("request_id", "command", "description", "pattern_key",
                                      "pattern_keys", "session_key", "surface")},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_cli_identity_matches_on_pre_and_post(cli_prompt, hook_calls):
    assert cli_prompt()["approved"] is True
    assert _matching_pair(hook_calls)["surface"] == "cli"


def test_two_cli_prompts_get_different_ids(cli_prompt, hook_calls):
    assert cli_prompt()["approved"] is True
    assert cli_prompt()["approved"] is True
    assert _matching_pair(hook_calls[:2])["request_id"] != _matching_pair(hook_calls[2:])["request_id"]


def test_identity_hashes_exactly_the_canonical_observer_fields():
    payload = dict(command="example café", description="a flagged command", pattern_key="rule",
                   pattern_keys=["rule", "second"], session_key="session", surface="cli")
    request_id = "a" * 32
    identity = context.approval_hook_identity(payload, request_id=request_id)
    assert identity == {"request_id": request_id,
                        "request_digest": _expected_digest({**payload, "request_id": request_id})}
    assert identity == context.approval_hook_identity({**payload, "turn_id": "other"}, request_id=request_id)
    changed = context.approval_hook_identity({**payload, "command": "different"}, request_id=request_id)
    assert changed["request_digest"] != identity["request_digest"]


def test_gateway_hook_id_is_the_client_prompt_id(cli_prompt, isolated_session, hook_calls, monkeypatch):
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    notified = []

    def notify(data):
        notified.append(data)
        gate.resolve_gateway_approval(isolated_session, "once")

    gate.register_gateway_notify(isolated_session, notify)
    try:
        assert cli_prompt()["approved"] is True
    finally:
        gate.unregister_gateway_notify(isolated_session)
    (client_prompt,) = notified
    assert _matching_pair(hook_calls)["request_id"] == client_prompt["request_id"]
    assert "request_digest" not in client_prompt


@pytest.mark.parametrize(("ending", "hook_choice"), [
    ("notify_failed", "notify_failed"), ("timeout", "timeout"), ("interrupted", "cancelled"),
])
def test_gateway_unsuccessful_endings_keep_identity(isolated_session, hook_calls, monkeypatch, ending, hook_choice):
    data = dict(command=_COMMAND, description="gateway prompt", pattern_key="test", pattern_keys=["test"])
    notified = []

    def notify(client_prompt):
        notified.append(client_prompt)
        if ending == "notify_failed":
            raise RuntimeError("notification unavailable")

    def poll(*_args, **_kwargs):
        assert ending != "notify_failed", "a failed notification must not wait for an answer"
        return ending

    monkeypatch.setattr(gateway_wait, "_poll_event", poll)
    gateway_wait._await_gateway_decision(isolated_session, notify, data)
    assert [kw.get("choice") for _, kw in hook_calls] == [None, hook_choice]
    pre = _matching_pair(hook_calls)
    (client_prompt,) = notified
    assert pre["request_id"] == client_prompt["request_id"]
    assert pre["request_digest"] == _expected_digest(pre)


def _run_coalesced(session_key, monkeypatch, leader_choice):
    leader_data = dict(command=_COMMAND, description="leader text", pattern_key="test", pattern_keys=["test"])
    hook_calls = []
    clients = []
    followers = []

    def invoke(name, **kwargs):
        if name in (_PRE, _POST):
            hook_calls.append((name, kwargs))
        if name == _PRE and kwargs.get("coalesced"):
            gate.resolve_gateway_approval(session_key, leader_choice)
        return []

    def notify(data):
        clients.append(data)
        if len(clients) == 1:
            # The leader stays queued until the follower's pre hook resolves it.
            followers.append(gateway_wait._await_gateway_decision(
                session_key, notify, {**leader_data, "description": "follower text"},
            ))
        else:
            gate.resolve_gateway_approval(session_key, "once")

    def poll(event, *_args, **_kwargs):
        assert event.is_set(), "the hook or notifier must have resolved the approval"
        return "set"

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", invoke)
    monkeypatch.setattr(gateway_wait, "_poll_event", poll)
    leader = gateway_wait._await_gateway_decision(session_key, notify, leader_data)
    assert leader["choice"] == leader_choice
    (follower,) = followers
    assert follower["choice"] == leader_choice
    return clients, hook_calls


def test_coalesced_follower_hooks_use_the_leaders_id(isolated_session, monkeypatch):
    (client,), hook_calls = _run_coalesced(isolated_session, monkeypatch, "session")
    follower = _matching_pair([(name, kw) for name, kw in hook_calls if kw.get("coalesced")])
    assert follower["request_id"] == client["request_id"]
    assert follower["description"] == "follower text"
    assert follower["request_digest"] == _expected_digest(follower)


def test_coalesced_once_has_no_post_and_follower_reprompts_with_new_id(isolated_session, monkeypatch):
    (leader, reprompt), hook_calls = _run_coalesced(isolated_session, monkeypatch, "once")
    assert [(name, kw["description"], kw.get("coalesced", False)) for name, kw in hook_calls] == [
        (_PRE, "leader text", False),
        (_PRE, "follower text", True),
        (_PRE, "follower text", False),
        (_POST, "follower text", False),
        (_POST, "leader text", False),
    ]
    _, coalesced_pre = hook_calls[1]
    leader_pre = _matching_pair([hook_calls[0], hook_calls[4]])
    follower_pre = _matching_pair(hook_calls[2:4])
    assert coalesced_pre["request_id"] == leader_pre["request_id"] == leader["request_id"]
    assert follower_pre["request_id"] == reprompt["request_id"] != leader["request_id"]
    assert follower_pre["request_digest"] == _expected_digest(follower_pre)


def test_mcp_elicitation_carries_identity(cli_prompt, hook_calls):
    assert prompt.request_elicitation_consent("Proceed?", "MCP consent") == "accept"
    assert _matching_pair(hook_calls)["surface"] == "mcp-elicitation"


def test_smart_carries_identity_for_the_redacted_payload(cli_prompt, hook_calls, monkeypatch):
    monkeypatch.setattr(context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(smart, "_smart_approve", lambda *_: "approve")
    monkeypatch.setattr("agent.redact.redact_sensitive_text", lambda _, *, force: "redacted")
    assert cli_prompt()["smart_approved"] is True
    pre = _matching_pair(hook_calls)
    assert pre["surface"] == "smart"
    assert pre["command"] == "redacted"
    assert pre["request_digest"] == _expected_digest(pre)


def test_protected_instruction_prompt_carries_identity(cli_prompt, hook_calls):
    assert _request_protected_instruction_approval(["AGENTS.md"]) is None
    assert _matching_pair(hook_calls)["pattern_key"] == "protected_instruction_file"


def test_transport_hooks_keep_the_approval_request_identity(cli_prompt, hook_calls, monkeypatch):
    requests = []

    def present(request):
        requests.append(request)
        return request.respond("once")

    monkeypatch.setattr(context, "_get_approval_transport_config", lambda: ("test-transport", None))
    manager = SimpleNamespace(get_approval_transport=lambda _: SimpleNamespace(present=present))
    monkeypatch.setattr(prompt, "get_plugin_manager", lambda: manager)
    assert cli_prompt()["approved"] is True
    (request,) = requests
    pre = _matching_pair(hook_calls)
    assert pre["surface"] == "transport:test-transport"
    assert pre["request_id"] == request.request_id
    assert pre["request_digest"] == request.digest


def test_identity_hash_failure_does_not_break_approval(cli_prompt, hook_calls, monkeypatch):
    sha256 = Mock(side_effect=RuntimeError("hash unavailable"))
    monkeypatch.setattr(context, "hashlib", SimpleNamespace(sha256=sha256))
    assert cli_prompt()["approved"] is True
    sha256.assert_called_once()
    assert [name for name, _ in hook_calls] == [_PRE, _POST]
    pre, post = (kwargs for _, kwargs in hook_calls)
    assert post["choice"] == "once"
    assert re.fullmatch(r"[0-9a-f]{32}", pre["request_id"])
    assert pre["request_id"] == post["request_id"]
    assert all("request_digest" not in kwargs for _, kwargs in hook_calls)


def test_id_generation_failure_omits_both_fields_but_keeps_approval(cli_prompt, hook_calls, monkeypatch):
    uuid4 = Mock(side_effect=RuntimeError("UUID unavailable"))
    monkeypatch.setattr(context, "uuid", SimpleNamespace(uuid4=uuid4))
    assert cli_prompt()["approved"] is True
    uuid4.assert_called_once()
    assert [name for name, _ in hook_calls] == [_PRE, _POST]
    assert hook_calls[1][1]["choice"] == "once"
    for _, kwargs in hook_calls:
        assert "request_id" not in kwargs
        assert "request_digest" not in kwargs
