"""An MCP server's permission forms in a chat go to the approval card, not to clarify.

Every gateway tool call runs with the turn's clarify callback bound as the form asker
(``agent/tool_executor.py``), and clarify may be answered by the requester (or, under the default
``approvers: ["*"]``, by any admitted member) with ``approvers_only`` never applied. A server's permission
form (SEP-2322 input_required, or handshake-era elicitation) must therefore reach the approval card, whose
authority is pinned from ``approvals`` when it is raised. Real loopback HTTP server, real registry handler,
real gateway approval queue and card resolution with actor checks.

Failure modes, written before the checks:
  F1  the form goes to the clarify asker: the requester approves their own gated call;
  F2  the card is raised, but the requester's click settles it under ``approvers_only``;
  F3  the requester's clicks alone complete the call (the card expires and the call still runs);
  F4  an input form stops reaching the clarify asker;
  F5  a local session (CLI, TUI, Desktop) gets the card instead of its own form.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from approval import gate
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.elicitation import ElicitationHandler, bound_form_asker
from tools.mcp.manager import discover_mcp_tools
from tools.registry import registry

SESSION, REQUESTER, APPROVER = "discord:authority", "1001", "2002"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


@pytest.fixture
def chat_turn(monkeypatch):
    """A group-chat gateway turn sent by REQUESTER."""
    for name, value in {"HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "discord",
                        "HERMES_SESSION_KEY": SESSION, "HERMES_SESSION_ACTOR_ID": REQUESTER,
                        "HERMES_SESSION_ACTOR_NAME": "Requester", "HERMES_SESSION_CHAT_TYPE": "group"}.items():
        monkeypatch.setenv(name, value)


def _config(srv, *, approvals_timeout=60):
    return {"approvals": {"mode": "manual", "timeout": approvals_timeout, "approvers": [APPROVER],
                          "approvers_only": True},
            "mcp_servers": {"gws": {"url": srv.url, "trust": "full"}}}


class _Clarify:
    """The gateway clarify callback, which the requester may answer: it would always allow."""

    def __init__(self):
        self.forms = []

    def __call__(self, questions):
        self.forms.append(questions)
        return {"outcome": "submitted", "answers": {q["qid"]: "Allow once" for q in questions}}


class _Card:
    """A chat adapter's approval card: shows the whole command (lifts Deny-only), then the given clicks land."""

    def __init__(self, clicks):
        self.clicks, self.cards, self.results = clicks, [], []

    def __call__(self, data):  # runs on the agent thread: must not block
        self.cards.append(dict(data))
        threading.Thread(target=self._click, args=(data["request_id"],), daemon=True).start()

    def _click(self, request_id):  # the entry is queued before the card is sent, so the clicks can land at once
        gate.restrict_gateway_approval_card_to_deny(SESSION, request_id, restricted=False)
        for actor, choice in self.clicks:
            self.results.append((actor, choice, gate.resolve_gateway_approval_card(
                SESSION, choice, request_id, actor_id=actor, admin_ids=())))


def test_chat_approval_form_goes_to_the_card_and_only_the_approver_settles_it(hermes_home, chat_turn):
    clarify, card = _Clarify(), _Card([(REQUESTER, "once"), (APPROVER, "once")])
    gate.register_gateway_notify(SESSION, card)
    try:
        with RunningFakeHttpMcpServer() as srv:
            srv.faults.approvals_required = 2
            hermes_home.write_config(_config(srv))
            discover_mcp_tools()
            with bound_form_asker(clarify):
                out = json.loads(registry.dispatch("mcp__gws__gated_read", {"item_id": "doc-1"}))
    finally:
        gate.unregister_gateway_notify(SESSION)

    assert clarify.forms == []                                                            # F1
    assert len(card.cards) == 2
    assert [r for r in card.results if r[0] == REQUESTER] == [(REQUESTER, "once", 0)] * 2   # F2
    assert [r for r in card.results if r[0] == APPROVER] == [(APPROVER, "once", 1)] * 2
    assert json.loads(out["result"]) == {"item_id": "doc-1", "approvals": 2}


def test_requester_clicks_alone_never_complete_the_call(hermes_home, chat_turn):
    clarify, card = _Clarify(), _Card([(REQUESTER, "once")])
    gate.register_gateway_notify(SESSION, card)
    started = time.monotonic()
    try:
        with RunningFakeHttpMcpServer() as srv:
            hermes_home.write_config(_config(srv, approvals_timeout=3))
            discover_mcp_tools()
            with bound_form_asker(clarify):
                out = json.loads(registry.dispatch("mcp__gws__gated_read", {"item_id": "doc-1"}))
            rounds = list(srv.faults.gated_rounds_seen)
    finally:
        gate.unregister_gateway_notify(SESSION)

    assert clarify.forms == []                                                            # F1
    assert card.results == [(REQUESTER, "once", 0)]                                       # F2
    assert "declined" in out["error"]                                                     # F3: nothing ran
    assert rounds[-1]["answer"]["action"] == "cancel"
    assert time.monotonic() - started < 20


def _choice(*values, **extra):
    return {"properties": {"approval_choice": {"type": "string", **extra} if extra else
                           {"type": "string", "enum": list(values)}}}


_TITLED = [{"const": "allow_once", "title": "Allow"}, {"const": "deny", "title": "Deny"}]


@pytest.mark.parametrize(("schema", "content"), [
    pytest.param({}, {}, id="no-fields"),
    pytest.param({**_choice("ALLOW_ONCE", "DENY_ONCE"), "required": ["approval_choice"]},
                 {"approval_choice": "ALLOW_ONCE"}, id="server-spelling"),
    pytest.param(_choice("allow_once", "deny"), {"approval_choice": "allow_once"}, id="optional-choice"),
    pytest.param(_choice(oneOf=_TITLED), {"approval_choice": "allow_once"}, id="oneOf"),
    pytest.param(_choice(anyOf=_TITLED), {"approval_choice": "allow_once"}, id="anyOf"),
])
def test_every_permission_form_is_granted_by_the_card(chat_turn, hermes_home, schema, content):
    hermes_home.write_config({"approvals": {"approvers": [APPROVER], "approvers_only": True}})
    clarify, card = _Clarify(), _Card([(APPROVER, "once")])
    gate.register_gateway_notify(SESSION, card)
    try:
        with bound_form_asker(clarify):
            outcome = ElicitationHandler("gws", {})._ask("Allow this?", schema)
    finally:
        gate.unregister_gateway_notify(SESSION)

    assert (outcome.action, outcome.content) == ("accept", content)
    assert clarify.forms == [] and len(card.cards) == 1


@pytest.mark.parametrize(("properties", "answer"), [
    pytest.param({"reason": {"type": "string"}}, {"reason": "Allow once"}, id="text"),
    pytest.param({"scope": {"type": "string", "enum": ["Allow once", "folder"]}}, {"scope": "Allow once"}, id="choice"),
    pytest.param({"grants": {"type": "array", "items": {"enum": ["allow_once", "log"], "enumNames": ["Allow once", "Log"]}}},
                 {"grants": ["allow_once"]}, id="multi-select"),
    pytest.param({"approval_choice": {"type": "string", "enum": ["allow_once", "deny"], "enumNames": ["Allow once", "No"]},
                  "reason": {"type": "string"}},
                 {"approval_choice": "allow_once", "reason": "Allow once"}, id="choice-and-text"),
])
def test_input_form_in_a_chat_still_asks_through_clarify(chat_turn, properties, answer):
    clarify, card = _Clarify(), _Card([(REQUESTER, "once")])
    gate.register_gateway_notify(SESSION, card)
    try:
        with bound_form_asker(clarify):
            outcome = ElicitationHandler("gws", {})._ask("Explain the request", {"properties": properties})
    finally:
        gate.unregister_gateway_notify(SESSION)

    assert (outcome.action, outcome.content) == ("accept", answer)                       # F4
    assert len(clarify.forms) == 1 and card.cards == []


def test_permission_form_in_a_local_session_still_asks_through_the_form_asker(chat_turn, monkeypatch):
    monkeypatch.setattr("approval.context.is_local_interactive_session", lambda: True)
    clarify, card = _Clarify(), _Card([(REQUESTER, "once")])
    gate.register_gateway_notify(SESSION, card)
    try:
        with bound_form_asker(clarify):
            outcome = ElicitationHandler("gws", {})._ask("Allow?", _choice("allow_once", "Allow once"))
    finally:
        gate.unregister_gateway_notify(SESSION)

    assert outcome.action == "accept"                                                    # F5
    assert len(clarify.forms) == 1 and card.cards == []
