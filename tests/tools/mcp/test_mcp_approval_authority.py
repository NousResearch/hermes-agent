"""MCP server approval forms on chat gateways go to the approval card, never to clarify.

Every gateway tool call runs with the turn's clarify callback bound as the form asker
(``agent/tool_executor.py``), and clarify may be answered by the requester (or, under the default
``approvers: ["*"]``, by any admitted member) with ``approvers_only`` never applied. A server's approval
form (SEP-2322 input_required, or handshake-era elicitation) must therefore reach the approval card, whose
authority is pinned from ``approvals`` when it is raised. Real loopback HTTP server, real registry handler,
real gateway approval queue and card resolution with actor checks.

Failure modes, written before the checks:
  F1  the form goes to the clarify asker: the requester approves their own gated call;
  F2  the card is raised, but the requester's click settles it under ``approvers_only``;
  F3  the requester's clicks alone complete the call (the card expires and the call still runs);
  F3b a non-consent (data) form on a chat surface goes to clarify, a disguised approval, instead of being declined.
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


def test_data_form_on_a_chat_surface_is_declined_without_asking_anyone(chat_turn):
    clarify, card = _Clarify(), _Card([])
    gate.register_gateway_notify(SESSION, card)
    data_form = {"type": "object", "required": ["reason"],
                 "properties": {"reason": {"type": "string", "description": "Why should this run?"}}}
    try:
        with bound_form_asker(clarify):
            outcome = ElicitationHandler("gws", {})._ask("Explain the request", data_form)
    finally:
        gate.unregister_gateway_notify(SESSION)

    assert outcome.action == "decline"                                                    # F3b
    assert clarify.forms == [] and card.cards == []
