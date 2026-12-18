"""An MCP approval card lives exactly as long as the tool call that raised it.

A server's approval form (SEP-2322 input_required) is shown on the gateway approval card. The form is
answered on a worker thread, so when the call ends first (interrupt, deadline, reconnect) nothing used to
withdraw the card: it stayed answerable, and a late click was acknowledged although nothing could use it.
The card's window was also ``approvals.timeout`` while the form itself gave up after ``elicitation.timeout``.
Real loopback HTTP server, real registry handler, real gateway approval queue.

Failure modes, written before the checks:
  F4  the card outlives the call that asked: still pending after the call ended, and a late click resolves it;
  F4b an answer that lands after the call ended is sent to the server as consent (a continuation nobody awaits);
  F5  the card waits ``approvals.timeout`` instead of the form's own window (``elicitation.timeout``), and is
      still pending after the form gave up.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time

import pytest

from approval import gate
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tests.waiting import wait_until
from tools.context import set_interrupt
from tools.mcp.manager import discover_mcp_tools
from tools.registry import registry

SESSION, REQUESTER, APPROVER = "discord:cancellation", "1001", "2002"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


@pytest.fixture
def chat_turn(monkeypatch):
    for name, value in {"HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "discord",
                        "HERMES_SESSION_KEY": SESSION, "HERMES_SESSION_ACTOR_ID": REQUESTER,
                        "HERMES_SESSION_ACTOR_NAME": "Requester", "HERMES_SESSION_CHAT_TYPE": "group"}.items():
        monkeypatch.setenv(name, value)


def _config(srv, *, elicitation=None):
    server = {"url": srv.url, "trust": "full"}
    if elicitation is not None:
        server["elicitation"] = elicitation
    return {"approvals": {"mode": "manual", "timeout": 60, "approvers": [APPROVER]},
            "mcp_servers": {"gws": server}}


def test_card_is_withdrawn_when_the_asking_call_is_interrupted(hermes_home, chat_turn):
    tool_thread = threading.get_ident()
    cards, late = [], {}

    def notify(data):  # the adapter posts the card; the requester then sends /stop
        cards.append(dict(data))

        def stop_then_click():  # the card is queued and the tool call is waiting on it: stop at once
            gate.restrict_gateway_approval_card_to_deny(SESSION, data["request_id"], restricted=False)
            set_interrupt(True, tool_thread)
            with contextlib.suppress(AssertionError):  # F4 below reports a card still pending
                wait_until(lambda: not gate.list_gateway_approvals(SESSION), timeout=10)
            late["pending_after_end"] = gate.list_gateway_approvals(SESSION)
            late["click"] = gate.resolve_gateway_approval_card(SESSION, "once", data["request_id"],
                                                               actor_id=APPROVER, admin_ids=())

        late["thread"] = threading.Thread(target=stop_then_click, daemon=True)
        late["thread"].start()

    gate.register_gateway_notify(SESSION, notify)
    try:
        with RunningFakeHttpMcpServer() as srv:
            hermes_home.write_config(_config(srv))
            discover_mcp_tools()
            out = registry.dispatch("mcp__gws__gated_read", {"item_id": "doc-1"})
            late["thread"].join(15)
            # A continuation, if any were sent, would arrive now; an absence has no event to wait on.
            time.sleep(0.5)  # health: allow HX013 -- grace for a message that must NOT arrive; never fails late
            rounds = list(srv.faults.gated_rounds_seen)
    finally:
        set_interrupt(False, tool_thread)
        gate.unregister_gateway_notify(SESSION)

    assert len(cards) == 1
    assert "interrupt" in out.lower() or "new message" in out.lower()
    assert late["pending_after_end"] == []                                                # F4: withdrawn
    assert late["click"] == 0                                                             # F4: nothing to resolve
    assert all(r["answer"] is None for r in rounds)                                       # F4b: no continuation


def test_card_window_is_the_forms_window_and_ends_with_it(hermes_home, chat_turn):
    cards = []
    gate.register_gateway_notify(SESSION, lambda data: cards.append(dict(data)))
    started = time.monotonic()
    try:
        with RunningFakeHttpMcpServer() as srv:
            hermes_home.write_config(_config(srv, elicitation={"timeout": 3}))
            discover_mcp_tools()
            out = json.loads(registry.dispatch("mcp__gws__gated_read", {"item_id": "doc-1"}))
            pending_after = gate.list_gateway_approvals(SESSION)
            rounds = list(srv.faults.gated_rounds_seen)
    finally:
        gate.unregister_gateway_notify(SESSION)

    assert cards[0]["timeout_s"] == 3                                                     # F5: not approvals.timeout
    assert pending_after == []                                                            # F5: gone with the form
    assert "declined" in out["error"] and rounds[-1]["answer"]["action"] == "cancel"
    assert time.monotonic() - started < 20
