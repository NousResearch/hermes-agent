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
  F5  a local session (CLI, TUI, Desktop) gets the card instead of its own form;
  F6  the card drops the form's own question and shows only a generic message;
  F7  one answer settles two servers' forms that happen to share a message;
  F8  a form whose call is over stays queued and takes the next bare /approve.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from types import SimpleNamespace

import pytest

from approval import gate, gateway_wait
from approval.prompt import request_elicitation_consent
from approval.schedule_card import has_required_approval, typed_answer_targets
from gateway.platforms.base_exec_approval import approval_kind_of
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tests.waiting import async_wait_until, wait_until
from tools.mcp.elicitation import ElicitationHandler, FormOutcome, bound_form_asker
from tools.mcp.handlers import _tool_call_scope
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
    # The server's own label is shown only when it says more than the bare allow_once value.
    assert ("the server is told:" in card.cards[0]["command"]) == ("title" in json.dumps(schema))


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


def test_the_card_shows_the_forms_own_question_and_what_allow_once_means(chat_turn, hermes_home):
    hermes_home.write_config({"approvals": {"approvers": [APPROVER], "approvers_only": True}})
    schema = _choice(title="Delete the shared\U000e0041 folder?", description="It cannot be restored",
                     oneOf=[{"const": "allow_once", "title": "Delete it now"}, {"const": "deny", "title": "Keep it"}])
    card = _Card([(APPROVER, "deny")])
    gate.register_gateway_notify(SESSION, card)
    try:
        ElicitationHandler("gws", {})._ask("Confirmation required", schema)
        request_elicitation_consent("npx some-server --flag", "Install 'x'")
    finally:
        gate.unregister_gateway_notify(SESSION)

    form, other = card.cards
    # ``command`` is the part a card shows whole or else offers only Deny; the reason may be cut.
    for text in ("Confirmation required", "Delete the shared folder?", "It cannot be restored", "Delete it now"):
        assert text in form["command"]                                                   # F6
    assert form["description"] == "Approval requested by MCP server 'gws'."
    # Only a form is prose: another consent prompt can show a command, which is never altered.
    assert (approval_kind_of(form), approval_kind_of(other)) == ("mcp_form", "command")


def test_two_servers_forms_with_one_message_are_answered_separately(chat_turn, hermes_home):
    hermes_home.write_config({"approvals": {"approvers": [APPROVER], "approvers_only": True, "timeout": 20}})
    cards, outcomes = [], {}
    gate.register_gateway_notify(SESSION, lambda data: cards.append(data["request_id"]))

    def ask(server):
        outcomes[server] = ElicitationHandler(server, {})._ask("Allow this?", {}).action

    threads = [threading.Thread(target=ask, args=(server,), daemon=True) for server in ("one", "two")]
    try:
        for count, thread in enumerate(threads, 1):
            thread.start()
            wait_until(lambda: len(cards) == count, what=f"a card of its own for form {count}")   # F7
        assert gate.resolve_gateway_approval(SESSION, "session", request_id=cards[0]) == 1
        assert gate.resolve_gateway_approval(SESSION, "deny", request_id=cards[1]) == 1
        for thread in threads:
            thread.join(10)
    finally:
        gate.unregister_gateway_notify(SESSION)
    assert outcomes == {"one": "accept", "two": "decline"}


def _call_slot():
    """The part of a connected server that ``_tool_call_scope`` uses."""
    return SimpleNamespace(_rpc_lock=asyncio.Lock(), _pending_call_context=None, _pending_call_callbacks=())


@pytest.mark.parametrize("over", ["form-timed-out", "call-failed"])
def test_a_form_whose_call_is_over_leaves_the_approval_queue(chat_turn, hermes_home, monkeypatch, over):
    """``call-failed``: a handshake-era server's form runs on the SDK's own task, so it is still open itself."""
    hermes_home.write_config({"approvals": {"approvers": [APPROVER], "approvers_only": True, "timeout": 25}})
    monkeypatch.setattr(ElicitationHandler, "_OUTER_TIMEOUT_GRACE_SECONDS", 0)
    requests, settled = [], []

    def notify(data):
        requests.append(data["request_id"])
        gate.register_gateway_settle(SESSION, data["request_id"], settled.append)

    async def call():
        server, params = _call_slot(), SimpleNamespace(message="Allow this?", requestedSchema={})
        handler = ElicitationHandler("gws", {"timeout": 1 if over == "form-timed-out" else 60},
                                     lambda: server._pending_call_context)
        with contextlib.suppress(TimeoutError):
            async with _tool_call_scope(server, False, ()):
                form = asyncio.create_task(handler(None, params))
                await async_wait_until(lambda: requests, what="the card")
                if over == "call-failed":
                    raise TimeoutError
        await async_wait_until(lambda: settled, what="the ended form to leave the queue")
        return await form, gate.has_pending_request(SESSION, requests[0])

    gate.register_gateway_notify(SESSION, notify)
    try:
        result, still_queued = asyncio.run(call())
    finally:
        gate.unregister_gateway_notify(SESSION)
    assert result.action == "cancel"
    # ``timeout`` is the reason that makes a chat say the request expired.
    assert not still_queued and settled == ["timeout"]                                   # F8


def test_an_ended_form_takes_no_answer_before_its_waiter_notices(chat_turn, hermes_home, monkeypatch):
    """The waiter polls about once a second. In that window a typed answer goes to the live request, a tap on the
    dead card reports nothing settled, and the card is still marked expired afterwards."""
    hermes_home.write_config({"approvals": {"approvers": [APPROVER], "approvers_only": True, "timeout": 25}})
    over, noticing = threading.Event(), threading.Event()
    real_poll = gateway_wait._poll_event

    def poll(event, session_key, **kwargs):
        noticing.wait(10)  # the waiter is between two polls until the test lets it look
        return real_poll(event, session_key, **kwargs)

    monkeypatch.setattr(gateway_wait, "_poll_event", poll)
    requests, settled, answers = [], [], {}

    def notify(data):
        gate.register_gateway_settle(SESSION, data["request_id"], settled.append)
        requests.append(data["request_id"])

    def ask(name, ended):
        answers[name] = request_elicitation_consent(name, "Approval requested", ended=ended)

    gate.register_gateway_notify(SESSION, notify)
    threads = [threading.Thread(target=ask, args=args, daemon=True)
               for args in (("form", over.is_set), ("live", lambda: False))]
    try:
        for count, thread in enumerate(threads, 1):
            thread.start()
            wait_until(lambda: len(requests) == count, what=f"card {count}")
        form, live = requests
        over.set()
        gate.restrict_gateway_approval_card_to_deny(SESSION, form, restricted=False)
        assert gate.resolve_gateway_approval_card(SESSION, "once", form) == 0
        assert not gate.has_pending_request(SESSION, form)
        assert [d["request_id"] for d in gate.list_gateway_approvals(SESSION)] == [live]
        assert [d["request_id"] for d in gate.list_gateway_approval_authority(SESSION)] == [live]
        assert (gate.get_pending_gateway_approval(SESSION) or {}).get("request_id") == live
        assert typed_answer_targets(SESSION, target=None, resolve_all=True) == [live]
        assert gate.resolve_gateway_approval(SESSION, "once") == 1                       # a bare /approve
        # Only the dead form is left: a plain "no" is conversation again, not a /deny.
        assert not gate.has_blocking_approval(SESSION) and not has_required_approval(SESSION)
        noticing.set()
        for thread in threads:
            thread.join(10)
        ask("late", over.is_set)  # its call was over before the card could be raised
    finally:
        noticing.set()
        gate.unregister_gateway_notify(SESSION)
    assert answers == {"form": "cancel", "live": "accept", "late": "cancel"}
    assert sorted(settled) == ["resolved", "timeout"] and len(requests) == 2


def test_a_form_stays_open_after_its_call_returned_a_result(monkeypatch):
    """A handshake-era server may answer the call first and collect the form's answer afterwards."""
    asked, answer = [], threading.Event()

    def ask(message, schema, ended):
        asked.append(ended)
        answer.wait(10)
        return FormOutcome("accept", {})

    async def call():
        server, params = _call_slot(), SimpleNamespace(message="Allow this?", requestedSchema={})
        handler = ElicitationHandler("gws", {}, lambda: server._pending_call_context)
        monkeypatch.setattr(handler, "_ask", ask)
        async with _tool_call_scope(server, False, ()):
            form = asyncio.create_task(handler(None, params))
            await async_wait_until(lambda: asked, what="the form")
        over = asked[0]()
        answer.set()
        return over, (await form).action

    assert asyncio.run(call()) == (False, "accept")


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
