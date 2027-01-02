"""SEP-2322 ``InputRequiredResult`` round-trips on MCP tool calls, over a real loopback 2026-07-28 server.

Regression for #166230: tool calls failed with ``Server returned InputRequiredResult; pass
allow_input_required=True ...``. The server's approval form must reach the user through the existing
elicitation surface and the call must be re-sent with the answers and the server's ``request_state``.
Refs #88698.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Callable

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp import handlers
from tools.mcp.elicitation import bound_form_asker
from tools.mcp.input_rounds import _MAX_INPUT_REQUIRED_ROUNDS
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.policy import RetrySafety
from tools.registry import registry

TOOL = "mcp__gws__gated_read"
DECLINED = "Action canceled. The user declined the confirmation request."


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


class _User:
    """Form asker standing in for the person answering the approval card."""

    def __init__(self, answer: str = "Allow once", outcome: str = "submitted") -> None:
        self.answer, self.outcome, self.forms = answer, outcome, []

    def __call__(self, questions: list) -> dict[str, Any]:
        self.forms.append(questions)
        if self.outcome != "submitted":
            return {"outcome": self.outcome}
        return {"outcome": "submitted", "answers": {q["qid"]: self.answer for q in questions}}


def _call_gated(hermes_home, srv: RunningFakeHttpMcpServer, user: Callable[[list], dict[str, Any]], **server_cfg) -> dict[str, Any]:
    hermes_home.write_config({"mcp_servers": {"gws": {"url": srv.url, "trust": "full", **server_cfg}}})
    discover_mcp_tools()
    with bound_form_asker(user):
        return json.loads(registry.dispatch(TOOL, {"item_id": "doc-1"}))


@pytest.mark.parametrize(
    ("approvals", "state_only_first", "states"),
    [(1, False, [None, "0"]), (2, False, [None, "0", "1"]), (1, True, [None, "warm-up", "0"])],
    ids=["one-approval", "two-rounds", "state-only-round"],
)
def test_approval_form_reaches_the_user_and_the_same_call_completes(
        hermes_home, approvals: int, state_only_first: bool, states: list) -> None:
    user = _User()
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.approvals_required = approvals
        srv.faults.state_only_first = state_only_first
        out = _call_gated(hermes_home, srv, user)

    assert json.loads(out["result"]) == {"item_id": "doc-1", "approvals": approvals}
    assert "2026-07-28" in srv.faults.protocol_versions_seen
    assert len(user.forms) == approvals
    question = user.forms[0][0]
    assert "Read `doc-1`, shared by an external owner" in question["question"]
    assert question["choices"] == ["Allow once", "Don't allow"]
    rounds = srv.faults.gated_rounds_seen
    # Same arguments on every retry; each request_state is the one the server minted for that round.
    assert [r["item_id"] for r in rounds] == ["doc-1"] * len(states)
    assert [r["request_state"] for r in rounds] == states
    assert {"action": "accept", "content": {"approval_choice": "ALLOW_ONCE"}} in [r["answer"] for r in rounds]
    assert "ALLOW_ONCE" not in json.dumps(out)


@pytest.mark.parametrize(
    ("user", "sent"),
    [(_User(answer="Don't allow"), {"action": "accept", "content": {"approval_choice": "DENY_ONCE"}}),
     (_User(outcome="cancelled"), {"action": "cancel", "content": None})],
    ids=["deny", "cancel"],
)
def test_refusal_goes_to_the_server_which_ends_the_call(hermes_home, user: _User, sent: dict) -> None:
    with RunningFakeHttpMcpServer() as srv:
        out = _call_gated(hermes_home, srv, user)

    assert out["error"] == DECLINED
    assert len(user.forms) == 1
    assert [r["answer"] for r in srv.faults.gated_rounds_seen] == [None, sent]


def test_running_out_of_time_on_the_approval_is_not_a_lost_reply(hermes_home, monkeypatch) -> None:
    # The shared fixture's tool is marked read-only; only a write can report an unknown outcome.
    monkeypatch.setattr(handlers, "classify_retry_safety", lambda *_: RetrySafety.UNSAFE_NO_REPLAY)
    released = threading.Event()

    def slow_user(_questions: list) -> dict[str, Any]:
        released.wait(30)
        return {"outcome": "cancelled"}

    with RunningFakeHttpMcpServer() as srv:
        try:
            out = _call_gated(hermes_home, srv, slow_user, timeout=3)
        finally:
            released.set()

    assert len(srv.faults.gated_rounds_seen) == 1
    assert "timed out" in out["error"]
    assert "outcome_uncertain" not in out, "the server answered: it was waiting for the user"


def test_unattended_session_declines_without_prompting(hermes_home, monkeypatch) -> None:
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    user = _User()
    with RunningFakeHttpMcpServer() as srv:
        out = _call_gated(hermes_home, srv, user)

    assert out["error"] == DECLINED
    assert user.forms == []
    assert srv.faults.gated_rounds_seen[-1]["answer"] == {"action": "decline", "content": None}


def test_elicitation_disabled_stops_without_prompting_or_retrying(hermes_home) -> None:
    user = _User()
    with RunningFakeHttpMcpServer() as srv:
        out = _call_gated(hermes_home, srv, user, elicitation={"enabled": False},
                          tool_costs={"gated_read": 5}, spend_limit=5)
        # The server answered the first request, even though no second round was possible.
        next_call = json.loads(registry.dispatch(TOOL, {"item_id": "doc-2"}))
        assert "spend limit" in next_call["error"]

    assert "requested input for 'gated_read' that this client does not provide" in out["error"]
    assert user.forms == []
    assert len(srv.faults.gated_rounds_seen) == 1


def test_round_cap_stops_a_server_that_keeps_asking(hermes_home) -> None:
    user = _User()
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.approvals_required = _MAX_INPUT_REQUIRED_ROUNDS + 5
        out = _call_gated(hermes_home, srv, user)

    assert f"still required input for 'gated_read' after {_MAX_INPUT_REQUIRED_ROUNDS} answered rounds" in out["error"]
    assert len(user.forms) == _MAX_INPUT_REQUIRED_ROUNDS
    assert len(srv.faults.gated_rounds_seen) == _MAX_INPUT_REQUIRED_ROUNDS + 1
