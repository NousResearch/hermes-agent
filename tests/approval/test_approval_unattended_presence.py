"""Unattended-platform runs resolve flagged commands from ``approvals.unattended_mode`` unless a
client can actually answer the card. The gateway exports ``HERMES_EXEC_ASK=1`` to every session
it runs, so without this a webhook run posted its card to the route's delivery chat (where
``/approve`` resolves a different session) and a non-streaming api_server chat parked on a
``pending_approval`` its client never sees; both hung for the full approval timeout (#100532)."""

import threading
from types import SimpleNamespace

import pytest

import approval.gate as approval_mod
from approval import context as approval_context
from gateway.session_api_turn import api_execution

SESSION = "test-unattended-presence"
_REAL_HUMAN_DECISION = approval_mod._human_decision


@pytest.fixture
def unattended_session(monkeypatch):
    monkeypatch.setattr(approval_mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    for var in ("HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    monkeypatch.setattr(approval_mod, "_human_decision",
                        lambda *a, **k: pytest.fail("unanswerable run reached the human approval gate"))
    approval_mod._session_approved.pop(SESSION, None)
    yield lambda platform: monkeypatch.setenv("HERMES_SESSION_PLATFORM", platform)
    approval_mod.unregister_gateway_notify(SESSION)


@pytest.mark.parametrize("unattended_mode", ["deny", "approve"])
@pytest.mark.parametrize("platform", ["webhook", "msgraph_webhook"])
def test_webhook_resolves_from_unattended_mode_even_with_turn_runner_notifier(
        unattended_session, monkeypatch, platform, unattended_mode):
    # The generic TurnRunner lane registers a notifier on every turn; these adapters still cannot answer it.
    unattended_session(platform)
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: unattended_mode)
    approval_mod.register_gateway_notify(SESSION, lambda data: pytest.fail("card sent to a platform nobody answers"))
    result = approval_mod.check_all_command_guards("sudo systemctl restart nginx", "local")
    assert result["approved"] is (unattended_mode == "approve")
    if unattended_mode == "deny":
        assert "approvals.unattended_mode" in result["message"]


def test_api_server_asks_only_when_a_client_bridge_is_registered(unattended_session):
    unattended_session("api_server")
    result = approval_mod.check_all_command_guards("sudo systemctl restart nginx", "local")
    assert result["approved"] is False and "approvals.unattended_mode" in result["message"]

    # /v1/runs and streaming chat completions register a notifier: the approval bridge keeps the card.
    approval_mod.register_gateway_notify(SESSION, lambda data: None)
    assert approval_mod._presence()[3] is True


@pytest.mark.parametrize("answer", ["once", "deny"])
def test_api_server_execute_code_asks_the_registered_run_bridge(unattended_session, monkeypatch, answer):
    # unattended_mode: deny decides only runs nobody can answer; a /v1/runs client answers the card (#98728).
    unattended_session("api_server")
    monkeypatch.setattr(approval_mod, "_human_decision", _REAL_HUMAN_DECISION)
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: "deny")
    cards = []

    def notify(data):
        cards.append(data["pattern_key"])
        approval_mod.resolve_gateway_approval(SESSION, answer)  # the client's POST /v1/runs/{id}/approval

    approval_mod.register_gateway_notify(SESSION, notify)
    result = approval_mod.check_execute_code_guard("print(1)", "local")
    assert cards == ["execute_code"]
    assert result["approved"] is (answer == "once")


@pytest.fixture
def api_session_turn(unattended_session):
    # A session-authority api_server turn: the TurnRunner registers a notifier on every turn (#166970).
    unattended_session("api_server")
    approval_mod.register_gateway_notify(SESSION, lambda data: None)
    tokens = []

    def start(observers=(), capabilities=(), *, admission_id="adm-1", durable_approvals=False):
        live = SimpleNamespace(
            event_stream=SimpleNamespace(
                lock=threading.Lock(),
                observers=set(observers),
                execution={"admission_id": admission_id},
            ),
            subscribers={"viewer": SimpleNamespace(capabilities=set(capabilities))},
        )
        tokens.append(api_execution.set({"live": live, "durable_approvals": durable_approvals}))
    yield start
    for token in reversed(tokens):
        api_execution.reset(token)


@pytest.mark.parametrize("unattended_mode", ["deny", "approve"])
def test_api_server_session_turn_nobody_answers_resolves_from_unattended_mode(
        api_session_turn, monkeypatch, unattended_mode):
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: unattended_mode)
    api_session_turn()  # non-streaming /v1/chat/completions: no run/stream observer, no approving viewer
    assert approval_mod.check_execute_code_guard("print(1)", "local")["approved"] is (unattended_mode == "approve")


class _Obs:
    def __init__(self, admission_id: str):
        self._api_admission_id = admission_id

    def __call__(self, _frame):
        pass


def test_queued_other_admission_observer_does_not_hold_running_unattended_turn(api_session_turn, monkeypatch):
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: "approve")
    api_session_turn(observers=[_Obs("adm-queued")], admission_id="adm-running")
    assert approval_mod.check_execute_code_guard("print(1)", "local")["approved"] is True


@pytest.mark.parametrize(
    "answerer",
    [
        {"observers": [_Obs("adm-1")]},
        {"capabilities": ["session:approve"]},
        {"durable_approvals": True},
    ],
)
def test_api_server_session_turn_with_an_answering_client_keeps_the_card(api_session_turn, answerer):
    api_session_turn(**answerer)
    assert approval_mod._presence()[3] is True
