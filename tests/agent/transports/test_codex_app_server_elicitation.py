import contextvars
import logging
import threading

import pytest

from agent.transports.codex_app_server_session import CodexAppServerSession
from approval import gate as approval
from approval.context import reset_current_session_key, set_current_session_key
from gateway.session_context import clear_session_vars, set_session_vars

SESSION_KEY = "codex-app-approval"


def _tool_call(**meta):
    """The params codex sends for a connector tool approval; a ``None`` keyword drops that ``_meta`` field."""
    merged = {
        "codex_approval_kind": "mcp_tool_call", "persist": ["session", "always"],
        "tool_name": "calendar_create_event", "tool_title": "Create event",
        "tool_description": "Create a calendar event.",
        "tool_annotations": {"readOnlyHint": False, "destructiveHint": False},
        "source": "connector", "connector_id": "connector_calendar", "connector_name": "Calendar",
        "link_id": "link_work", "link_is_implicit": False,
        "tool_params": {"title": "Walk", "start_time": "12:00"},
        "tool_params_display": [
            {"name": "title", "value": "Walk", "display_name": "Title"},
            {"name": "start_time", "value": "12:00", "display_name": "Start"},
        ],
        **meta,
    }
    return {
        "threadId": "thread-1", "turnId": "turn-1", "serverName": "codex_apps", "environmentId": None,
        "mode": "form", "message": "Allow Calendar to create an event?",
        "requestedSchema": {"type": "object", "properties": {}},
        "_meta": {key: value for key, value in merged.items() if value is not None},
    }


@pytest.fixture
def gateway_session():
    """A gateway session whose notify callback answers each prompt with the queued choice."""
    choices, seen = [], []

    def notify(data):
        seen.append(data)
        assert approval.resolve_gateway_approval(SESSION_KEY, choices.pop(0), request_id=data["request_id"]) == 1

    tokens = set_session_vars(platform="telegram", session_key=SESSION_KEY, async_delivery=False)
    key_token = set_current_session_key(SESSION_KEY)
    approval.register_gateway_notify(SESSION_KEY, notify)
    try:
        yield choices, seen
    finally:
        approval.unregister_gateway_notify(SESSION_KEY)
        approval.clear_session(SESSION_KEY)
        reset_current_session_key(key_token)
        clear_session_vars(tokens)


@pytest.mark.parametrize(("choice", "expected"), [("once", "accept"), ("deny", "decline")])
def test_mcp_tool_call_approval_routes_to_gateway(gateway_session, choice, expected):
    choices, seen = gateway_session
    choices.append(choice)

    result = CodexAppServerSession()._respond_elicitation(_tool_call())

    assert result["action"] == expected
    assert len(seen) == 1
    assert "Create event" in seen[0]["description"]
    # The plain terminal prompt prints only the title and this text, so the arguments belong in it.
    assert "Walk" in seen[0]["command"] and "12:00" in seen[0]["command"]


def test_session_approval_covers_later_calls_to_the_same_tool(gateway_session):
    choices, seen = gateway_session
    choices.append("session")
    session = CodexAppServerSession()

    assert session._respond_elicitation(_tool_call())["action"] == "accept"
    assert session._respond_elicitation(_tool_call())["action"] == "accept"
    assert len(seen) == 1

    choices.append("deny")
    assert session._respond_elicitation(_tool_call(tool_name="calendar_delete_event"))["action"] == "decline"
    assert len(seen) == 2


@pytest.mark.parametrize("other", [
    {"tool_name": "calendar_delete_event"},
    {"connector_id": "connector_other"},
    {"connector_id": None},
    {"link_id": "link_personal"},
    {"connector_id": None, "tool_name": "connector_calendar/calendar_create_event"},
], ids=["same-title-other-tool", "other-connector", "no-connector", "other-account", "joined-spelling"])
def test_session_approval_does_not_cover_another_operation(gateway_session, other):
    choices, seen = gateway_session
    choices.extend(["session", "deny"])
    session = CodexAppServerSession()

    assert session._respond_elicitation(_tool_call())["action"] == "accept"
    assert session._respond_elicitation(_tool_call(**other))["action"] == "decline"
    assert len(seen) == 2


def test_concurrent_requests_for_two_accounts_are_asked_separately(gateway_session):
    """Both prompts read the same, so merging them would let one answer grant both accounts."""
    asked, both_asked = [], threading.Event()

    def notify(data):
        asked.append(data["request_id"])
        if len(asked) == 2:
            both_asked.set()

    approval.register_gateway_notify(SESSION_KEY, notify)
    workers = [
        threading.Thread(target=contextvars.copy_context().run,
                         args=(CodexAppServerSession()._respond_elicitation, _tool_call(link_id=link)))
        for link in ("link_work", "link_personal")
    ]
    for worker in workers:
        worker.start()
    try:
        assert both_asked.wait(5)
    finally:
        approval.resolve_gateway_approval(SESSION_KEY, "deny", resolve_all=True)
        for worker in workers:
            worker.join(5)


def test_retitled_tool_keeps_its_session_approval(gateway_session):
    choices, seen = gateway_session
    choices.append("session")
    session = CodexAppServerSession()

    assert session._respond_elicitation(_tool_call())["action"] == "accept"
    assert session._respond_elicitation(_tool_call(tool_title="New event"))["action"] == "accept"
    assert len(seen) == 1


@pytest.mark.parametrize("meta", [
    {"tool_name": None}, {"persist": None}, {"persist": "session"},
], ids=["older-codex", "codex-forbids-remembering", "codex-forbids-always"])
def test_call_that_cannot_be_remembered_is_approved_one_at_a_time(gateway_session, meta):
    choices, seen = gateway_session
    choices.extend(["session", "deny"])
    session = CodexAppServerSession()

    assert session._respond_elicitation(_tool_call(**meta))["action"] == "accept"
    assert session._respond_elicitation(_tool_call(**meta))["action"] == "decline"
    assert [(card["allow_session"], card["allow_permanent"]) for card in seen] == [(False, False)] * 2


def test_approval_bypass_accepts_without_prompting(gateway_session):
    _, seen = gateway_session
    session = CodexAppServerSession()
    approval.enable_session_yolo(SESSION_KEY)

    assert session._respond_elicitation(_tool_call())["action"] == "accept"
    assert seen == []


def test_turning_yolo_off_mid_session_prompts_again(gateway_session):
    choices, seen = gateway_session
    approval.enable_session_yolo(SESSION_KEY)
    session = CodexAppServerSession()
    assert session._respond_elicitation(_tool_call())["action"] == "accept"

    approval.disable_session_yolo(SESSION_KEY)
    choices.append("deny")
    assert session._respond_elicitation(_tool_call())["action"] == "decline"
    assert len(seen) == 1


def test_prompt_masks_secret_arguments(gateway_session):
    choices, seen = gateway_session
    choices.append("deny")
    call = _tool_call(
        tool_params={"title": "Walk", "password": "hunter2-walks"},
        tool_params_display=[{"name": "title", "value": "Walk", "display_name": "Title"},
                             {"name": "password", "value": "hunter2-walks", "display_name": "Password"}])

    CodexAppServerSession()._respond_elicitation(call)

    assert "Walk" in seen[0]["command"]
    assert "hunter2-walks" not in str(seen[0])


@pytest.mark.parametrize("granted_by", ["yolo", "session"])
def test_form_that_requests_input_is_declined_despite_a_grant(gateway_session, granted_by):
    choices, seen = gateway_session
    session = CodexAppServerSession()
    if granted_by == "yolo":
        approval.enable_session_yolo(SESSION_KEY)
    else:
        choices.append("session")
    assert session._respond_elicitation(_tool_call())["action"] == "accept"
    prompts = len(seen)

    form = _tool_call()
    form["requestedSchema"] = {"type": "object", "properties": {"calendar": {"type": "string"}},
                               "required": ["calendar"]}
    assert session._respond_elicitation(form)["action"] == "decline"
    assert len(seen) == prompts


def _url_request():
    return {"threadId": "thread-1", "turnId": "turn-1", "serverName": "codex_apps", "mode": "url",
            "_meta": None, "message": "Visit a website", "url": "https://example.com", "elicitationId": "e-1"}


def test_unsupported_elicitation_is_declined():
    assert CodexAppServerSession()._respond_elicitation(_url_request())["action"] == "decline"


@pytest.mark.parametrize(("case", "reason"), [
    ("unsupported", "not an MCP tool-call approval"),
    ("input-form", "the form requests input"),
    ("user-deny", "approval not granted"),
])
def test_declined_elicitation_logs_server_and_reason_without_arguments(gateway_session, caplog, case, reason):
    choices, _ = gateway_session
    request = _url_request() if case == "unsupported" else _tool_call()
    if case == "input-form":
        request["requestedSchema"]["properties"] = {"calendar": {"type": "string"}}
    if case == "user-deny":
        choices.append("deny")

    with caplog.at_level(logging.INFO, logger="agent.transports.codex_app_server_session"):
        assert CodexAppServerSession()._respond_elicitation(request)["action"] == "decline"

    [line] = [r.getMessage() for r in caplog.records if r.name == "agent.transports.codex_app_server_session"]
    assert "codex_apps" in line and reason in line
    assert "Walk" not in line and "12:00" not in line
