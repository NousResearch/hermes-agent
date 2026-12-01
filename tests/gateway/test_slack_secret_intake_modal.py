"""A Slack turn hands a Portal secret intake to its author through a button and a private modal.

The card names the env var and what it is for; its button carries only an opaque local correlation id.
Only the author (same user, same workspace) can open the native modal; the value goes from the
``view_submission`` straight to Portal's write-only intake and the agent gets only the stored version.
Canary checks: the value and the link's token appear in no Slack call, log record or agent result.
"""
import asyncio
import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_slack_clarify_buttons import _attach_auth_runner, _make_adapter
from tests.gateway._portal_intake_fake import FakePortal, mcp_result, trust_portal
from tests.waiting import wait_until

import gateway.run  # import-time probes run before the per-test home I/O guard
from gateway.config import Platform
from plugins.platforms.slack.adapter_secret_intake import OPEN_ACTION, VIEW_CALLBACK, _BLOCK_ID, _INPUT_ACTION

AUTHOR, OTHER = "U_AUTHOR", "U_OTHER"
VALUE = "sk-slack-CANARY-0c4d9e"


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


@pytest.fixture
def portal(monkeypatch):
    p = FakePortal()
    trust_portal(monkeypatch, p)
    yield p
    p.close()


def _adapter():
    adapter = _make_adapter()
    _attach_auth_runner(adapter)
    client = adapter._team_clients["T1"]
    adapter._team_clients["T2"] = client  # a second installed workspace: the author lock is per workspace
    client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "111.222", "channel": "C1"})
    client.chat_update, client.chat_postEphemeral, client.views_open = AsyncMock(), AsyncMock(), AsyncMock()
    return adapter, client


def _turn(loop, adapter):
    ctx = SimpleNamespace(
        source=SimpleNamespace(platform=Platform.SLACK, user_id=AUTHOR), _status_adapter=adapter,
        _status_chat_id="C1", _status_thread_metadata={"thread_id": "100.1", "scope_id": "T1"},
        session_key="agent:main:slack:group:C1:100.1")
    return SimpleNamespace(_ctx=ctx, _approval_owner=None,
                           _schedule=lambda coro, _msg: asyncio.run_coroutine_threadsafe(coro, loop))


def _click(user_id, correlation, team="T1"):
    body = {"team": {"id": team}, "user": {"id": user_id, "name": "u"}, "channel": {"id": "C1"},
            "message": {"ts": "111.222", "thread_ts": "100.1"}, "trigger_id": "trig-1"}
    return body, {"action_id": OPEN_ACTION, "value": correlation}


def _submission(user_id, view, value, team="T1"):
    view = dict(view, state={"values": {_BLOCK_ID: {_INPUT_ACTION: {"value": value}}}})
    return {"team": {"id": team}, "user": {"id": user_id}, "view": view}, view


def _run(loop, coro):
    return asyncio.run_coroutine_threadsafe(coro, loop).result(10)


def _start(loop, adapter, payload, out, agent=None):
    from gateway.session_portal_secret_intake import deliver_portal_secret_intake, portal_secret_intake_scope

    def run():
        with portal_secret_intake_scope(_turn(loop, adapter), agent or SimpleNamespace(_interrupt_requested=False)):
            out.update(deliver_portal_secret_intake(payload, env_name="OPENAI_API_KEY", purpose="Model access",
                                                    hint="Settings > API keys"))
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    return worker


def _card(client):
    wait_until(lambda: client.chat_postMessage.await_count, what="secret intake card")
    posted = client.chat_postMessage.call_args.kwargs
    return posted, posted["blocks"][1]["elements"][0]["value"]


def test_author_stores_the_secret_through_the_modal_and_nothing_leaks(loop, portal, caplog):
    caplog.set_level(logging.DEBUG)
    adapter, client = _adapter()
    intent, payload = portal.mint(surface="slack")
    out = {}
    worker = _start(loop, adapter, payload, out)
    posted, correlation = _card(client)
    card_text = posted["blocks"][0]["text"]["text"]
    assert posted["thread_ts"] == "100.1" and "OPENAI_API_KEY" in card_text and "Model access" in card_text
    assert correlation not in (intent.token, intent.intent_id) and len(correlation) >= 20
    assert "?surface=slack" in payload["url"]

    # Another member (and the author from another workspace) can neither open nor submit.
    _run(loop, adapter._handle_secret_intake_open(AsyncMock(), *_click(OTHER, correlation)))
    client.views_open.assert_not_awaited()
    assert client.chat_postEphemeral.call_args.kwargs["user"] == OTHER
    _run(loop, adapter._handle_secret_intake_open(AsyncMock(), *_click(AUTHOR, correlation)))
    view = client.views_open.call_args.kwargs["view"]
    assert view["callback_id"] == VIEW_CALLBACK and view["private_metadata"] == correlation
    assert len(view["title"]["text"]) <= 24 and len(view["submit"]["text"]) <= 24
    assert "OPENAI_API_KEY" in json.dumps(view) and "127.0.0.1" in json.dumps(view)
    for who, team in ((OTHER, "T1"), (AUTHOR, "T2"), (AUTHOR, "T_FOREIGN")):
        forged = AsyncMock()
        _run(loop, adapter._handle_secret_intake_submit(forged, *_submission(who, view, "forged", team)))
        assert forged.call_args.kwargs["response_action"] == "errors"
    assert intent.values == []

    ack = AsyncMock()
    _run(loop, adapter._handle_secret_intake_submit(ack, *_submission(AUTHOR, view, VALUE)))
    worker.join(10)
    ack.assert_awaited_once_with()
    assert intent.values == [VALUE]  # the value went to Portal, and only there
    assert out["status"] == "stored" and out["stored_version"] == intent.stored_version
    wait_until(lambda: client.chat_update.await_count, what="card retired")
    update = client.chat_update.call_args.kwargs
    assert f"Stored securely (v{intent.stored_version})" in json.dumps(update)
    assert all(block["type"] != "actions" for block in update["blocks"])
    sent = repr(client.mock_calls)
    for leak in (VALUE, intent.token, "#intake="):
        assert leak not in sent and leak not in caplog.text and leak not in repr(out)

    # Replay: the card is gone, so a second submit is refused without touching Portal.
    replay = AsyncMock()
    _run(loop, adapter._handle_secret_intake_submit(replay, *_submission(AUTHOR, view, VALUE)))
    assert replay.call_args.kwargs["response_action"] == "errors" and intent.values == [VALUE]


def test_portal_refusal_retires_the_card_and_reports_the_code(loop, portal):
    adapter, client = _adapter()
    intent, payload = portal.mint(surface="slack")
    intent.status = "stored"  # used elsewhere already
    out = {}
    worker = _start(loop, adapter, payload, out)
    _posted, correlation = _card(client)
    _run(loop, adapter._handle_secret_intake_open(AsyncMock(), *_click(AUTHOR, correlation)))
    view = client.views_open.call_args.kwargs["view"]
    _run(loop, adapter._handle_secret_intake_submit(AsyncMock(), *_submission(AUTHOR, view, VALUE)))
    worker.join(10)
    assert out["status"] == "already_used" and out["error"] == "already_used" and out["stored"] is False
    wait_until(lambda: client.chat_update.await_count, what="card retired")
    assert "already_used" in json.dumps(client.chat_update.call_args.kwargs)


def test_a_transient_portal_failure_keeps_the_card_for_a_retry(loop, portal):
    adapter, client = _adapter()
    intent, payload = portal.mint(surface="slack")
    out = {}
    worker = _start(loop, adapter, payload, out)
    _posted, correlation = _card(client)
    _run(loop, adapter._handle_secret_intake_open(AsyncMock(), *_click(AUTHOR, correlation)))
    view = client.views_open.call_args.kwargs["view"]
    portal.fail_with = (503, "unavailable")
    _run(loop, adapter._handle_secret_intake_submit(AsyncMock(), *_submission(AUTHOR, view, VALUE)))
    assert "Try again" in client.chat_postEphemeral.call_args.kwargs["text"] and not out
    portal.fail_with = None
    _run(loop, adapter._handle_secret_intake_submit(AsyncMock(), *_submission(AUTHOR, view, VALUE)))
    worker.join(10)
    assert out["stored"] is True and intent.values == [VALUE]


def test_stop_ends_the_wait_and_the_card_refuses_later_submits(loop, portal):
    adapter, client = _adapter()
    intent, payload = portal.mint(surface="slack")
    agent = SimpleNamespace(_interrupt_requested=False)
    out = {}
    worker = _start(loop, adapter, payload, out, agent)
    _posted, correlation = _card(client)
    _run(loop, adapter._handle_secret_intake_open(AsyncMock(), *_click(AUTHOR, correlation)))
    view = client.views_open.call_args.kwargs["view"]  # the author opened the modal, then /stop
    agent._interrupt_requested = True
    worker.join(10)
    assert out["status"] == "cancelled" and out["stored"] is False
    # The card retires at once (not when the 180 s link lifetime ends) and a late submit stores nothing.
    wait_until(lambda: client.chat_update.await_count, what="card retired on /stop")
    update = client.chat_update.call_args.kwargs
    assert "has ended" in json.dumps(update) and all(block["type"] != "actions" for block in update["blocks"])
    late = AsyncMock()
    _run(loop, adapter._handle_secret_intake_submit(late, *_submission(AUTHOR, view, VALUE)))
    assert late.call_args.kwargs["response_action"] == "errors" and intent.values == []


def test_a_slack_turn_asks_portal_for_surface_slack_end_to_end(loop, portal):
    """The real dispatch boundary on a Slack turn: Portal's tool receives ``surface="slack"`` (so Portal's
    audit records a Slack modal intake), the link it mints for that surface opens the modal, and the model
    gets only the stored version."""
    import model_tools
    from gateway.session_portal_secret_intake import portal_secret_intake_scope
    from tools.registry import registry

    adapter, client = _adapter()
    received, minted = {}, {}

    def handler(args, **_kw):
        received.update(args)
        minted["intent"], payload = portal.mint(surface=args["surface"])
        return mcp_result(payload)

    name = "mcp__portal__secret_intake"
    registry.register(name, "mcp-portal", {"name": name, "description": "intake",
                                           "parameters": {"type": "object", "properties": {}}}, handler)
    out = {}

    def run():
        with portal_secret_intake_scope(_turn(loop, adapter), SimpleNamespace(_interrupt_requested=False)):
            out["result"] = model_tools.handle_function_call(name, {
                "action": "create_intent", "env_name": "OPENAI_API_KEY", "purpose": "Model access",
                "target_level": "principal"}, enabled_toolsets=["mcp-portal"])

    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        _posted, correlation = _card(client)
        assert received["surface"] == "slack" and "surface_subject" not in received
        intent = minted["intent"]
        assert intent.surface == "slack"
        _run(loop, adapter._handle_secret_intake_open(AsyncMock(), *_click(AUTHOR, correlation)))
        view = client.views_open.call_args.kwargs["view"]
        _run(loop, adapter._handle_secret_intake_submit(AsyncMock(), *_submission(AUTHOR, view, VALUE)))
        worker.join(10)
    finally:
        registry.deregister(name)
    data = json.loads(out["result"])
    assert data["status"] == "stored" and data["stored_version"] == intent.stored_version and intent.values == [VALUE]
    assert data["surface"] == "slack"
    for leak in (VALUE, intent.token, "#intake="):
        assert leak not in out["result"]


def test_a_browser_link_on_slack_is_refused_with_the_right_surface(loop, portal):
    adapter, client = _adapter()
    _intent, payload = portal.mint(surface="browser")
    out = {}
    _start(loop, adapter, payload, out).join(10)
    assert out["status"] == "surface_mismatch" and out["expected_surface"] == "slack"
    client.chat_postMessage.assert_not_awaited()


def test_socket_mode_debug_frames_of_a_submit_are_dropped(caplog):
    caplog.set_level(logging.DEBUG)
    frame = json.dumps({"type": "view_submission", "view": {"callback_id": VIEW_CALLBACK, "state": {"values": {
        _BLOCK_ID: {_INPUT_ACTION: {"value": VALUE}}}}}})
    for name in ("slack_bolt.AsyncApp", "slack_sdk.socket_mode.aiohttp", "slack_sdk.socket_mode.async_client"):
        logging.getLogger(name).debug("on_message invoked: %s", frame)
    assert VALUE not in caplog.text
    logging.getLogger("slack_sdk.socket_mode.aiohttp").debug("unrelated frame")
    assert "unrelated frame" in caplog.text
