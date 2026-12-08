"""X-Hermes-User-Id / X-Hermes-User-Name / X-Hermes-Chat-Type: an authenticated multi-user client names
the sender and chat type of an API turn, and the turn binds them as its session actor and chat type."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_context
from gateway.session_api_turn import (
    admit_api_turn, api_execution, api_session_vars, normalize_turn_actor, turn_actor_session_vars)
from gateway.session_context import _UNSET, _VAR_MAP, get_session_env
from gateway.session_ingress import execute_admission
from tests.gateway.session_claims import claim
from tests.gateway.test_api_server import _create_app, _make_adapter
from tests.gateway.test_api_server_runs import _create_runs_app

ACTOR_HEADERS = {"X-Hermes-User-Id": "user-42", "X-Hermes-User-Name": "Alice", "X-Hermes-Chat-Type": "group"}
ACTOR = {"id": "user-42", "name": "Alice", "chat_type": "group"}
SESSION_ENV = ("HERMES_SESSION_ACTOR_ID", "HERMES_SESSION_ACTOR_NAME", "HERMES_SESSION_CHAT_TYPE",
               "HERMES_SESSION_USER_ID")


@pytest.fixture(autouse=True)
def _reset_contextvars():
    yield
    for var in _VAR_MAP.values():
        var.set(_UNSET)


def _session_env():
    return {name: get_session_env(name) for name in SESSION_ENV}


def _capturing_agent(captured):
    agent = MagicMock()

    def _run(user_message=None, conversation_history=None, task_id=None, **kwargs):
        captured.update(_session_env())
        return {"final_response": "done", "messages": []}

    agent.run_conversation.side_effect = _run
    agent.session_prompt_tokens = agent.session_completion_tokens = agent.session_total_tokens = 0
    return agent


async def _post_session_chat(adapter, headers):
    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        with (
            patch.object(adapter, "_get_existing_session_or_404", return_value=({"id": "s1"}, None)),
            patch.object(adapter, "_conversation_history_for_session", return_value=[]),
            patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.return_value = ({"final_response": "ok", "messages": []}, {})
            resp = await cli.post("/api/sessions/s1/chat/stream", headers=headers, json={"message": "hi"})
            await resp.text()
    return resp.status, mock_run


@pytest.mark.asyncio
async def test_session_chat_threads_the_turn_actor():
    status, mock_run = await _post_session_chat(
        _make_adapter(api_key="sk-secret"), {"Authorization": "Bearer sk-secret", **ACTOR_HEADERS})
    assert status == 200
    assert mock_run.call_args.kwargs["turn_actor"] == ACTOR


@pytest.mark.asyncio
async def test_session_chat_without_headers_threads_no_actor():
    status, mock_run = await _post_session_chat(
        _make_adapter(api_key="sk-secret"), {"Authorization": "Bearer sk-secret"})
    assert status == 200
    assert mock_run.call_args.kwargs["turn_actor"] is None


@pytest.mark.asyncio
async def test_actor_headers_require_api_key_auth():
    """Without API_SERVER_KEY anyone reaching the port could claim to be any user: refused, no turn."""
    status, mock_run = await _post_session_chat(_make_adapter(), ACTOR_HEADERS)
    assert status == 403
    mock_run.assert_not_called()


@pytest.mark.asyncio
async def test_wrong_bearer_is_refused_before_actor_headers():
    status, mock_run = await _post_session_chat(
        _make_adapter(api_key="sk-secret"), {"Authorization": "Bearer wrong", **ACTOR_HEADERS})
    assert status == 401
    mock_run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [
    {"X-Hermes-User-Id": "user-42", "X-Hermes-Chat-Type": "supergroup"},
    {"X-Hermes-User-Id": "x" * 257},
    {"X-Hermes-User-Name": "Alice"},
    {"X-Hermes-Chat-Type": "group"},
])
async def test_malformed_actor_headers_are_rejected(headers):
    status, mock_run = await _post_session_chat(
        _make_adapter(api_key="sk-secret"), {"Authorization": "Bearer sk-secret", **headers})
    assert status == 400
    mock_run.assert_not_called()


def test_bind_api_server_session_binds_actor_and_chat_type():
    adapter = _make_adapter(api_key="sk-secret")
    tokens = adapter._bind_api_server_session(
        chat_id="s1", session_key="s1", session_id="s1", **turn_actor_session_vars(ACTOR))
    assert _session_env() == {"HERMES_SESSION_ACTOR_ID": "user-42", "HERMES_SESSION_ACTOR_NAME": "Alice",
                              "HERMES_SESSION_CHAT_TYPE": "group", "HERMES_SESSION_USER_ID": ""}
    assert tokens


def test_bind_api_server_session_without_actor_is_unchanged():
    adapter = _make_adapter(api_key="sk-secret")
    adapter._bind_api_server_session(chat_id="s1", session_key="s1", session_id="s1")
    assert set(_session_env().values()) == {""}


async def _run_and_capture(cli, headers):
    resp = await cli.post("/v1/runs", headers=headers, json={"input": "hello", "session_id": "runs-sid"})
    assert resp.status == 202
    run_id = (await resp.json())["run_id"]
    for _ in range(40):
        if (await (await cli.get(f"/v1/runs/{run_id}", headers=headers)).json())["status"] == "completed":
            break
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_runs_turn_sees_the_actor_in_its_session_context():
    adapter = _make_adapter(api_key="sk-secret")
    auth = {"Authorization": "Bearer sk-secret"}
    with_actor, without_actor = {}, {}
    async with TestClient(TestServer(_create_runs_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", side_effect=[
                _capturing_agent(with_actor), _capturing_agent(without_actor)]):
            await _run_and_capture(cli, {**auth, **ACTOR_HEADERS})
            await _run_and_capture(cli, auth)
    assert with_actor["HERMES_SESSION_ACTOR_ID"] == "user-42"
    assert with_actor["HERMES_SESSION_ACTOR_NAME"] == "Alice"
    assert with_actor["HERMES_SESSION_CHAT_TYPE"] == "group"
    assert without_actor["HERMES_SESSION_ACTOR_ID"] == ""
    assert without_actor["HERMES_SESSION_CHAT_TYPE"] == ""


@pytest.mark.asyncio
async def test_runs_refuses_actor_headers_without_api_key():
    adapter = _make_adapter()
    async with TestClient(TestServer(_create_runs_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent") as mock_create:
            resp = await cli.post("/v1/runs", headers=ACTOR_HEADERS, json={"input": "hello"})
    assert resp.status == 403
    mock_create.assert_not_called()


def test_runs_idempotency_fingerprint_is_scoped_by_actor():
    from gateway.platforms.api_server_runs import _run_idempotency_identity
    adapter = _make_adapter(api_key="sk-secret")
    request = MagicMock(headers={})
    body = {"input": "hello"}
    plain = _run_idempotency_identity(adapter, request, body, None, "key-1")
    assert _run_idempotency_identity(adapter, request, body, None, "key-1", None) == plain
    alice = _run_idempotency_identity(adapter, request, body, None, "key-1", ACTOR)
    bob = _run_idempotency_identity(adapter, request, body, None, "key-1", {**ACTOR, "id": "user-7"})
    assert len({plain[1], alice[1], bob[1]}) == 3


# -- canonical admission path (gateway session authority) ---------------------------------------


@pytest.mark.asyncio
async def test_admitted_turn_carries_actor_to_session_vars(api, owner):
    _, ref, row = admit_api_turn(api, session_id="actor", user_message="hi", conversation_history=[],
                                 turn_actor=ACTOR)
    assert row["payload"]["api_turn_v1"]["turn_actor"] == ACTOR
    seen = {}

    async def handle(event):
        from gateway.session_results import execution_result
        seen.update(api_session_vars(), user_id=event.user_id, user_name=event.user_name,
                    route_user=event.source.user_id)
        execution_result.get()["result"] = {"final_response": "ok"}
        return "ok"

    owner.runner._handle_message = handle
    await execute_admission(owner, ref, claim(owner, ref, row))
    # The sender rides the turn's event, like a messaging adapter's; the API session's route is untouched.
    assert (seen["user_id"], seen["user_name"], seen["route_user"]) == ("user-42", "Alice", "api")
    assert seen["chat_type"] == "group"


def test_admitted_turn_without_actor_persists_no_actor(api, owner):
    _, _, row = admit_api_turn(api, session_id="plain", user_message="hi", conversation_history=[])
    assert "turn_actor" not in row["payload"]["api_turn_v1"]


def _api_context(event=None):
    source = SessionSource(platform=Platform.API_SERVER, chat_id="sid", user_id="api", chat_type="dm")
    return build_session_context(source, GatewayConfig(), event=event or MessageEvent(text="hi", source=source))


def test_gateway_session_env_binds_api_actor_over_route_user():
    """What the canonical turn binds: the event's sender as ACTOR, the caller's chat type, the route's user."""
    runner = object.__new__(GatewayRunner)
    token = api_execution.set({"settings": {"session_history_delivery": "1"}, "turn_actor": ACTOR})
    try:
        event = MessageEvent(text="hi", source=_api_context().source, user_id="user-42", user_name="Alice")
        tokens = runner._set_session_env(_api_context(event))
        assert _session_env() == {"HERMES_SESSION_ACTOR_ID": "user-42", "HERMES_SESSION_ACTOR_NAME": "Alice",
                                  "HERMES_SESSION_CHAT_TYPE": "group", "HERMES_SESSION_USER_ID": "api"}
        runner._clear_session_env(tokens)
    finally:
        api_execution.reset(token)


def test_gateway_session_env_without_api_actor_is_unchanged():
    runner = object.__new__(GatewayRunner)
    token = api_execution.set({"settings": {}, "turn_actor": None})
    try:
        tokens = runner._set_session_env(_api_context())
        assert _session_env() == {"HERMES_SESSION_ACTOR_ID": "api", "HERMES_SESSION_ACTOR_NAME": "",
                                  "HERMES_SESSION_CHAT_TYPE": "dm", "HERMES_SESSION_USER_ID": "api"}
        runner._clear_session_env(tokens)
    finally:
        api_execution.reset(token)


def test_replayed_admission_refuses_a_malformed_actor():
    from gateway.session_api_turn import _valid_turn_actor
    assert _valid_turn_actor(ACTOR)
    assert not _valid_turn_actor({"id": "user-42", "chat_type": "supergroup"})
    assert not _valid_turn_actor({"id": " padded "})
    assert not _valid_turn_actor({"id": "user-42", "role": "admin"})
    assert normalize_turn_actor({"id": " user-42 ", "name": ""}) == {"id": "user-42"}


@pytest.mark.asyncio
async def test_run_agent_hands_the_actor_to_the_canonical_admission():
    adapter = _make_adapter(api_key="sk-secret")
    adapter.gateway_runner = MagicMock(session_authority=object())
    with patch("gateway.session_api_turn.run_api_turn", new_callable=AsyncMock) as run_api_turn:
        run_api_turn.return_value = ({"final_response": "ok"}, {})
        await adapter._run_agent("hi", [], session_id="s1", turn_actor=ACTOR)
    assert run_api_turn.call_args.kwargs["turn_actor"] == ACTOR
