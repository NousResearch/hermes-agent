"""The negotiated ACP steering extension: ``_meta.steering.supported`` and ``_session/steering``.

The standalone agent steers the turn its own session runs; the gateway agent hands the text to the
owner's ``session.steer``. Both answer ``injected`` when a running turn took the text and
``promptRequired`` when none did.
"""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import acp
import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from acp_adapter.steering import is_steering_method, parse_steering
from hermes_cli.gateway_client import GatewayRPCError

PROMPT_REQUIRED = {"outcome": "promptRequired", "reason": "noRunningTurn"}
INJECTED = {"outcome": "injected"}


def _params(text="use pytest", session_id="s", idle="promptRequired", **extra):
    params = {"sessionId": session_id, "prompt": [{"type": "text", "text": text}], **extra}
    if idle is not None:
        params["_meta"] = {"steering": {"idleBehavior": idle}}
    return params


# ---- negotiation and parsing ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", [lambda: HermesACPAgent(session_manager=MagicMock()), GatewayACPAgent])
async def test_initialize_advertises_steering_on_the_wire(agent):
    response = await agent().initialize(protocol_version=1)
    wire = response.model_dump(by_alias=True, exclude_none=True)
    assert wire["_meta"] == {"steering": {"supported": True}}


def test_the_sdk_hands_the_extension_over_without_its_underscore():
    assert is_steering_method("session/steering")
    assert is_steering_method("_session/steering")
    assert not is_steering_method("session/prompt")
    assert not is_steering_method("session/steering/other")


def test_parse_reads_text_blocks_and_idle_behavior():
    request = parse_steering(
        {"sessionId": "s", "prompt": [{"type": "text", "text": " a "}, {"type": "text", "text": "b"}],
         "_meta": {"steering": {"idleBehavior": "promptRequired"}}}
    )
    assert (request.session_id, request.text, request.idle_behavior) == ("s", "a \nb", "promptRequired")
    assert parse_steering(_params(idle=None)).idle_behavior is None


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"sessionId": "", "prompt": [{"type": "text", "text": "x"}]},
        {"sessionId": 3, "prompt": [{"type": "text", "text": "x"}]},
        {"sessionId": "s"},
        {"sessionId": "s", "prompt": []},
        {"sessionId": "s", "prompt": "x"},
        {"sessionId": "s", "prompt": [{"type": "image", "data": "x", "mimeType": "image/png"}]},
        {"sessionId": "s", "prompt": [{"type": "text", "text": "   "}]},
        _params(_meta=None) | {"_meta": {"steering": {"idleBehavior": 5}}},
    ],
)
def test_parse_rejects_malformed_params(params):
    with pytest.raises(acp.RequestError) as caught:
        parse_steering(params)
    assert caught.value.code == -32602


# ---- standalone agent -------------------------------------------------------------------------


class _TurnAgent:
    """A stand-in for the live Hermes agent: records what steering reaches it."""

    def __init__(self, *, redirect=True, steer=True, supports_redirect=True):
        self.redirected: list[str] = []
        self.steered: list[str] = []
        self._redirect, self._steer = redirect, steer
        if supports_redirect:
            self._supports_active_turn_redirect = True

    def redirect(self, text):
        self.redirected.append(text)
        return self._redirect

    def steer(self, text):
        self.steered.append(text)
        return self._steer


def _standalone(agent, *, running):
    manager = SessionManager(agent_factory=lambda: agent)
    server = HermesACPAgent(session_manager=manager)
    state = manager.create_session(cwd="/tmp")
    with state.runtime_lock:
        state.is_running = running
    return server, state


@pytest.mark.asyncio
async def test_a_running_turn_takes_the_guidance_by_redirect():
    agent = _TurnAgent()
    server, state = _standalone(agent, running=True)
    assert await server.ext_method("session/steering", _params(session_id=state.session_id)) == INJECTED
    assert agent.redirected == ["use pytest"] and agent.steered == []
    assert state.queued_prompts == []


@pytest.mark.asyncio
async def test_a_runtime_without_redirect_steers_in_place():
    agent = _TurnAgent(supports_redirect=False)
    server, state = _standalone(agent, running=True)
    assert await server.ext_method("_session/steering", _params(session_id=state.session_id)) == INJECTED
    assert agent.redirected == [] and agent.steered == ["use pytest"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["rejected", "raises"])
async def test_a_running_turn_that_cannot_take_it_asks_for_a_prompt_and_queues_nothing(failure):
    agent = _TurnAgent(redirect=False)
    if failure == "raises":
        agent.redirect = MagicMock(side_effect=RuntimeError("turn ending"))
    server, state = _standalone(agent, running=True)
    assert await server.ext_method("session/steering", _params(session_id=state.session_id)) == PROMPT_REQUIRED
    # A queued prompt is not steering: the client resends the text itself.
    assert state.queued_prompts == []


@pytest.mark.asyncio
async def test_an_idle_session_asks_for_a_prompt_and_touches_no_turn():
    agent = _TurnAgent()
    server, state = _standalone(agent, running=False)
    for idle in ("promptRequired", None):
        assert await server.ext_method("session/steering", _params(session_id=state.session_id, idle=idle)) == PROMPT_REQUIRED
    assert agent.redirected == [] and agent.steered == []
    assert state.is_running is False


@pytest.mark.asyncio
async def test_an_idle_session_refuses_an_idle_behavior_it_cannot_honour():
    server, state = _standalone(_TurnAgent(), running=False)
    with pytest.raises(acp.RequestError) as caught:
        await server.ext_method("session/steering", _params(session_id=state.session_id, idle="startNewTurn"))
    assert caught.value.code == -32602
    assert state.is_running is False and state.queued_prompts == []


@pytest.mark.asyncio
async def test_an_unknown_session_and_unknown_methods_are_errors():
    server, _state = _standalone(_TurnAgent(), running=True)
    with pytest.raises(acp.RequestError) as caught:
        await server.ext_method("session/steering", _params(session_id="nope"))
    assert caught.value.code == -32002
    with pytest.raises(acp.RequestError) as caught:
        await server.ext_method("session/other", _params())
    assert caught.value.code == -32601


class _WatchedLock:
    """A ``threading.Lock`` that records the moment someone has to wait for it."""

    def __init__(self):
        self._lock = threading.Lock()
        self.contended = threading.Event()

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            self.contended.set()
            self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()


@pytest.mark.asyncio
async def test_steering_waits_for_the_runtime_lock_off_the_event_loop():
    """``prompt()`` flips ``is_running`` under ``runtime_lock``; steering decides under the same lock,
    so a turn being claimed is seen as running, never half-started. It waits in a worker thread:
    the event loop stays free while the lock is held."""
    agent = _TurnAgent()
    server, state = _standalone(agent, running=False)
    state.runtime_lock = _WatchedLock()
    with state.runtime_lock:
        answer = asyncio.ensure_future(server.ext_method("session/steering", _params(session_id=state.session_id)))
        assert await asyncio.to_thread(state.runtime_lock.contended.wait, 5)  # the loop is still running
        assert not answer.done()
        state.is_running = True
    assert await asyncio.wait_for(answer, 5) == INJECTED
    assert agent.redirected == ["use pytest"]


# ---- gateway agent ----------------------------------------------------------------------------


def _gateway(rpc, *, admission="mine"):
    agent = GatewayACPAgent()
    agent._gateway, agent._conn = AsyncMock(), AsyncMock()
    agent._gateway.rpc.side_effect = rpc
    agent._snapshots["s"] = {"execution_generation": 7}
    if admission:
        agent._admissions["s"] = admission
    return agent


@pytest.mark.asyncio
async def test_the_gateway_steers_this_editors_running_turn():
    calls = []

    async def rpc(method, **params):
        calls.append((method, params))
        if method == "prompt.receipt":
            return {"admission_id": "mine", "status": "started", "execution_generation": 9}
        return {"status": "queued", "text": params["text"], "execution_generation": 9}

    agent = _gateway(rpc)
    assert await agent.ext_method("session/steering", _params()) == INJECTED
    assert calls == [
        ("prompt.receipt", {"session_id": "s", "admission_id": "mine"}),
        ("session.steer", {"session_id": "s", "text": "use pytest", "execution_generation": 9}),
    ]


@pytest.mark.asyncio
async def test_the_gateway_follows_a_held_session_alias():
    async def rpc(method, **params):
        assert params["session_id"] == "s", params
        if method == "prompt.receipt":
            return {"admission_id": "mine", "status": "started", "execution_generation": 9}
        return {"status": "queued"}

    agent = _gateway(rpc)
    agent._aliases["held"] = "s"
    assert await agent.ext_method("session/steering", _params(session_id="held")) == INJECTED


@pytest.mark.asyncio
async def test_the_gateway_with_no_prompt_in_flight_asks_for_a_prompt_without_an_rpc():
    rpc = AsyncMock()
    agent = _gateway(rpc, admission=None)
    assert await agent.ext_method("session/steering", _params()) == PROMPT_REQUIRED
    rpc.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steer_reply",
    [GatewayRPCError("stale_generation"), {"status": "rejected", "delivered": False}],
)
async def test_the_gateway_turn_that_ended_or_rejected_asks_for_a_prompt(steer_reply):
    async def rpc(method, **params):
        if method == "prompt.receipt":
            return {"admission_id": "mine", "status": "started", "execution_generation": 9}
        if isinstance(steer_reply, Exception):
            raise steer_reply
        return steer_reply

    assert await _gateway(rpc).ext_method("session/steering", _params()) == PROMPT_REQUIRED


@pytest.mark.asyncio
async def test_the_gateway_waiting_behind_another_clients_turn_is_not_steered():
    calls = []

    async def rpc(method, **params):
        calls.append(method)
        return {"admission_id": "mine", "status": "queued", "execution_generation": None}

    assert await _gateway(rpc).ext_method("session/steering", _params()) == PROMPT_REQUIRED
    assert calls == ["prompt.receipt"]


@pytest.mark.asyncio
async def test_a_refusal_other_than_a_finished_turn_is_an_error_not_a_prompt_request():
    async def rpc(method, **params):
        if method == "prompt.receipt":
            return {"admission_id": "mine", "status": "started", "execution_generation": 9}
        raise GatewayRPCError("unsupported_control")

    with pytest.raises(GatewayRPCError, match="unsupported_control"):
        await _gateway(rpc).ext_method("session/steering", _params())


@pytest.mark.asyncio
async def test_the_gateway_rejects_unknown_sessions_methods_and_idle_behaviors():
    agent = _gateway(AsyncMock(), admission=None)
    with pytest.raises(acp.RequestError) as caught:
        await agent.ext_method("session/steering", _params(session_id="nope"))
    assert caught.value.code == -32002
    with pytest.raises(acp.RequestError) as caught:
        await agent.ext_method("session/other", _params())
    assert caught.value.code == -32601
    with pytest.raises(acp.RequestError) as caught:
        await agent.ext_method("session/steering", _params(idle="startNewTurn"))
    assert caught.value.code == -32602
