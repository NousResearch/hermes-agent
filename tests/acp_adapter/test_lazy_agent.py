"""LazyACPAgent: immediate initialize, single-thread background build, safe delegation."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import acp
import pytest
from acp.schema import AuthMethodAgent, TerminalAuthMethod

from acp_adapter.lazy_agent import LazyACPAgent


def _controlled_agent(monkeypatch, gate, real=None, error=None, auth_methods=None):
    """A LazyACPAgent whose background build blocks on ``gate`` (no real imports)."""
    def build(self):
        if error is not None:
            if not self._auth.done():
                self._auth.set_exception(error)
            self._future.set_exception(error)
            return
        # Computed early, exactly like the real _build does before importing gateway_server.
        self._auth.set_result(auth_methods if auth_methods is not None else [])
        gate.wait(10)
        with self._lock:
            self._real = real
            self._attach_locked()
        self._future.set_result(real)

    monkeypatch.setattr(LazyACPAgent, "_build", build)
    return LazyACPAgent()


@pytest.mark.asyncio
async def test_initialize_is_immediate_while_real_agent_is_importing(monkeypatch):
    gate = threading.Event()
    auth = [
        AuthMethodAgent(id="openrouter", name="openrouter runtime credentials", description="d"),
        TerminalAuthMethod(id="hermes-setup", name="Configure Hermes provider", type="terminal",
                           args=["--setup"], description="d"),
    ]
    agent = _controlled_agent(monkeypatch, gate, real=SimpleNamespace(), auth_methods=auth)
    try:
        response = await asyncio.wait_for(agent.initialize(protocol_version=1), timeout=2)
        assert response.protocol_version == acp.PROTOCOL_VERSION
        assert response.agent_info.name == "hermes-agent"
        assert response.agent_info.version
        assert response.agent_capabilities.load_session is True
        # authMethods comes from the background build_auth_methods() (full, incl. the provider),
        # not a terminal-only static subset — identical to the real agent's answer.
        assert [m.id for m in response.auth_methods] == ["openrouter", "hermes-setup"]
        assert not agent._future.done()  # answered before the background import finished
    finally:
        gate.set()


@pytest.mark.asyncio
async def test_initialize_delegates_once_real_agent_is_ready(monkeypatch):
    sentinel = object()
    real = SimpleNamespace(initialize=AsyncMock(return_value=sentinel))
    gate = threading.Event()
    gate.set()
    agent = _controlled_agent(monkeypatch, gate, real=real)
    await asyncio.wrap_future(agent._future)
    assert await agent.initialize() is sentinel
    real.initialize.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_session_waits_for_real_agent_and_delegates_kwargs(monkeypatch):
    real = SimpleNamespace(new_session=AsyncMock(return_value="session-response"))
    gate = threading.Event()
    agent = _controlled_agent(monkeypatch, gate, real=real)
    started = asyncio.Event()
    original = agent._ready_agent

    async def spy_ready():
        started.set()
        return await original()

    monkeypatch.setattr(agent, "_ready_agent", spy_ready)
    task = asyncio.create_task(agent.new_session(cwd="/tmp/x", mcp_servers=[]))
    # Deterministic sync point: the call has reached _ready_agent (no wall-clock sleep).
    await asyncio.wait_for(started.wait(), 5)
    assert not task.done()  # waits for the background agent, does not answer early
    gate.set()
    assert await asyncio.wait_for(task, 5) == "session-response"
    real.new_session.assert_awaited_once_with(cwd="/tmp/x", mcp_servers=[])


@pytest.mark.asyncio
async def test_background_import_failure_is_an_error_not_a_hang(monkeypatch):
    gate = threading.Event()
    agent = _controlled_agent(monkeypatch, gate, error=RuntimeError("import boom"))
    gate.set()
    with pytest.raises(acp.RequestError) as excinfo:
        await asyncio.wait_for(agent.new_session(cwd="/tmp/x"), timeout=5)
    assert "import boom" in str(excinfo.value)
    await agent.aclose()  # a failed build must not make shutdown raise either


@pytest.mark.asyncio
async def test_raw_initialize_observation_is_replayed_into_the_real_agent(monkeypatch):
    observed, attached = [], []
    real = SimpleNamespace(on_connect=attached.append, _observe_client_message=observed.append)
    gate = threading.Event()
    agent = _controlled_agent(monkeypatch, gate, real=real)
    observers = []
    conn = SimpleNamespace(_conn=SimpleNamespace(add_observer=observers.append))
    agent.on_connect(conn)
    assert len(observers) == 1
    event = SimpleNamespace(direction="incoming", message={"method": "initialize", "params": {}})
    observers[0](event)  # arrives before the real agent exists
    gate.set()
    await asyncio.wrap_future(agent._future)
    assert attached == [conn]
    assert observed == [event]


@pytest.mark.asyncio
async def test_aclose_returns_immediately_while_import_is_running(monkeypatch):
    gate = threading.Event()
    agent = _controlled_agent(monkeypatch, gate, real=SimpleNamespace())
    try:
        await asyncio.wait_for(agent.aclose(), timeout=1)
    finally:
        gate.set()


@pytest.mark.asyncio
async def test_aclose_delegates_to_the_real_agent(monkeypatch):
    real = SimpleNamespace(aclose=AsyncMock())
    gate = threading.Event()
    gate.set()
    agent = _controlled_agent(monkeypatch, gate, real=real)
    await asyncio.wrap_future(agent._future)
    await agent.aclose()
    real.aclose.assert_awaited_once()
