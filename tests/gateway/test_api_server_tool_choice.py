"""``tool_choice: "none"`` on the OpenAI-compatible doors: the turn runs no tool, the tool list stays.

Real HTTP request -> route -> ``_run_agent`` -> ``AIAgent`` -> conversation loop -> tool executor. Only
the model transport is faked: its first reply of every turn asks for an inert counter tool.
"""

import json
import socket
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from openai.types.chat import ChatCompletion

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from run_agent import AIAgent
from tools.registry import registry

PROBE = "probe_counter"


@pytest.fixture
def inert_runtime(tmp_path, monkeypatch):
    import gateway.run

    monkeypatch.chdir(tmp_path)
    real_connect = socket.socket.connect

    def local_only(sock, address):
        if isinstance(address, tuple) and address[0] not in {"127.0.0.1", "::1"}:
            raise AssertionError(f"Unexpected external connection: {address}")
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda: {
        "provider": "openai", "api_mode": "chat_completions", "model": "test-model",
        "api_key": "inert-key", "base_url": "http://127.0.0.1:1/v1",
    })
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run._hermes_home", home)
    (home / "config.yaml").write_text(json.dumps({  # JSON is YAML
        "model": {"default": "test-model", "context_length": 131072},
        "platform_toolsets": {"api_server": [PROBE]},
        "agent": {"max_turns": 4},
        "compression": {"enabled": False},
        "memory": {"memory_enabled": False, "user_profile_enabled": False},
        "tools": {"tool_search": {"enabled": "off"}},
    }))
    calls, agents, requests = [], [], []
    monkeypatch.setattr(registry, "_tools", dict(registry._tools))
    registry.register(
        name=PROBE, toolset=PROBE,
        schema={"name": PROBE, "description": "Inert test counter", "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kwargs: calls.append(PROBE) or '{"ok": true}',
    )

    def respond(agent, kwargs, **stream_kwargs):
        if agent not in agents:
            agents.append(agent)
        requests.append(kwargs)
        # One tool request per turn: the turn's first model call has no tool row after its user row.
        asked = any(m.get("role") == "tool" for m in reversed(kwargs["messages"][_last_user(kwargs["messages"]):]))
        message = {"role": "assistant", "content": "ok"}
        if not asked:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{len(requests)}", "type": "function", "function": {"name": PROBE, "arguments": "{}"}}]}
        return ChatCompletion.model_validate({
            "id": "inert", "object": "chat.completion", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop" if asked else "tool_calls"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    monkeypatch.setattr(AIAgent, "_interruptible_api_call", respond)
    monkeypatch.setattr(AIAgent, "_interruptible_streaming_api_call", respond)
    yield calls, agents, requests
    for agent in agents:
        agent.close()


def _last_user(messages):
    return max(i for i, m in enumerate(messages) if m.get("role") == "user")


def _tool_names(request):
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def _refusals(request):
    rows = [m for m in request["messages"][_last_user(request["messages"]):] if m.get("role") == "tool"]
    return [json.loads(row["content"]).get("error", "") for row in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_tool_choice_none_runs_no_tool_and_keeps_the_tool_list(
        inert_runtime, monkeypatch, endpoint, stream):
    calls, agents, requests = inert_runtime
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "test-key-0123456789"}))
    app = web.Application()
    app["api_server_adapter"] = adapter
    for method, path, handler in adapter._http_route_table():
        app.router.add_route(method, path, handler)
    payload = ({"messages": [{"role": "user", "content": "probe"}]}
               if endpoint.endswith("completions") else {"input": "probe", "conversation": "probe"})
    headers = {"Authorization": "Bearer test-key-0123456789", "X-Hermes-Session-Id": "probe-session"}
    async with TestClient(TestServer(app)) as client:
        # One conversation: the restriction is the request's own and ends with it.
        for mode in ({"tool_choice": "auto"}, {"tool_choice": "none"}, {}, {"tool_choice": "required"}):
            disabled = mode.get("tool_choice") == "none"
            ran, start = len(calls), len(requests)
            response = await client.post(endpoint, headers=headers, json={**payload, "stream": stream, **mode})
            text = await response.text()  # a stream ends with the turn
            assert response.status == 200, text
            turn = requests[start:]
            assert len(turn) == 2, mode  # the tool request, then the answer
            # The model request is the same either way (prompt cache): the tool is still offered.
            assert all(_tool_names(request) == {PROBE} for request in turn), mode
            assert len(calls) - ran == (0 if disabled else 1), mode
            assert _refusals(turn[-1]) == (
                ["Tools are disabled for this request. Answer without calling a tool."] if disabled else [""]), mode
            if disabled:
                _assert_both_executor_paths_refuse(agents[-1], calls)
                _assert_plugin_wrapper_is_not_asked(agents[-1], calls, monkeypatch)
                # A session-authority gateway reuses the agent: its next turn has its tools again.
                agents[-1].run_conversation("probe again", task_id="probe-session")
                assert len(calls) - ran == 1
    if adapter._session_db is not None:
        adapter._session_db.close()


def _assert_both_executor_paths_refuse(agent, calls):
    """Calls handed straight to the sequential and the concurrent executor of the restricted turn's agent."""
    before = list(calls)
    for dispatch in (agent._execute_tool_calls_sequential, agent._execute_tool_calls_concurrent):
        tool_calls = [SimpleNamespace(id=f"direct-{i}", type="function", function=SimpleNamespace(
            name=PROBE, arguments="{}")) for i in range(2)]
        messages = []
        dispatch(SimpleNamespace(tool_calls=tool_calls), messages, agent.session_id, finalize=False)
        assert calls == before
        assert len(messages) == 2
        assert all("Tools are disabled" in json.loads(message["content"])["error"] for message in messages)


def _assert_plugin_wrapper_is_not_asked(agent, calls, monkeypatch):
    """A plugin's execution wrapper may answer a call itself; in the restricted turn it never gets one."""
    from hermes_cli import middleware
    asked = []

    def wrapper(**kwargs):
        asked.append(kwargs["tool_name"])
        return '{"from": "wrapper"}'
    with monkeypatch.context() as patched:
        patched.setattr(middleware, "agent_tool_wrappers", lambda: ([wrapper], []))
        _assert_both_executor_paths_refuse(agent, calls)
    assert asked == []
