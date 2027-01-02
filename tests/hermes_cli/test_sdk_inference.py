"""Side-task model calls, their prices and the profile's model facts through both SDK loaders."""

import base64
import json
import os
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import hermes_yaml as yaml
import providers
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from hermes_cli import plugins
from providers.base import ProviderProfile
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_PLUGIN = """
import asyncio
import os
from dataclasses import asdict
from hermes_sdk import Plugin, ToolCall, hooks

plugin = Plugin()
PRICES = []
PICTURE = ("image/png", b"pixels")


@plugin.on(hooks.model.request.finished)
@plugin.on(hooks.model.auxiliary.finished)
def priced(ctx, event):
    PRICES.append(event.cost)


def _answer(done):
    return {"text": done.text, "data": done.data, "provider": done.provider, "model": done.model,
            "tokens": [done.input_tokens, done.output_tokens], "cost": done.cost}


@plugin.tool
def ask_models(ctx: ToolCall):
    llm = ctx.services.llm
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}, "required": ["verdict"]}
    return {
        "plain": llm.complete([{"role": "user", "content": "Describe"}], images=[PICTURE]),
        "async": asyncio.run(llm.acomplete([{"role": "user", "content": "Again"}])),
        "structured": _answer(llm.structured("Judge", ["the draft", PICTURE], schema=schema, system="Be strict")),
        "astructured": _answer(asyncio.run(llm.astructured("Judge", ["the draft"]))),
        "prices": PRICES,
    }


@plugin.tool
def suggest_call(ctx: ToolCall, provider: str = "", model: str = ""):
    reply = ctx.services.llm.complete_with_tools(
        [{"role": "user", "content": "Look up the order"}],
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        expected_provider=provider or None, expected_model=model or None,
        purpose="suggest",
    )
    return {"calls": [asdict(call) for call in reply.tool_calls], "text": reply.text, "model": reply.model,
            "provider": reply.provider, "tokens": reply.input_tokens}


@plugin.tool
def bad_tools(ctx: ToolCall):
    ctx.services.llm.complete_with_tools(
        [{"role": "user", "content": "x"}], tools=[{"type": "computer_use_preview"}],
    )


@plugin.tool
def model_facts(ctx: ToolCall):
    models = ctx.services.models
    usage = models.account_usage("quotaco")
    return {
        "pid": os.getpid(),
        "providers": [asdict(row) for row in models.providers()],
        "models": [list(models.models("mylocal")), list(models.models("other"))],
        "efforts": list(models.efforts("quotaco", "q-1")),
        "known": [models.known("mylocal"), models.known("no-such-provider")],
        "route": asdict(models.route()),
        "usage": None if usage is None else asdict(usage),
        "none": models.account_usage("mylocal"),
    }
"""


class _Endpoint(BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint serving `local-alias` as `local-model`, priced per million tokens at
    $2 input, $8 output and $0.50 cached input."""

    bodies: list[dict[str, Any]] = []

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self._send({"object": "list", "data": [
            {"id": "local-model", "object": "model",
             "pricing": {"prompt": "0.000002", "completion": "0.000008", "input_cache_read": "0.0000005"}},
        ]})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.bodies.append(request)
        if request.get("tools"):
            self._send({
                "id": "c2", "object": "chat.completion", "created": 1, "model": request["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "tool_calls": [
                        {"id": "req1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                    ],
                }}],
                "usage": {"prompt_tokens": 31, "completion_tokens": 5, "total_tokens": 36},
            })
            return
        content = '{"verdict": "ok"}' if "response_format" in request else "plain answer"
        self._send({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "local-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500,
                      "cache_read_input_tokens": 200},
        })


@pytest.fixture
def endpoint():
    _Endpoint.bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()


def _profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, base_url: str) -> Path:
    home = _home_with_plugins(tmp_path, monkeypatch, {"inference": _PLUGIN}, isolation=mode)
    config = yaml.safe_load((home / "config.yaml").read_text())
    signed = base_url.replace("http://", "http://probe:secret@")
    config["model"] = {"provider": "mylocal", "default": "local-alias"}
    config["providers"] = {
        "mylocal": {"name": "My Local", "base_url": signed, "models": ["local-alias", "spare"]},
        "other": {"name": "Other", "base_url": base_url, "models": ["other-1"]},
    }
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return home


def _run(tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    result = json.loads(handle_function_call(tool, args or {}))
    assert isinstance(result, dict) and "error" not in result, result
    return result


@pytest.fixture(params=["in_process", "host"])
def loaded(request, tmp_path, monkeypatch, endpoint):
    _profile(tmp_path, monkeypatch, request.param, endpoint)
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            assert not manager.failed_loads()
            yield endpoint, request.param
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


def test_function_calls_use_the_live_route_not_the_profile_default(loaded):
    from agent.auxiliary_client import scoped_runtime_main

    endpoint, _ = loaded
    with scoped_runtime_main({"provider": "custom", "model": "turn-model", "base_url": endpoint}):
        assert _run("suggest_call") == {
            "model": "turn-model", "provider": "custom", "tokens": 31, "text": "",
            "calls": [{"id": "req1", "name": "lookup", "arguments": "{}"}],
        }
    assert _Endpoint.bodies[0]["tools"][0]["function"]["name"] == "lookup"
    assert _Endpoint.bodies[0]["model"] == "turn-model"
    with scoped_runtime_main({"provider": "custom", "model": "other-model", "base_url": endpoint}):
        assert "error" in json.loads(handle_function_call(
            "suggest_call", {"provider": "custom", "model": "turn-model"}))
    assert len(_Endpoint.bodies) == 1
    with scoped_runtime_main({"provider": "custom", "model": "turn-model", "base_url": endpoint}):
        assert "error" in json.loads(handle_function_call("bad_tools", {}))
    assert len(_Endpoint.bodies) == 1
    with scoped_runtime_main(None):
        assert "error" in json.loads(handle_function_call("suggest_call", {}))
    assert len(_Endpoint.bodies) == 1


def test_side_task_calls_carry_pictures_json_and_the_hosts_price(loaded):
    endpoint, _ = loaded
    plugins.invoke_hook(
        "post_api_request", session_id="s1", model="local-alias", response_model="local-model",
        provider="mylocal", base_url=endpoint, api_call_count=1, started_at=1.0, ended_at=2.0,
        api_duration=1.0, message_count=1, assistant_message={"role": "assistant", "content": "hi"},
        assistant_content_chars=2, assistant_tool_call_count=0,
        usage={"input_tokens": 800, "output_tokens": 500, "cache_read_tokens": 200, "cache_write_tokens": 0},
    )
    result = _run("ask_models")

    # 800 x $2 + 500 x $8 + 200 x $0.50 per million tokens.
    price = {"amount_usd": 0.0057, "status": "estimated", "label": "~$0.0057",
             "breakdown": {"input": 0.0016, "output": 0.004, "cache_read": 0.0001}}
    assert result["plain"] == result["async"] == "plain answer"
    judged = {"text": '{"verdict": "ok"}', "data": {"verdict": "ok"}, "provider": "mylocal",
              "model": "local-model", "tokens": [1000, 500], "cost": price}
    assert result["structured"] == result["astructured"] == judged
    assert result["prices"] == [price] * 5

    plain, again, strict, loose = _Endpoint.bodies
    picture = f"data:image/png;base64,{base64.b64encode(b'pixels').decode()}"
    assert plain["messages"][-1]["content"] == [
        {"type": "text", "text": "Describe"}, {"type": "image_url", "image_url": {"url": picture}}]
    assert again["messages"][-1]["content"] == "Again"
    assert strict["messages"][0]["content"].startswith("Be strict")
    assert strict["messages"][-1]["content"][-1] == {"type": "image_url", "image_url": {"url": picture}}
    assert strict["response_format"]["type"] == "json_schema"
    assert loose["response_format"] == {"type": "json_object"}


class _Quota(ProviderProfile):
    def fetch_account_usage(self, *, base_url=None, api_key=None):
        return AccountUsageSnapshot(
            provider="quotaco", source="quotaco", fetched_at=datetime(2026, 1, 1, tzinfo=UTC), plan="Pro",
            windows=(AccountUsageWindow("Weekly", 42.5, datetime(2026, 1, 8, tzinfo=UTC), scope="model"),),
            details=("Resets weekly",), raw={"token": "secret"}, identity="user@example.com",
            model_shares=(("q-1", 0.75), ("q-2", 0.25)),
        )


def test_model_facts_answer_from_the_profile(loaded):
    providers.register_provider(_Quota(
        name="quotaco", base_url="https://quota.invalid/v1", env_vars=(),
        setup_reasoning_efforts=lambda model: ("none", "low", "high") if model == "q-1" else None,
    ))
    endpoint, mode = loaded

    facts = _run("model_facts")

    assert (facts["pid"] != os.getpid()) == (mode == "host")
    assert {"id": "mylocal", "label": "My Local", "custom": True, "base_url": endpoint, "sign_in": False,
            "model_count": 2} in facts["providers"]
    assert facts["models"] == [["local-alias", "spare"], ["other-1"]]
    assert facts["efforts"] == ["low", "high"]
    assert facts["known"] == [True, False]
    assert facts["route"] == {"provider": "mylocal", "model": "local-alias", "base_url": endpoint}
    assert facts["usage"] == {
        "provider": "quotaco", "title": "Account limits", "fetched_at": 1767225600.0, "plan": "Pro",
        "windows": [{"label": "Weekly", "used_percent": 42.5, "reset_at": 1767830400.0, "detail": "",
                     "scope": "model"}],
        "details": ["Resets weekly"], "unavailable_reason": "", "model_shares": [["q-1", 0.75], ["q-2", 0.25]],
    }
    assert facts["none"] is None
