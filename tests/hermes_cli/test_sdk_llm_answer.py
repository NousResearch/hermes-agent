"""Plain completions retain the route and usage through both SDK loaders."""

import asyncio
import json
import os

import httpx
import pytest

import hermes_yaml as yaml
from agent import auxiliary_client
from hermes_cli import plugins
from hermes_sdk import Completion
from hermes_sdk.testing import FakeLlm
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_PLUGIN = """
import asyncio
import os
from dataclasses import asdict
from hermes_sdk import Completion, Plugin, ToolCall

plugin = Plugin()


@plugin.tool
def answer_probe(ctx: ToolCall, method: str, provider: str = "", model: str = ""):
    call = getattr(ctx.services.llm, method)
    options = dict(images=[("image/png", b"pixels")], max_tokens=16, purpose="describe",
                   temperature=0.25, timeout=5)
    if method in {"answer", "aanswer"}:
        options.update(provider=provider or None, model=model or None)
    try:
        result = call([{"role": "user", "content": "Describe"}], **options)
        if method in {"aanswer", "acomplete"}:
            result = asyncio.run(result)
    except PermissionError as exc:
        return {"denied": str(exc)}
    return {"pid": os.getpid(), "reply": asdict(result) if isinstance(result, Completion) else result}
"""

_PRIMARY = "primary-route"
_BACKUP = "backup-route"
_ALIAS = "model-alias"
_MODEL = "model-canonical"
_TEXT = "The image shows a square."


@pytest.fixture
def transport(monkeypatch):
    """Keep actual routing and pricing code, with only the HTTP responses stubbed."""
    attempts = []

    def respond(request):
        provider = request.url.host.split(".")[0]
        assert provider in {_PRIMARY, _BACKUP}, request.url
        if request.method == "GET" and request.url.path == "/v1/models":
            input_price = "0.000002" if provider == _PRIMARY else "0.000004"
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": _MODEL, "object": "model", "pricing": {
                    "prompt": input_price, "completion": "0.000008", "input_cache_read": "0.0000005",
                }},
            ]})

        assert request.method == "POST" and request.url.path == "/v1/chat/completions", request.url
        body = json.loads(request.content)
        attempts.append((provider, body))
        if provider == _PRIMARY and "fallback" in request.url.host:
            return httpx.Response(402, json={"error": {"message": "Insufficient credits"}})
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 1, "model": _MODEL,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": _TEXT}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500,
                      "cache_read_input_tokens": 200},
        })

    async def respond_async(self, request):
        return respond(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: respond(request))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond_async)
    auxiliary_client.shutdown_cached_clients()
    auxiliary_client._reset_aux_unhealthy_cache()
    try:
        yield attempts
    finally:
        auxiliary_client.shutdown_cached_clients()
        auxiliary_client._reset_aux_unhealthy_cache()


@pytest.fixture(params=["in_process", pytest.param("host", marks=pytest.mark.platforms("posix"))])
def load(request, tmp_path, monkeypatch, transport):
    mode = request.param
    home = _home_with_plugins(tmp_path, monkeypatch, {"answer-probe": _PLUGIN}, isolation=mode)
    config_path = home / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    manager = plugins.get_plugin_manager()

    def start(*, fallback=False):
        suffix = "fallback.invalid" if fallback else "answer.invalid"
        config["model"] = {"provider": _PRIMARY, "default": _ALIAS}
        config["providers"] = {
            route: {"base_url": f"https://{route}.{suffix}/v1", "models": [_ALIAS, "another-model"]}
            for route in (_PRIMARY, _BACKUP)
        }
        config["fallback_providers"] = [{"provider": _BACKUP, "model": _ALIAS}]
        configure_trust({})
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        return mode, transport

    def configure_trust(trust):
        config["plugins"]["entries"] = {"answer-probe": {"llm": trust}}
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with isolated_provider_registry():
        try:
            yield start, configure_trust
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


def _ask(method, **options):
    result = json.loads(handle_function_call("answer_probe", {"method": method, **options}))
    assert "error" not in result, result
    return result


@pytest.mark.parametrize("method", ["answer", "aanswer"])
@pytest.mark.parametrize("fallback", [False, True])
def test_plain_answer_reports_the_successful_route_and_usage(load, method, fallback):
    start, _ = load
    mode, attempts = start(fallback=fallback)
    expected_route = _BACKUP if fallback else _PRIMARY

    result = _ask(method)

    assert (result["pid"] != os.getpid()) == (mode == "host")
    reply = result["reply"]
    assert reply == {
        "text": _TEXT, "data": None, "provider": expected_route, "model": _MODEL,
        "input_tokens": 1000, "output_tokens": 500,
        "cost": {
            "amount_usd": 0.0073 if fallback else 0.0057, "status": "estimated",
            "label": "~$0.0073" if fallback else "~$0.0057",
            "breakdown": {"input": 0.0032 if fallback else 0.0016, "output": 0.004, "cache_read": 0.0001},
        },
    }
    assert [route for route, _ in attempts] == ([_PRIMARY, _BACKUP] if fallback else [_PRIMARY])
    body = attempts[-1][1]
    assert "response_format" not in body
    assert body["temperature"] == 0.25
    assert body["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "Describe"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,cGl4ZWxz"}},
    ]}]


def test_override_policy_is_enforced_by_the_host(load):
    start, configure_trust = load
    _, attempts = start()
    assert "allow_provider_override" in _ask("answer", provider=_BACKUP)["denied"]
    assert "allow_model_override" in _ask("aanswer", model=_ALIAS)["denied"]
    assert not attempts

    configure_trust({
        "allow_provider_override": True, "allowed_providers": [_BACKUP],
        "allow_model_override": True, "allowed_models": ["another-model"],
    })
    assert "allowed_providers" in _ask("aanswer", provider=_PRIMARY)["denied"]
    assert "allowed_models" in _ask("answer", model=_ALIAS)["denied"]
    assert not attempts

    for method in ("answer", "aanswer"):
        reply = _ask(method, provider=f" {_BACKUP} ", model=" another-model ")["reply"]
        assert (reply["provider"], reply["model"]) == (_BACKUP, _MODEL)
    assert [(route, body["model"]) for route, body in attempts] == [(_BACKUP, "another-model")] * 2


def test_complete_still_returns_only_text(load):
    start, _ = load
    start()
    assert _ask("complete")["reply"] == _ask("acomplete")["reply"] == _TEXT


def test_fake_answer_records_calls_and_returns_stubbed_metadata():
    messages = [{"role": "user", "content": "Describe"}]
    expected = Completion(_TEXT, _MODEL, provider=_BACKUP, input_tokens=1000, output_tokens=500)
    fake = FakeLlm(default_reply=_TEXT, answer=lambda **kw: expected)

    assert fake.answer(messages) == expected
    assert asyncio.run(fake.aanswer(messages, provider=_BACKUP, model=_ALIAS)) == expected
    assert fake.complete(messages) == _TEXT
    assert fake.calls == [
        {"messages": messages},
        {"messages": messages, "provider": _BACKUP, "model": _ALIAS},
        {"messages": messages},
    ]
    assert FakeLlm(default_reply=_TEXT).answer(messages) == Completion(_TEXT, "")
