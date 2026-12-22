"""Price breakdowns, keyed price lookups, provider ids, speed tiers and lazy model helpers for SDK plugins."""

import json
import os
import subprocess
import sys
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, get_args

import pytest

import hermes_yaml as yaml
from agent.reasoning_effort import EFFORT_LADDER
from agent.usage_pricing import CanonicalUsage, CostResult, estimate_usage_cost
from hermes_cli import plugins
from hermes_cli.plugin_host_profiles import native_result, wire_result
from hermes_cli.plugin_sdk.facts import HostModels, event_cost, usage_cost
from hermes_sdk.models import ReasoningEffort, UsageCost, provider_http_client
from providers.model import cost_result
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_KEY = "pricing-key-1111"
_USAGE = {"input_tokens": 1000, "output_tokens": 100}

_PLUGIN = """
import os
from hermes_sdk import Plugin, ToolCall, hooks

plugin = Plugin()
COSTS = []


@plugin.on(hooks.model.request.finished)
def priced(ctx, event):
    COSTS.append(event.cost)


def tier(models, *route):
    try:
        return models.service_tier(*route)
    except ValueError as error:
        return str(error)


@plugin.tool
def model_parity(ctx: ToolCall):
    models = ctx.services.models
    return {
        "pid": os.getpid(),
        "costs": COSTS,
        "ids": [models.normalize_provider(name) for name in (" Claude ", "chatgpt", "ollama", "NoSuch", "")],
        "tiers": [tier(models, *route) for route in (
            ("anthropic", "claude-opus-5", "fast"), ("anthropic", "claude-opus-5", "ultrafast"),
            ("keyed", "claude-opus-5", "fast"), ("keyed", "m", "off"),
            ("anthropic", "claude-opus-5", "warp"), ("anthropic", "claude-opus-5", "auto"))],
        "efforts": list(models.efforts("no-such-provider", "m")),
    }
"""


class _KeyedEndpoint(BaseHTTPRequestHandler):
    """Lists prices per token only to a caller with the key, and records the credentials it was sent."""

    seen: list[str | None] = []

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        sent = self.headers.get("Authorization")
        self.seen.append(sent)
        if self.path != "/v1/models":
            self.send_error(404)
            return
        allowed = sent == f"Bearer {_KEY}"
        body = json.dumps({"object": "list", "data": [
            {"id": "m", "object": "model", "pricing": {"prompt": "0.000002", "completion": "0.000008"}},
        ]} if allowed else {"error": "key required"}).encode()
        self.send_response(200 if allowed else 401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def keyed():
    _KeyedEndpoint.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _KeyedEndpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _configure(home: Path, **config: object) -> None:
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump({**(yaml.safe_load(path.read_text()) if path.exists() else {}), **config}))


def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **config: object) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    _configure(home, **config)
    return home


_PRICED: UsageCost = {"amount_usd": 0.0028, "status": "estimated", "label": "~$0.0028",
                      "breakdown": {"input": 0.002, "output": 0.0008}}


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_plugins_read_costs_ids_and_tiers_in_both_loaders(tmp_path, monkeypatch, keyed, mode) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"parity": _PLUGIN}, isolation=mode)
    _configure(home, model={"provider": "keyed", "default": "m"}, providers={
        "keyed": {"base_url": keyed, "api_key": _KEY, "models": ["m"]},
        "ollama": {"base_url": "http://127.0.0.1:9/v1", "models": ["o"]}})
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            assert not manager.failed_loads()
            plugins.invoke_hook(
                "post_api_request", session_id="s1", model="m", response_model="m", provider="keyed", base_url=keyed,
                api_call_count=1, started_at=1.0, ended_at=2.0, api_duration=1.0, message_count=1,
                assistant_message={"role": "assistant", "content": "hi"}, assistant_content_chars=2,
                assistant_tool_call_count=0, usage=_USAGE)
            result = json.loads(handle_function_call("model_parity", {}))
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
    assert "error" not in result, result
    assert (result["pid"] != os.getpid()) == (mode == "host")
    assert result["costs"] == [_PRICED]
    assert _KEY not in json.dumps(result)
    assert result["ids"] == ["anthropic", "openai-codex", "ollama", "nosuch", ""]
    assert result["tiers"] == ["fast", None, None, "normal", "unknown service tier: warp", "unknown service tier: auto"]
    assert "ultra" in result["efforts"] and "persistent" not in result["efforts"]


@pytest.mark.parametrize("config", [
    {"model": {"provider": "custom", "default": "m", "base_url": "URL", "api_key": _KEY}},
    {"model": {"provider": "openrouter", "default": "x"}, "providers": {"keyed": {"base_url": "URL", "api_key": _KEY}}},
])
def test_prices_behind_a_key_use_the_key_configured_for_that_endpoint(tmp_path, monkeypatch, keyed, config) -> None:
    _home(tmp_path, monkeypatch, **json.loads(json.dumps(config).replace("URL", keyed)))
    provider = "keyed" if "providers" in config else "custom"
    payload = {"usage": _USAGE, "model": "m", "provider": provider, "base_url": keyed}
    assert event_cost(payload) == _PRICED
    # A completion names only its provider. Bare `custom` may have been served by any endpoint, so it has no price.
    completed = HostModels(lambda: tmp_path / ".hermes").usage_cost(provider, "m", _USAGE)
    assert completed == (_PRICED if provider == "keyed" else {"amount_usd": None, "status": "unknown", "label": "n/a"})


def test_a_configured_key_never_reaches_another_endpoint(tmp_path, monkeypatch, keyed) -> None:
    _home(tmp_path, monkeypatch, model={"provider": "custom", "default": "m", "base_url": "http://127.0.0.1:9/v1",
                                        "api_key": _KEY},
          providers={"other": {"base_url": "http://127.0.0.1:9/v2", "api_key": _KEY}})
    assert usage_cost("m", _USAGE, "custom", keyed) == {"amount_usd": None, "status": "unknown", "label": "n/a"}
    assert _KeyedEndpoint.seen and not any(_KEY in (sent or "") for sent in _KeyedEndpoint.seen)


def test_a_main_endpoint_with_a_minted_credential_gets_no_saved_key(tmp_path, monkeypatch, keyed) -> None:
    _home(tmp_path, monkeypatch, model={"provider": "azure-foundry", "default": "m", "base_url": keyed,
                                        "auth_mode": "entra_id"},
          providers={"twin": {"base_url": keyed, "api_key": _KEY}})
    assert usage_cost("m", _USAGE, "twin", keyed)["amount_usd"] is None
    assert not any(_KEY in (sent or "") for sent in _KeyedEndpoint.seen)


def test_breakdown_adds_up_and_merges_cache_write_tiers() -> None:
    usage = CanonicalUsage(input_tokens=1000, output_tokens=200, cache_read_tokens=5000, cache_write_tokens=3000,
                           reasoning_tokens=150, cache_write_by_ttl=(("1h", 1000),))
    cost = estimate_usage_cost("claude-sonnet-4-6", usage, provider="anthropic")
    parts = dict(cost.breakdown)
    # $3 input, $15 output, $0.30 read, $3.75 five-minute write and $6 one-hour write per million tokens.
    assert parts == {"input": Decimal("0.003"), "output": Decimal("0.003"), "cache_read": Decimal("0.0015"),
                     "cache_write": Decimal("0.0135")}
    assert sum(parts.values()) == cost.amount_usd
    assert estimate_usage_cost("gpt-6.1-sol", usage, provider="openai-codex").breakdown == ()


def test_a_provider_hooks_breakdown_is_checked_and_crosses_the_host_wire() -> None:
    priced: Any = {"amount_usd": 0.25, "status": "actual", "label": "$0.25"}
    assert cost_result(priced).breakdown == ()
    native = cost_result({**priced, "breakdown": {"input": 0.2, "request": 0.05}})
    assert isinstance(native, CostResult)
    assert native.breakdown == (("input", Decimal("0.2")), ("request", Decimal("0.05")))
    wire = json.loads(json.dumps(wire_result("get_usage_cost", native)))
    assert native_result("get_usage_cost", wire) == native
    with pytest.raises(ValueError, match="Unknown cost breakdown"):
        cost_result({**priced, "breakdown": {"reasoning": 0.1}})
    for bad in (-1, float("nan"), True, "0.1"):
        with pytest.raises(TypeError, match="breakdown"):
            cost_result({**priced, "breakdown": {"input": bad}})


def test_reasoning_effort_names_every_level_core_accepts() -> None:
    assert get_args(ReasoningEffort) == EFFORT_LADDER


def test_provider_http_client_applies_the_endpoints_tls_settings(tmp_path, monkeypatch) -> None:
    from agent import process_bootstrap

    _home(tmp_path, monkeypatch, providers={"lab": {"base_url": "https://lab.invalid/v1", "ssl_verify": False}})
    seen = []
    build = process_bootstrap.build_keepalive_http_client
    monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client",
                        lambda url, verify: seen.append(verify) or build(url, verify=verify))
    for url in ("https://lab.invalid/v1", "https://elsewhere.invalid/v1"):
        with provider_http_client(url) as client:
            assert client.timeout.read is None
            shared_timeout = client.timeout
    assert seen[0] is False and seen[1] is not False
    monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client", lambda url, verify: None)
    with provider_http_client("https://lab.invalid/v1") as client:
        assert client.timeout.read is None
        assert client.timeout == shared_timeout


def test_model_and_gemini_helpers_load_on_first_use_only(tmp_path) -> None:
    script = """
import importlib, sys
import hermes_sdk.gemini as gemini, hermes_sdk.models as models, hermes_sdk.testing
CORE = ("agent", "gateway", "hermes_cli", "providers", "tools", "persistence", "hermes_dir_acl", "httpx")
eager = [name for name in sys.modules if name.split(".")[0] in CORE]
assert not eager, eager
for module, exports in ((gemini, gemini._EXPORTS), (models, models._exports())):
    assert len(set(module.__all__)) == len(module.__all__)
    assert set(exports) <= set(module.__all__) <= set(dir(module))
    assert not hasattr(module, "NotARealExport")
    for name in module.__all__:
        value = getattr(module, name)
        if name in exports:
            assert value is getattr(importlib.import_module(exports[name]), name), name
assert set(gemini.__all__) == set(gemini._EXPORTS)
assert issubclass(models.OAuthLoginCancelled, models.AuthError)
assert gemini.gemini_version("google/gemini-3.8-flash") == (3, 8)
"""
    env = {**os.environ, "HERMES_HOME": str(tmp_path / "home")}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
