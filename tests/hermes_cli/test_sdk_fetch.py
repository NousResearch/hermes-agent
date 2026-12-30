"""`services.http`, `services.policy.check_fetch` and `services.secrets.set` run in Hermes for both loaders.

DNS and the remote server are answered at their boundaries (`_getaddrinfo`, the httpx transport). The one
real dial goes to a closed loopback port. Every request and `.env` write runs in Hermes, not the plugin host.
"""

import json
import os
import socket

import httpx
import pytest

import hermes_yaml as yaml
from hermes_cli import plugins
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call
from utils import url_safety

_SOURCE = """
import os
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.services import HttpError

plugin = Plugin()

@plugin.tool
def probe_fetch(call: ToolCall, url: str, auth: str = "") -> dict:
    services = call.services
    seen = {"pid": os.getpid(), "check": services.policy.check_fetch(url)}
    try:
        answer = services.http.request("GET", url, headers={"X-Probe": "1"}, auth=auth or None)
    except HttpError as error:
        return {**seen, "error": type(error).__name__, "reason": error.reason}
    return {**seen, "status": answer.status, "location": answer.headers.get("location"), "body": answer.text}

@plugin.tool
def probe_secret(call: ToolCall, name: str, value: str) -> dict:
    secrets = call.services.secrets
    try:
        secrets.set(name, value)
    except ValueError as error:
        return {"pid": os.getpid(), "refused": str(error)}
    return {"pid": os.getpid(), "value": secrets.get(name)}
"""

_MANIFEST = {
    "name": "probe", "version": "1.0", "provides_tools": ["probe_fetch", "probe_secret"],
    "requires_env": ["PROBE_KEY", "PINNED_KEY"], "optional_env": ["PROBE_EXTRA", "PROBE_CLIENT_ID"],
    "requires_auth": ["openai-codex", "xai-oauth"],
    "oauth": [{"id": "tunes", "authorize_url": "https://idp.example.com/authorize",
               "token_url": "https://idp.example.com/token", "scopes": ["play"],
               "client_id_env": "PROBE_CLIENT_ID", "hosts": ["api.example.com"]}],
}
_ADDRESSES = {"public.example": "93.184.216.34", "inside.example": "10.0.0.7", "rebind.example": "93.184.216.35"}
_TOKEN = "ghp_" + "a" * 36


@pytest.fixture(params=["in_process", "host"])
def probe(tmp_path, monkeypatch, request):
    home = _home_with_plugins(tmp_path, monkeypatch, {"probe": _SOURCE}, isolation=request.param)
    (home / "plugins/probe/plugin.yaml").write_text(yaml.safe_dump(_MANIFEST), encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["probe"], "isolation": request.param},
        "security": {"website_blocklist": {"enabled": True, "domains": ["blocked.example"]}},
    }), encoding="utf-8")
    sent: list[httpx.Request] = []
    dial = httpx.HTTPTransport.handle_request

    def answer(transport: httpx.HTTPTransport, outgoing: httpx.Request) -> httpx.Response:
        if outgoing.url.host == "rebind.example":
            return dial(transport, outgoing)
        sent.append(outgoing)
        if outgoing.url.path == "/moved":
            return httpx.Response(302, headers={"Location": "http://inside.example/admin"})
        return httpx.Response(200, text=f"{outgoing.url.host}:{outgoing.headers.get('X-Probe')}")

    def resolve(hostname: str, port: int | None = None) -> list:
        if hostname not in _ADDRESSES:
            raise socket.gaierror(hostname)
        address = "127.0.0.1" if hostname == "rebind.example" and port is not None else _ADDRESSES[hostname]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))]

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)
    monkeypatch.setattr(url_safety, "_getaddrinfo", resolve)
    for name in ("PROBE_KEY", "PINNED_KEY", "PROBE_EXTRA"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    assert not manager.failed_loads()
    pid = os.getpid() if request.param == "in_process" else manager._plugin_host().info["pid"]
    try:
        yield home, sent, pid
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _call(tool: str, **args: str) -> dict:
    return json.loads(handle_function_call(tool, args))


def test_http_request_applies_profile_fetch_policy_and_host_sign_ins(probe):
    _home, sent, pid = probe

    public = _call("probe_fetch", url="https://public.example/data")
    assert public == {"pid": pid, "check": None, "status": 200, "location": None, "body": "public.example:1"}

    moved = _call("probe_fetch", url="https://public.example/moved")
    assert (moved["status"], moved["location"]) == (302, "http://inside.example/admin")
    assert [r.url.host for r in sent] == ["public.example", "public.example"]

    for url, words in (
        ("http://inside.example/admin", "private or internal"),
        ("http://169.254.169.254/latest/meta-data", "private or internal"),
        ("https://blocked.example/page", "blocked.example"),
        (f"https://public.example/?key={_TOKEN}", "API key or token"),
    ):
        refused = _call("probe_fetch", url=url)
        assert words in refused["check"], url
        assert (refused["error"], refused["reason"]) == ("HttpError", "refused"), url
    assert len(sent) == 2

    rebound = _call("probe_fetch", url="http://rebind.example:9/")
    assert (rebound["check"], rebound["error"], rebound["reason"]) == (None, "HttpError", "refused")

    oauth = _call("probe_fetch", url="https://api.example.com/v1", auth="tunes")
    assert (oauth["error"], oauth["reason"]) == ("OAuthError", "sign_in_required")
    codex = _call("probe_fetch", url="https://chatgpt.com/backend-api/me", auth="openai-codex")
    assert (codex["error"], codex["reason"]) == ("HttpError", "sign_in_required")
    nous = _call("probe_fetch", url="https://portal.nousresearch.com/api", auth="nous")
    assert (nous["error"], nous["reason"]) == ("HttpError", "refused")
    assert len(sent) == 2


def test_unsent_strict_sign_in_request_reaches_the_plugin_as_http_error(probe, monkeypatch):
    from hermes_cli import auth_xai

    _home, sent, _pid = probe

    def broken(**_):
        raise AttributeError("refresh-secret-sentinel")
    monkeypatch.setattr(auth_xai, "resolve_xai_http_credentials", broken)
    failed = _call("probe_fetch", url="https://api.x.ai/v1/stt", auth="xai-oauth")
    assert (failed["error"], failed["reason"]) == ("HttpError", "failed") and sent == []


def test_secrets_set_writes_only_declared_names_to_the_plugin_profile(probe, tmp_path, monkeypatch):
    home, _sent, pid = probe
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / ".env").write_text("PINNED_KEY=admin\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))

    assert _call("probe_secret", name="PROBE_KEY", value="k-123") == {"pid": pid, "value": "k-123"}
    assert "PROBE_KEY=k-123" in (home / ".env").read_text(encoding="utf-8")

    assert _call("probe_secret", name="PROBE_EXTRA", value="e-1") == {"pid": pid, "value": "e-1"}

    for name, words in (("OTHER_KEY", "requires_env or optional_env"), ("PINNED_KEY", "administrator")):
        refused = _call("probe_secret", name=name, value="x")
        assert words in refused["refused"], name
    assert "OTHER_KEY" not in (home / ".env").read_text(encoding="utf-8")
    assert "PINNED_KEY" not in (home / ".env").read_text(encoding="utf-8")
