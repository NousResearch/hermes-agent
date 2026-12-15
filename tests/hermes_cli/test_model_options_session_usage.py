"""A resumed agent's usage belongs to its credential AND its endpoint, not the ambient profile."""

import json
import threading
from types import SimpleNamespace

import httpx
import pytest

from agent import account_usage, account_usage_cache as cache
from hermes_cli.inventory import _apply_usage
from tui_gateway.methods_complete_helpers import _model_picker_context

NATIVE = "https://openrouter.ai/api/v1"
MIRROR = "https://mirror.invalid/api/v1"
A, B = "sk-or-v1-synthetic-A", "sk-or-v1-synthetic-B"


@pytest.fixture
def calls(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile"))
    monkeypatch.setenv("OPENAI_API_KEY", A)
    for name in ("OPENAI_BASE_URL", "OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "CUSTOM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    seen = []

    def get(client, url, headers):
        key = headers["Authorization"].split()[1]
        base, path = url.rsplit("/", 1)
        seen.append((base, key, path))
        remaining = 45 if base == MIRROR else 77 if key == B else 8
        return httpx.Response(200, request=httpx.Request("GET", url), json={"data": {"limit": 100, "limit_remaining": remaining}})

    monkeypatch.setattr(httpx.Client, "get", get)
    yield seen
    join()


def join():
    for worker in threading.enumerate():
        if worker.name == "hermes-account-usage-refresh":
            worker.join(10)
            assert not worker.is_alive()


def row(key, url, provider="openrouter"):
    ctx = _model_picker_context(SimpleNamespace(provider=provider, model="m", api_key=key, base_url=url))
    result = {"slug": provider, "authenticated": True}
    _apply_usage([result], context=ctx)
    wire = json.dumps(result)
    assert not any(value in wire or value in repr(ctx) for value in (A, B))
    assert "api_key" not in wire and "base_url" not in wire
    return result.get("usage")


@pytest.mark.parametrize("reverse", [False, True])
def test_session_switches_do_not_inherit_another_route_or_poll_ambient(calls, reverse):
    routes = [(B, NATIVE, 23), (B, MIRROR, 55), (A, NATIVE, 92)]
    if reverse:
        routes.reverse()
    for key, base, expected in routes:
        assert not row(key, base)
        join()
        assert calls[-2:] == [(base, key, "credits"), (base, key, "key")]
        assert row(key, base)["windows"][0]["used_percent"] == pytest.approx(expected)
    for key, base, expected in reversed(routes):
        assert row(key, base + "/")["windows"][0]["used_percent"] == pytest.approx(expected)
    assert len(calls) == 6


def test_late_mirror_completion_and_429_cannot_replace_or_bench_native(calls, monkeypatch):
    started, release = threading.Event(), threading.Event()
    original = httpx.Client.get

    def blocked(client, url, headers):
        if url.startswith(MIRROR):
            started.set()
            assert release.wait(10)
        return original(client, url, headers=headers)

    monkeypatch.setattr(httpx.Client, "get", blocked)
    assert not row(A, MIRROR)
    try:
        assert started.wait(5)
        assert account_usage.fetch_account_usage("openrouter", base_url=NATIVE, api_key=A)
    finally:
        release.set()
        join()
    cache.note_rate_limited("openrouter", 600, identity_id=cache._token_identity("openrouter", A), base_url=MIRROR)
    assert row(A, MIRROR)["last_known"]["windows"][0]["used_percent"] == pytest.approx(55)
    assert row(A, NATIVE)["windows"][0]["used_percent"] == pytest.approx(92)


@pytest.mark.parametrize("key,url", [(None, NATIVE), (lambda: B, NATIVE), (B, ""), (B, "https://u:p@mirror.invalid")])
def test_unproven_session_never_inherits_ambient_or_calls_a_token_source(calls, key, url):
    assert account_usage.fetch_account_usage("openrouter", base_url=NATIVE, api_key=A)
    calls.clear()
    assert not row(key, url)
    join()
    assert not calls


def test_codex_and_anthropic_explicit_routes_never_use_an_ambient_login(calls, monkeypatch):
    seen = []

    def get(url, headers, **kwargs):
        seen.append((url, headers["Authorization"][-1]))
        return {"rate_limit": {"primary_window": {"used_percent": 48, "limit_window_seconds": 18000}}}

    monkeypatch.setattr(account_usage, "_get_json", get)
    assert not row(B, MIRROR, "openai-codex")
    join()
    assert row(B, MIRROR, "openai-codex")["windows"][0]["used_percent"] == 48
    assert seen == [(MIRROR + "/api/codex/usage", "B")]
    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload", lambda token: seen.append(token[-1:]) or {
        "five_hour": {"utilization": 0.23}})
    oauth = "sk-ant-oat01-synthetic-B"
    assert not row(oauth, MIRROR, "anthropic")
    assert not row("sk-ant-api03-test", "https://api.anthropic.com", "anthropic")
    assert not row(oauth, "https://api.anthropic.com", "anthropic")
    join()
    assert row(oauth, "https://api.anthropic.com", "anthropic")["windows"][0]["used_percent"] == 23
    assert seen[1:] == ["B"]


def test_portal_plan_requires_same_inference_grant_and_endpoint(calls, monkeypatch):
    from hermes_cli import auth

    state = {"agent_key": A, "inference_base_url": NATIVE}
    monkeypatch.setattr(auth, "get_provider_auth_state", lambda _: state)
    for key, url, allowed in [(A, NATIVE, True), (B, NATIVE, False), (A, MIRROR, False)]:
        ctx = _model_picker_context(SimpleNamespace(provider="nous", model="m", api_key=key, base_url=url))
        assert ctx.allow_nous_plan() is allowed
        result = {"slug": "nous", "plan_usage": {"kind": "usage_window"}, "usage": {"windows": []}}
        _apply_usage([result], context=ctx)
        assert ("plan_usage" in result) is allowed
        assert ("usage" in result) is allowed
