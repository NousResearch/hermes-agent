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


@pytest.fixture
def bound_mirror(calls, tmp_path, request):
    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    provider = getattr(request, "param", "openrouter")
    (home / "auth.json").write_text(json.dumps({"credential_pool": {"openrouter": [{
        "id": "b", "source": "manual:api_key", "auth_type": "api_key", "priority": 0,
        "label": "secondary", "access_token": B, "base_url": NATIVE}]}}))
    (home / "config.yaml").write_text(json.dumps({
        "model": {"provider": provider, "default": "openai/gpt-4o"},
        "providers": {"mirror": {"base_url": MIRROR, "api_key": B}},
    }))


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


def test_picker_keeps_primary_selection_but_reads_usage_on_the_serving_route(calls, bound_mirror, monkeypatch):
    from hermes_cli import inventory
    from tui_gateway.contracts.config_free_tier_control import ModelOptionsResult

    primary = {"model": "picked", "provider": "custom", "requested_provider": "custom:mirror",
               "base_url": MIRROR, "api_key": B}
    agent = SimpleNamespace(provider="openrouter", model="backup", base_url=NATIVE, api_key=A,
                            _provider_fallback_active=True, _primary_runtime=primary)
    ctx = _model_picker_context(agent)
    assert (ctx.current_model, ctx.current_provider, ctx.current_base_url) == ("picked", "custom:mirror", MIRROR)
    assert (agent.model, agent.provider) == ("backup", "openrouter")
    monkeypatch.setattr("hermes_cli.model_switch.list_authenticated_providers", lambda **kw: [])
    monkeypatch.setattr(inventory, "_prewarm_pricing_async", lambda *a, **kw: None)
    payload = inventory.build_model_options_payload(ctx)
    ModelOptionsResult.model_validate(payload)
    assert (payload["model"], payload["provider"]) == ("picked", "custom:mirror")
    assert payload["serving_fallback"] == {"model": "backup", "provider": "openrouter"}
    assert not any(secret in json.dumps(payload) for secret in (A, B))
    _apply_usage([{"slug": "openrouter", "authenticated": True}], context=ctx)
    join()
    assert calls == [(NATIVE, A, "credits"), (NATIVE, A, "key")]


def test_picker_only_uses_a_complete_provider_fallback_selection(calls):
    agent = SimpleNamespace(provider="openrouter", model="current", base_url=NATIVE, api_key=A,
                            _fallback_activated=True, _provider_fallback_active=False,
                            _primary_runtime={"model": "old", "provider": "other"})
    assert _model_picker_context(agent).current_model == "current"
    agent._provider_fallback_active = True
    agent._primary_runtime = {"model": "incomplete"}
    assert _model_picker_context(agent).current_model == "current"
    agent._primary_runtime = {"model": "current", "provider": "other", "base_url": None}
    ctx = _model_picker_context(agent)
    assert (ctx.current_model, ctx.current_provider, ctx.current_base_url) == ("current", "other", "")


@pytest.mark.parametrize("reverse", [False, True])
def test_session_switches_do_not_inherit_another_route_or_poll_ambient(calls, reverse, bound_mirror):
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


def test_late_mirror_completion_and_429_cannot_replace_or_bench_native(calls, monkeypatch, bound_mirror):
    started, release = threading.Event(), threading.Event()
    original = httpx.Client.get

    def blocked(client, url, headers):
        if url.startswith(MIRROR):
            started.set()
            assert release.wait(10)
        return original(client, url, headers=headers)

    monkeypatch.setattr(httpx.Client, "get", blocked)
    assert not row(B, MIRROR)
    try:
        assert started.wait(5)
        assert account_usage.fetch_account_usage("openrouter", base_url=NATIVE, api_key=B)
    finally:
        release.set()
        join()
    cache.note_rate_limited("openrouter", 600, identity_id=cache._token_identity("openrouter", B), base_url=MIRROR)
    assert row(B, MIRROR)["last_known"]["windows"][0]["used_percent"] == pytest.approx(55)
    assert row(B, NATIVE)["windows"][0]["used_percent"] == pytest.approx(23)


@pytest.mark.parametrize("key,url", [(None, NATIVE), (lambda: B, NATIVE), (B, ""), (B, "https://u:p@mirror.invalid")])
def test_unproven_session_never_inherits_ambient_or_calls_a_token_source(calls, key, url):
    assert account_usage.fetch_account_usage("openrouter", base_url=NATIVE, api_key=A)
    calls.clear()
    assert not row(key, url)
    join()
    assert not calls


@pytest.mark.parametrize("bound_mirror", ["openai-codex"], indirect=True)
def test_codex_and_anthropic_explicit_routes_never_use_an_ambient_login(calls, monkeypatch, bound_mirror):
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


@pytest.mark.asyncio
async def test_canonical_session_options_use_retained_route_not_profile(calls, monkeypatch, tmp_path, bound_mirror):
    from gateway import session_config

    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    (home / ".env").write_text(f"OPENAI_API_KEY={A}\n")
    agent = SimpleNamespace(provider="openrouter", model="openai/gpt-4o", api_key=B, base_url=MIRROR)
    owner = SimpleNamespace(profile_id=str(home), agent=lambda _: agent, runner=None,
                            sessions={"s": SimpleNamespace(source=None)}, authorize=lambda *args: None)
    actor = SimpleNamespace(profile_id=str(home), capabilities={"session:read"})
    connection = SimpleNamespace(authority=owner, actor=actor)
    ref = SimpleNamespace(session_id="s")
    # Only the real usage worker is allowed to issue the synthetic HTTP requests.
    monkeypatch.setattr("hermes_cli.inventory._prewarm_pricing_async", lambda *args, **kwargs: None)
    for _ in range(2):
        result = await session_config.model_options(connection, ref, {"session_id": "s", "explicit_only": True})
        join()
    assert calls == [(MIRROR, B, "credits"), (MIRROR, B, "key")]
    active = next(provider for provider in result["providers"] if provider["slug"] == "openrouter")
    assert active["usage"]["windows"][0]["used_percent"] == pytest.approx(55)
    assert not any(secret in json.dumps(result) for secret in (A, B))
    assert MIRROR not in json.dumps(active["usage"])
    owner.agent = lambda _: None
    result = await session_config.model_options(connection, ref, {"explicit_only": True})
    join()
    assert not any(provider.get("usage") for provider in result["providers"])
    assert len(calls) == 2


# A cold chat (no retained agent) and a provider no session route can prove (plugin subscriptions)
# still list every pooled account, each read under its own credential.
@pytest.mark.parametrize("session", ["proven", "cold", "plugin"])
def test_retained_session_preserves_multi_account_picker_without_aggregate(calls, tmp_path, monkeypatch, session):
    from hermes_cli.inventory import session_picker_context

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    slug = "acme-sub" if session == "plugin" else "openrouter"
    rows = [{"id": label, "label": label, "source": "manual", "auth_type": "api_key", "priority": i,
             "access_token": key, "base_url": NATIVE} for i, (label, key) in enumerate((("one", A), ("two", B)))]
    (home / "auth.json").write_text(json.dumps({"credential_pool": {slug: rows}}))

    def read():
        if session != "cold":
            return row(B, NATIVE, slug)
        result = {"slug": slug, "authenticated": True}
        _apply_usage([result], context=session_picker_context(None, session_requested=True))
        return result.get("usage")

    read()
    join()
    usage = read()
    assert "windows" not in usage and "last_known" not in usage
    assert {account["label"] for account in usage["accounts"]} == {"one", "two"}
    if session != "plugin":  # the synthetic plugin has no usage reader: metadata rows only
        assert sorted(account["windows"][0]["used_percent"] for account in usage["accounts"]) == pytest.approx([23, 92])


@pytest.mark.parametrize("chat,slug,visible", [
    ("cold", "acme-sub", True), ("cold", "chat-provider", False), ("plugin", "acme-sub", True)])
def test_single_login_usage_survives_chats_that_cannot_claim_it(calls, monkeypatch, chat, slug, visible):
    """Only the cold chat's own provider row is ambiguous; no other single login loses its reading."""
    from datetime import UTC, datetime

    from hermes_cli.inventory import session_picker_context

    reading = account_usage.AccountUsageSnapshot(
        provider=slug, source="test", fetched_at=datetime.now(UTC),
        windows=(account_usage.AccountUsageWindow(label="Weekly", used_percent=8.0),))
    monkeypatch.setattr(cache, "has_account_usage", lambda _: True)
    monkeypatch.setattr(cache, "cached_account_usage", lambda *_, **__: reading)
    monkeypatch.setattr(cache, "refresh_account_usage_async", lambda _: [])
    policy = SimpleNamespace(provider="chat-provider", base_url=None, model="m")
    agent = SimpleNamespace(provider=slug, model="m", api_key=B, base_url="process://acme") if chat == "plugin" else None
    result = {"slug": slug, "authenticated": True}
    _apply_usage([result], context=session_picker_context(agent, policy=policy, session_requested=True))
    assert bool(result.get("usage")) is visible

    # With nothing cached yet the row says a reading is on its way, so an open picker asks again.
    reading = None
    result = {"slug": slug, "authenticated": True}
    _apply_usage([result], context=session_picker_context(agent, policy=policy, session_requested=True))
    assert bool(result.get("usage_pending")) is visible and not result.get("usage")


@pytest.mark.parametrize("chat_provider,allowed", [("openai-codex", True), ("nous", False)])
def test_cold_chat_hides_the_portal_plan_only_on_its_own_provider(calls, chat_provider, allowed):
    from hermes_cli.inventory import session_picker_context

    policy = SimpleNamespace(provider=chat_provider, base_url=None, model="m")
    assert session_picker_context(None, policy=policy, session_requested=True).allow_nous_plan() is allowed


@pytest.mark.parametrize("provider", ["openrouter", "openai-codex"])
def test_inherited_credential_is_not_a_destination_binding(provider, calls, bound_mirror):
    assert not row(A, MIRROR, provider)
    join()
    assert not calls
    ctx = _model_picker_context(SimpleNamespace(provider=provider, model="m", api_key=B,
                                base_url=MIRROR, _client_kwargs={"default_query": {"tenant": "t"}}))
    assert not ctx.session_route.proven()


@pytest.mark.parametrize("bound_mirror", ["openai-codex"], indirect=True)
def test_codex_aliases_share_one_cooldown(calls, bound_mirror, monkeypatch):
    def limited(url, headers, **kwargs):
        calls.append(url)
        raise httpx.HTTPStatusError("limited", request=httpx.Request("GET", url),
                                    response=httpx.Response(429, headers={"Retry-After": "600"}))

    monkeypatch.setattr(account_usage, "_get_json", limited)
    for url in (MIRROR, MIRROR + "/codex"):
        assert not row(B, url, "openai-codex")
        join()
    assert calls == [MIRROR + "/api/codex/usage"]
    assert cache._key("openai-codex", "same", MIRROR) == cache._key("openai-codex", "same", MIRROR + "/codex")

@pytest.mark.parametrize("pooled", [False, True])
def test_ambient_override_never_redirects_an_unbound_login(calls, tmp_path, monkeypatch, pooled):
    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    slug = "openai-codex"
    state = {"providers": {slug: {"tokens": {"access_token": A, "refresh_token": "fixture"}}}}
    if pooled:
        state = {"credential_pool": {slug: [{"id": "m", "auth_type": "oauth", "source": "manual:device_code",
                  "access_token": A, "base_url": "https://chatgpt.com/backend-api/codex"}]}}
    (home / "auth.json").write_text(json.dumps(state))
    (home / "config.yaml").write_text(json.dumps({"model": {"provider": slug, "base_url": MIRROR},
                                                 "providers": {"mirror": {"base_url": MIRROR, "api_key": B}}}))
    monkeypatch.setattr(account_usage, "_get_json", lambda *a, **kw: calls.append(True))
    result = {"slug": slug, "authenticated": True}
    _apply_usage([result])
    join()
    assert not calls and not result.get("usage")

@pytest.mark.parametrize("field", ["key_env", "api_key_env"])
def test_declared_mirror_key_is_bound_only_to_its_endpoint(calls, tmp_path, monkeypatch, field):
    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("TEST_MIRROR_SECRET", B)
    mirror = {"base_url": MIRROR, field: "TEST_MIRROR_SECRET"}
    cfg = {"model": {"provider": "openrouter", "base_url": MIRROR}, "providers": {"acme": mirror}}
    (home / "config.yaml").write_text(json.dumps(cfg))
    assert not row(B, NATIVE)
    assert not row(A, MIRROR)
    join()
    assert not calls
    assert not row(B, MIRROR)
    join()
    assert row(B, MIRROR)["windows"][0]["used_percent"] == pytest.approx(55)
    calls.clear()
    monkeypatch.delenv("TEST_MIRROR_SECRET")
    assert not row(B, MIRROR)
    assert not row(A, MIRROR)
    join()
    assert not calls


@pytest.mark.parametrize("multi", [False, True])
def test_restored_codex_pool_uses_resolver_seeded_native_grant(calls, tmp_path, monkeypatch, multi):
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.auth_constants import DEFAULT_CODEX_BASE_URL
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    slug = "openai-codex"
    tokens = {"access_token": "offline-codex-A", "refresh_token": "offline-refresh-A"}
    auth = home / "auth.json"
    auth.write_text(json.dumps({"providers": {slug: {"tokens": tokens}}}))
    (home / "config.yaml").write_text(json.dumps({"model": {"provider": slug, "default": "gpt-5"}}))
    runtime = resolve_runtime_provider(requested=slug, target_model="gpt-5")
    entries = read_credential_pool(slug)
    assert len(entries) == 1 and entries[0]["source"] == "device_code"
    if multi:
        entries.append(dict(entries[0], id="manual", label="manual", source="manual:device_code", priority=1,
                            access_token="offline-codex-B", refresh_token="offline-refresh-B"))
    auth.write_text(json.dumps({"credential_pool": {slug: entries}}))

    def get(url, headers, **kwargs):
        who = headers["Authorization"][-1]
        calls.append((url, who))
        return {"rate_limit": {"primary_window": {"used_percent": 90 if who == "A" else 42,
                                                 "limit_window_seconds": 18000}}}

    monkeypatch.setattr(account_usage, "_get_json", get)
    assert runtime["base_url"] == DEFAULT_CODEX_BASE_URL
    assert not row(runtime["api_key"], MIRROR, slug)
    assert not row("unknown", DEFAULT_CODEX_BASE_URL, slug)
    join()
    assert not calls
    row(runtime["api_key"], runtime["base_url"], slug)
    join()
    usage = row(runtime["api_key"], runtime["base_url"], slug)
    if multi:
        assert "windows" not in usage
        assert sorted(account["windows"][0]["used_percent"] for account in usage["accounts"]) == [42, 90]
    else:
        assert usage["windows"][0]["used_percent"] == 90
    assert sorted(calls) == [("https://chatgpt.com/backend-api/wham/usage", label) for label in ("AB" if multi else "A")]


def test_numbered_openrouter_pool_rechecks_its_declared_secret(calls, monkeypatch):
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("OPENROUTER_API_KEY", A)
    monkeypatch.setenv("OPENROUTER_API_KEY_2", B)
    resolve_runtime_provider(requested="openrouter", target_model="openai/gpt-4o")
    entries = read_credential_pool("openrouter")
    assert {entry["source"] for entry in entries} == {"env:OPENROUTER_API_KEY", "env:OPENROUTER_API_KEY_2"}
    assert not row(B, MIRROR)
    join()
    assert not calls
    row(B, NATIVE)
    join()
    usage = row(B, NATIVE)
    assert sorted(account["windows"][0]["used_percent"] for account in usage["accounts"]) == pytest.approx([23, 92])
    calls.clear()
    monkeypatch.setenv("OPENROUTER_BASE_URL", MIRROR)
    assert not row(B, NATIVE)
    join()
    assert not calls
    monkeypatch.delenv("OPENROUTER_BASE_URL")
    monkeypatch.delenv("OPENROUTER_API_KEY_2")
    assert not row(B, NATIVE)
    join()
    assert not calls


@pytest.mark.parametrize("provider", ["openrouter", "openai-codex"])
def test_retained_mirror_uses_its_declaration_not_the_new_default(calls, tmp_path, provider):
    from agent.allowance.route import destination_bound

    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    cfg = {"model": {"provider": "anthropic"}, "providers": {provider: {"base_url": MIRROR, "api_key": B}}}
    (home / "config.yaml").write_text(json.dumps(cfg))
    assert destination_bound(provider, MIRROR, B)
    assert not destination_bound(provider, MIRROR, A)
    assert not destination_bound(provider, MIRROR + "/other", B)
    other = "openrouter" if provider == "openai-codex" else "openai-codex"
    assert not destination_bound(other, MIRROR, B)
    cfg["providers"][other] = {"base_url": MIRROR, "api_key": A}
    (home / "config.yaml").write_text(json.dumps(cfg))
    assert not destination_bound(provider, MIRROR, B)


@pytest.mark.parametrize("override", [
    {"base_url": ""}, {"base_url": MIRROR}, {"source": "unknown"}, {"auth_type": "api_key"},
])
def test_unproven_automatic_row_does_not_authorize_either_destination(calls, tmp_path, override):
    from agent.allowance.route import destination_bound
    from hermes_cli.auth_constants import DEFAULT_CODEX_BASE_URL

    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    entry = {"id": "one", "source": "device_code", "access_token": B, "auth_type": "oauth",
             "base_url": DEFAULT_CODEX_BASE_URL, **override}
    slug = "openai-codex"
    (home / "auth.json").write_text(json.dumps({"credential_pool": {slug: [entry]}}))
    assert not destination_bound(slug, DEFAULT_CODEX_BASE_URL, B)
    assert not destination_bound(slug, MIRROR, B)


@pytest.mark.parametrize("conflict", ["sibling", "openrouter", "triple"])
def test_codex_session_requires_one_owner_across_aliases(calls, tmp_path, monkeypatch, conflict):
    from agent.allowance.route import destination_bound

    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    slug = "openai-codex"
    aliases = (MIRROR, MIRROR + "/codex")
    providers = {slug: {"base_url": aliases[1], "api_key": B}}
    config = home / "config.yaml"
    config.write_text(json.dumps({"providers": providers}))

    def get(url, headers, **kwargs):
        calls.append(url)
        return {"rate_limit": {"primary_window": {"used_percent": 42, "limit_window_seconds": 18000}}}

    monkeypatch.setattr(account_usage, "_get_json", get)
    row(B, aliases[0], slug)
    join()
    assert row(B, aliases[1], slug)["windows"][0]["used_percent"] == 42
    calls.clear()
    providers[conflict] = {"base_url": aliases[0], "api_key": A}
    if conflict == "triple":
        manual = {"source": "manual:device_code", "base_url": MIRROR, "access_token": B, "auth_type": "oauth"}
        (home / "auth.json").write_text(json.dumps({"credential_pool": {slug: [manual]}}))
        providers["openrouter"] = {"base_url": aliases[0], "api_key": B}
    config.write_text(json.dumps({"providers": providers}))
    for url in aliases:
        for key in (A, B):
            assert not destination_bound(slug, url, key)
            assert not row(key, url, slug)
    join()
    assert not calls


@pytest.fixture
def numbered_grant(calls, tmp_path, monkeypatch):
    import os

    from hermes_cli import env_loader

    home = tmp_path / "profile"
    home.mkdir(exist_ok=True)
    name = "OPENROUTER_API_KEY_2"
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", {"OPENROUTER_API_KEY": A})
    monkeypatch.setattr(env_loader, "_DOTENV_PUBLISHED", {})
    monkeypatch.setattr(env_loader, "_RELOAD_RECEIPTS", {})
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set())
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", A)
    path = home / ".env"
    return home, name, path


@pytest.mark.parametrize("initial_load", [True, False])
def test_numbered_env_removal_revokes_warm_and_cold_usage(calls, numbered_grant, initial_load):
    import os

    from hermes_cli import env_loader
    from hermes_cli.config import reload_env
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home, name, path = numbered_grant
    path.write_text(f"{name}={B}\n")
    if initial_load:
        env_loader.load_hermes_dotenv(hermes_home=home, project_env=home / "absent", load_external_secrets=False)
    else:
        reload_env()
    resolve_runtime_provider(requested="openrouter", target_model="openai/gpt-4o")
    row(B, NATIVE)
    join()
    assert len(row(B, NATIVE)["accounts"]) == 2
    calls.clear()
    path.write_text("")
    reload_env()
    assert os.environ.get(name) == B  # reload policy is not changed by the picker
    assert not row(B, NATIVE)
    assert all(not acct["windows"] for acct in row(A, NATIVE)["accounts"] if acct["label"] == name)
    join()
    assert not calls
    rotated = "sk-or-v1-synthetic-C"
    path.write_text(f"{name}={rotated}\n")
    reload_env()
    row(rotated, NATIVE)
    join()
    assert [key for _, key, _ in calls] == [rotated, rotated]
    calls.clear()
    path.write_text("")
    reload_env()
    assert not row(rotated, NATIVE)
    assert not calls


@pytest.mark.parametrize("source", ["cold", "warm", "shell", "initial"])
def test_frozen_launch_grant_after_rotation_and_removal(calls, numbered_grant, monkeypatch, source, request):
    import os

    from agent.secret_scope import reset_multiplex_context, set_multiplex_context
    from hermes_cli import env_loader
    from hermes_cli.config import reload_env
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from tui_gateway import launch_profile_policy as policy

    home, name, path = numbered_grant
    monkeypatch.setattr(policy, "_snapshot", None)
    monkeypatch.setattr(policy, "_snapshot_dotenv_record", {})
    monkeypatch.setattr(policy, "_source_writes", {})
    monkeypatch.setattr(policy, "_snapshot_dotenv_names", frozenset())
    if source == "shell":
        monkeypatch.setenv(name, B)
    else:
        path.write_text(f"{name}={B}\n")
        if source == "initial":
            env_loader.load_hermes_dotenv(hermes_home=home, project_env=home / "absent", load_external_secrets=False)
        else:
            reload_env()
    resolve_runtime_provider(requested="openrouter", target_model="openai/gpt-4o")
    assert policy.capture_launch_env()[name] == B
    token = set_multiplex_context(True)
    request.addfinalizer(lambda: reset_multiplex_context(token))
    if source == "warm":
        with policy.launch_profile_runtime_scope(home):
            row(A, NATIVE)
            join()
            assert any(acct["label"] == name and acct["windows"] for acct in row(A, NATIVE)["accounts"])
    rotated = "sk-or-v1-synthetic-C"
    path.write_text(f"{name}={rotated}\n")
    if source == "initial":
        env_loader.load_hermes_dotenv(hermes_home=home, project_env=home / "absent", load_external_secrets=False)
    else:
        reload_env()
    with policy.launch_profile_runtime_scope(home):
        assert not row(B, NATIVE)
        if source == "warm":
            calls.clear()
            row(A, NATIVE)
            join()
            assert [key for _, key, _ in calls] == [rotated, rotated]
    path.write_text("")
    reload_env()
    assert os.environ[name] == rotated
    calls.clear()
    with policy.launch_profile_runtime_scope(home):
        assert policy.launch_secret_scope(home)[name] == B  # generic launch semantics unchanged
        row(A, NATIVE)
        join()
        accounts = row(A, NATIVE)["accounts"]
        assert any(acct["label"] == name and acct["windows"] for acct in accounts) == (source == "shell")
        assert any(key == B for _, key, _ in calls) == (source == "shell")
        assert all(key != rotated for _, key, _ in calls)
        assert any(acct["label"] == "OPENROUTER_API_KEY" and acct["windows"] for acct in accounts)


@pytest.mark.parametrize("name", ["OPENROUTER_API_KEY", "OPENAI_API_KEY"])
@pytest.mark.parametrize("shell", [False, True])
def test_native_env_usage_requires_current_grant(calls, numbered_grant, monkeypatch, request, name, shell):
    from agent.secret_scope import reset_multiplex_context, set_multiplex_context
    from hermes_cli.config import reload_env
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from tui_gateway import launch_profile_policy as policy

    home, _, path = numbered_grant
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(policy, "_snapshot", None)
    monkeypatch.setattr(policy, "_snapshot_dotenv_record", {})
    monkeypatch.setattr(policy, "_source_writes", {})
    monkeypatch.setattr(policy, "_snapshot_dotenv_names", frozenset())
    if shell:
        monkeypatch.setenv(name, B)
    else:
        path.write_text(f"{name}={B}\n")
        reload_env()
    resolve_runtime_provider(requested="openrouter", target_model="openai/gpt-4o")
    assert policy.capture_launch_env()[name] == B
    token = set_multiplex_context(True)
    request.addfinalizer(lambda: reset_multiplex_context(token))
    with policy.launch_profile_runtime_scope(home):
        row(B, NATIVE)
        join()
        assert row(B, NATIVE)["windows"][0]["used_percent"] == pytest.approx(23)
    path.write_text(f"{name}={A}\n")
    reload_env()
    with policy.launch_profile_runtime_scope(home):
        assert not row(B, NATIVE)
        row(A, NATIVE)
        join()
        assert row(A, NATIVE)["windows"][0]["used_percent"] == pytest.approx(92)
    path.write_text("")
    reload_env()
    calls.clear()
    with policy.launch_profile_runtime_scope(home):
        assert policy.launch_secret_scope(home)[name] == B
        assert not row(A, NATIVE)
        assert bool(row(B, NATIVE)) == shell
        ambient = {"slug": "openrouter", "authenticated": True}
        _apply_usage([ambient])
        join()
        assert bool(ambient.get("usage")) == shell
        assert bool(cache.cached_account_usage("openrouter")) == shell
        assert not calls


@pytest.mark.parametrize("field", ["key_env", "api_key_env"])
def test_declared_mirror_requires_current_env_source(calls, numbered_grant, field):
    from hermes_cli.config import reload_env

    home, name, path = numbered_grant
    mirror = {"base_url": MIRROR, field: name}
    (home / "config.yaml").write_text(json.dumps({"providers": {"acme": mirror}}))
    path.write_text(f"{name}={B}\n")
    reload_env()
    row(B, MIRROR)
    join()
    assert row(B, MIRROR)["windows"][0]["used_percent"] == pytest.approx(55)
    calls.clear()
    path.write_text("")
    reload_env()
    assert not row(B, MIRROR)
    join()
    assert not calls


@pytest.mark.parametrize("shape", ["providers", "custom_providers", "camel", "managed"])
@pytest.mark.parametrize("template", ["${MIRROR_SECRET}", "${env:MIRROR_SECRET}", "prefix-${MIRROR_SECRET}"])
def test_mirror_revalidates_interpolated_credentials(calls, numbered_grant, monkeypatch, shape, template):
    from hermes_cli.config import reload_env

    home, _, path = numbered_grant
    prefix = "prefix-" if template.startswith("prefix-") else ""
    entry = {"name": "acme", "api": MIRROR, "apiKey" if shape == "camel" else "api_key": template}
    config = {"providers": {"acme": entry}}
    if shape == "custom_providers":
        config = {"custom_providers": [entry]}
    if shape == "managed":
        managed = home / "managed"
        managed.mkdir()
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        (managed / "config.yaml").write_text(json.dumps({"providers": {"acme": {"api_key": template}}}))
        entry["api_key"] = B  # a shadowed literal must not authorize the expanded value
    (home / "config.yaml").write_text(json.dumps(config))
    path.write_text(f"MIRROR_SECRET={B}\n")
    reload_env()
    row(prefix + B, MIRROR)
    join()
    assert row(prefix + B, MIRROR)["windows"][0]["used_percent"] == pytest.approx(55)
    calls.clear()
    path.write_text("")
    reload_env()
    assert not row(prefix + B, MIRROR)
    join()
    assert not calls


@pytest.mark.parametrize("literal", [False, True])
def test_mirror_keeps_shell_or_literal_despite_revoked_fallback(calls, numbered_grant, monkeypatch, literal):
    from hermes_cli.config import reload_env

    home, name, path = numbered_grant
    monkeypatch.setenv("MIRROR_SHELL", B)
    entry = {"base_url": MIRROR, "api_key": B if literal else "${env:MIRROR_SHELL}", "key_env": name}
    (home / "config.yaml").write_text(json.dumps({"providers": {"acme": entry}}))
    path.write_text(f"{name}={B}\n")
    reload_env()
    path.write_text("")
    reload_env()
    row(B, MIRROR)
    join()
    assert row(B, MIRROR)["windows"][0]["used_percent"] == pytest.approx(55)
    assert [key for _, key, _ in calls] == [B, B]
