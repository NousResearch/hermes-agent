"""Dashboard write routes must answer 409, never ``200 {"ok": true}``, when the write is locked.

``save_config`` and ``save_env_value`` print their refusal to stderr and return, which a handler
cannot tell from a successful write. The toolset, terminal, MCP and memory-provider routes used to
answer ``ok`` for a write that never happened; ``PUT /api/config`` and ``PUT /api/env`` already
refused. These tests pin the shared guard (``web_routers._common``) on every route that writes
through those two functions.
"""

import pytest


def _client():
    try:
        from starlette.testclient import TestClient
    except ImportError:  # pragma: no cover — fastapi/starlette absent
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client


@pytest.fixture()
def managed(monkeypatch):
    """A package-manager install: config.yaml and .env are all locked."""
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)


def _pin_managed_env(tmp_path, monkeypatch, *keys: str) -> None:
    """Put *keys* in an administrator-pinned managed .env (the managed scope's #2 lock)."""
    managed_dir = tmp_path / "managed-scope"
    managed_dir.mkdir(exist_ok=True)
    (managed_dir / ".env").write_text("".join(f"{key}=admin-value\n" for key in keys))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed_dir))
    from hermes_cli import managed_scope

    managed_scope.invalidate_managed_cache()


def _assert_managed_refusal(response) -> None:
    assert response.status_code == 409, response.text
    assert "managed" in response.json()["detail"].lower()


# ── Toolsets ──────────────────────────────────────────────────────────────────

def test_toolset_toggle_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put("/api/tools/toolsets/web", json={"enabled": True}))


def test_toolset_provider_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(
        client.put("/api/tools/toolsets/web/provider", json={"provider": "Firecrawl"}))


def test_toolset_model_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(
        client.put("/api/tools/toolsets/image_gen/model", json={"model": "gpt-image-1"}))


def test_toolset_env_refuses_administrator_pinned_key(
    monkeypatch, tmp_path, _isolate_hermes_home
):
    client = _client()
    cfg = client.get("/api/tools/toolsets/web/config").json()
    keys = [e["key"] for prov in cfg["providers"] for e in prov.get("env_vars", [])]
    if not keys:  # pragma: no cover — build without an env-var-bearing web provider
        pytest.skip("no env-var-bearing web provider in this build")
    key = keys[0]
    monkeypatch.delenv(key, raising=False)  # a value left by an earlier file is not this write's
    _pin_managed_env(tmp_path, monkeypatch, key)

    response = client.put("/api/tools/toolsets/web/env", json={"env": {key: "sk-test"}})
    assert response.status_code == 409, response.text
    assert key in response.json()["detail"]
    from hermes_cli.config import get_env_value

    assert not get_env_value(key)


# ── Terminal backend ─────────────────────────────────────────────────────────

def test_terminal_backend_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put("/api/tools/terminal/backend", json={"backend": "local"}))


# ── MCP ──────────────────────────────────────────────────────────────────────

def test_mcp_add_server_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.post(
        "/api/mcp/servers", json={"name": "srv", "command": "npx", "args": ["-y", "pkg"]}))


def test_mcp_replace_servers_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put("/api/mcp/servers", json={"servers": {}}))


def test_mcp_remove_server_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.delete("/api/mcp/servers/anything"))


def test_mcp_bearer_token_refuses_administrator_pinned_key(
    monkeypatch, tmp_path, _isolate_hermes_home
):
    client = _client()
    from hermes_cli.mcp_config import _env_key_for_server

    key = _env_key_for_server("srv")
    _pin_managed_env(tmp_path, monkeypatch, key)

    response = client.post("/api/mcp/servers", json={
        "name": "srv", "url": "https://example.com/mcp", "auth": "header",
        "bearer_token": "Bearer sk-test",
    })
    assert response.status_code == 409, response.text
    assert key in response.json()["detail"]
    from hermes_cli.config import get_env_value

    assert not get_env_value(key)


def _seed_mcp_server(client, **server) -> None:
    """Add a server through the ordinary (unlocked) route so the home and config are real."""
    response = client.post("/api/mcp/servers", json={"name": "seeded", **server})
    assert response.status_code == 200, response.text


def test_mcp_enabled_toggle_refuses_managed_install(monkeypatch, _isolate_hermes_home):
    client = _client()
    _seed_mcp_server(client, command="npx", args=["-y", "pkg"])
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    _assert_managed_refusal(
        client.put("/api/mcp/servers/seeded/enabled", json={"enabled": False}))


def test_mcp_tools_filter_refuses_managed_install(monkeypatch, _isolate_hermes_home):
    client = _client()
    _seed_mcp_server(client, command="npx", args=["-y", "pkg"])
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    _assert_managed_refusal(
        client.put("/api/mcp/servers/seeded/tools", json={"exclude": ["write_file"]}))


def test_mcp_oauth_start_refuses_managed_install(monkeypatch, _isolate_hermes_home):
    client = _client()
    _seed_mcp_server(client, url="https://example.com/mcp", auth="oauth")
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    _assert_managed_refusal(client.post("/api/mcp/servers/seeded/auth"))


# ── Memory providers ─────────────────────────────────────────────────────────

def _declared_schema(*, secret_env: str | None = None):
    from plugins.memory.config_schema import (
        KIND_SECRET, STORAGE_FLAT_JSON, ProviderConfigSchema, ProviderField,
    )

    fields = [ProviderField(key="endpoint", label="Endpoint")]
    if secret_env:
        fields.append(ProviderField(key="api_key", label="API key", kind=KIND_SECRET,
                                    env_key=secret_env))
    return ProviderConfigSchema(name="fake_mem", label="Fake", storage=STORAGE_FLAT_JSON,
                                fields=tuple(fields))


def test_memory_provider_config_refuses_managed_install(monkeypatch, _isolate_hermes_home):
    client = _client()
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    monkeypatch.setattr(
        "hermes_cli.web_routers.memory_providers.get_provider_config_schema",
        lambda name: _declared_schema())
    _assert_managed_refusal(client.put(
        "/api/memory/providers/fake_mem/config",
        params={"surface": "declared"}, json={"values": {"endpoint": "http://localhost:8080"}}))


def test_memory_provider_setup_refuses_managed_install(monkeypatch, _isolate_hermes_home):
    client = _client()
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    _assert_managed_refusal(client.post(
        "/api/memory/providers/fake_mem/setup", json={"values": {"endpoint": "http://localhost"}}))


def test_memory_provider_secret_refuses_administrator_pinned_key(
    monkeypatch, tmp_path, _isolate_hermes_home
):
    client = _client()
    key = "TEST_MEMORY_PROVIDER_PINNED_KEY"
    _pin_managed_env(tmp_path, monkeypatch, key)
    monkeypatch.setattr(
        "hermes_cli.web_routers.memory_providers.get_provider_config_schema",
        lambda name: _declared_schema(secret_env=key))

    response = client.put(
        "/api/memory/providers/fake_mem/config",
        params={"surface": "declared"}, json={"values": {"api_key": "sk-test"}})
    assert response.status_code == 409, response.text
    assert key in response.json()["detail"]
    from hermes_cli.config import get_env_value

    assert not get_env_value(key)


def test_memory_provider_batch_refuses_before_writing_writable_field(
    monkeypatch, tmp_path, _isolate_hermes_home
):
    """A writable native value submitted with a later locked secret must not be saved."""
    client = _client()
    key = "TEST_MEMORY_PROVIDER_PINNED_KEY"
    _pin_managed_env(tmp_path, monkeypatch, key)
    monkeypatch.setattr(
        "hermes_cli.web_routers.memory_providers.get_provider_config_schema",
        lambda name: _declared_schema(secret_env=key))

    response = client.put(
        "/api/memory/providers/fake_mem/config",
        params={"surface": "declared"},
        json={"values": {"endpoint": "http://localhost:8080", "api_key": "sk-test"}})

    assert response.status_code == 409, response.text
    assert key in response.json()["detail"]
    from hermes_cli.config import get_env_value

    assert not get_env_value(key)
    # Whole-batch refusal: the writable field listed before the locked key never landed.
    payload = client.get(
        "/api/memory/providers/fake_mem/config", params={"surface": "declared"}).json()
    endpoint = next(field for field in payload["fields"] if field["key"] == "endpoint")
    assert endpoint["value"] == ""


# ── Reference guards the shared helper now backs ─────────────────────────────

def test_put_config_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put("/api/config", json={"config": {}}))

# ── Config editors and their sibling writers ─────────────────────────────────


def test_raw_config_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put(
        "/api/config/raw", json={"yaml_text": "agent:\n  max_turns: 10\n"}))


def test_memory_provider_select_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put("/api/memory/provider", json={"provider": "local"}))


def test_hook_create_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.post(
        "/api/ops/hooks", json={"event": "pre_tool_call", "command": "echo hi"}))


def test_hook_delete_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    response = client.request(
        "DELETE", "/api/ops/hooks",
        json={"event": "pre_tool_call", "command": "echo hi"})
    _assert_managed_refusal(response)


def test_dashboard_plugin_visibility_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.post(
        "/api/dashboard/plugins/demo/visibility", json={"hidden": True}))


def test_dashboard_theme_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put("/api/dashboard/theme", json={"name": "dark"}))


def test_dashboard_plugin_providers_refuse_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put(
        "/api/dashboard/plugin-providers", json={"context_engine": "default"}))


def test_webhook_enable_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.post("/api/webhooks/enable"))


def test_local_runtime_stop_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.post(
        "/api/local-models/server", json={"action": "stop"}))


def test_moa_save_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put("/api/model/moa", json={}))


def test_model_assignment_reset_refuses_managed_install(managed, _isolate_hermes_home):
    """The auxiliary reset path answered ok while save_config() dropped the write."""
    client = _client()
    _assert_managed_refusal(client.post("/api/model/set", json={
        "scope": "auxiliary", "task": "__reset__", "provider": "", "model": ""}))


def test_delegation_backends_refuse_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put(
        "/api/delegation/backends/model_map", json={"options": []}))


def test_custom_endpoint_create_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.post("/api/providers/custom-endpoints", json={
        "name": "ep", "base_url": "https://api.example.com/v1", "model": "m"}))


def test_custom_endpoint_activate_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(
        client.post("/api/providers/custom-endpoints/ep/activate"))


def test_custom_endpoint_delete_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.delete("/api/providers/custom-endpoints/ep"))


def test_messaging_platform_save_refuses_managed_install(managed, _isolate_hermes_home):
    client = _client()
    _assert_managed_refusal(client.put(
        "/api/messaging/platforms/telegram", json={"enabled": True}))


def test_messaging_platform_env_refuses_administrator_pinned_key(
    monkeypatch, tmp_path, _isolate_hermes_home
):
    client = _client()
    key = "TELEGRAM_ALLOWED_USERS"
    _pin_managed_env(tmp_path, monkeypatch, key)

    response = client.put(
        "/api/messaging/platforms/telegram", json={"clear_env": [key]})
    assert response.status_code == 409, response.text
    assert key in response.json()["detail"]


def test_whatsapp_onboarding_apply_refuses_managed_install(
    monkeypatch, managed, _isolate_hermes_home
):
    from types import SimpleNamespace

    from hermes_cli.web_routers import messaging

    async def _flush(_pairing_id):
        return None

    monkeypatch.setattr(messaging, "_wait_whatsapp_pairing_flush", _flush)
    monkeypatch.setattr(messaging, "_whatsapp_record_or_404", lambda _pairing_id: SimpleNamespace(
        status="connected", mode="bot", allowed_users="", account_phone="15550001",
        account_id="15550001", profile=None, proc=None))
    client = _client()
    _assert_managed_refusal(client.post(
        "/api/messaging/whatsapp/onboarding/pair-1/apply", json={}))


def test_telegram_onboarding_apply_refuses_managed_install(
    monkeypatch, managed, _isolate_hermes_home
):
    from types import SimpleNamespace

    from hermes_cli.web_routers import messaging

    monkeypatch.setattr(messaging, "_telegram_record_or_404", lambda _pairing_id: SimpleNamespace(
        bot_token="123456:ABCDEF", bot_username="demo_bot", proc=None))
    client = _client()
    _assert_managed_refusal(client.post(
        "/api/messaging/telegram/onboarding/pair-1/apply",
        json={"allowed_user_ids": ["123456789"]}))
