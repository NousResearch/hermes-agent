"""Tests for X (Twitter) Search provider persistence and readiness (HADESK-652)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from hermes_cli.config import load_config
from hermes_cli.tools_config import TOOL_CATEGORIES, _is_provider_active, apply_provider_selection
from hermes_cli.tools_config_post_setup import _post_setup_xai_grok, _post_setup_xai_oauth
from hermes_cli.tools_config_providers import _toolset_needs_configuration_prompt


def _make_client(tmp_path, monkeypatch) -> TestClient:
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client

def test_select_x_search_provider_persists_across_reloads(tmp_path, monkeypatch):
    """PUT /api/tools/toolsets/x_search/provider writes x_search.provider and GET reads it back active;
    XAI_API_KEY alone must never falsely mark the xAI Grok OAuth row ready."""
    monkeypatch.setattr("hermes_cli.auth.get_xai_oauth_auth_status", lambda: {"logged_in": False})
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
    client = _make_client(tmp_path, monkeypatch)

    oauth_name = "xAI Grok OAuth (SuperGrok / Premium+)"
    api_name = "xAI API key"

    resp = client.put("/api/tools/toolsets/x_search/provider", json={"provider": oauth_name})
    assert resp.status_code == 200
    assert load_config()["x_search"]["provider"] == "xai-oauth"

    cfg_after_oauth = client.get("/api/tools/toolsets/x_search/config").json()
    by_name = {p["name"]: p for p in cfg_after_oauth["providers"]}
    assert cfg_after_oauth["active_provider"] == oauth_name
    assert by_name[oauth_name]["is_active"] is True
    assert by_name[api_name]["is_active"] is False
    assert by_name[oauth_name]["status"] == "needs_auth"
    assert by_name[api_name]["status"] == "ready"

    resp2 = client.put("/api/tools/toolsets/x_search/provider", json={"provider": api_name})
    assert resp2.status_code == 200
    assert load_config()["x_search"]["provider"] == "xai"

    cfg_after_api = client.get("/api/tools/toolsets/x_search/config").json()
    by_name2 = {p["name"]: p for p in cfg_after_api["providers"]}
    assert cfg_after_api["active_provider"] == api_name
    assert by_name2[api_name]["is_active"] is True
    assert by_name2[oauth_name]["is_active"] is False


def test_post_setup_xai_grok_bails_when_noninteractive(monkeypatch):
    """Desktop spawns post-setup hooks with stdin=DEVNULL; _post_setup_xai_grok must not prompt."""
    monkeypatch.setattr("hermes_cli.auth.get_xai_oauth_auth_status", lambda: {"logged_in": False})
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    # Patch setup first: its first import must not bind config's patched get_env_value.
    monkeypatch.setattr("hermes_cli.setup.is_noninteractive", lambda: True)
    monkeypatch.setattr("hermes_cli.config.get_env_value", lambda name, default=None: default)
    monkeypatch.setattr(
        "hermes_cli.setup.prompt_choice",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not prompt non-interactively")),
    )
    _post_setup_xai_grok()


def test_every_non_managed_tool_category_row_round_trips_active():
    """Invariant: every non-managed hardcoded row in TOOL_CATEGORIES must persist and read back active."""
    for ts_key, cat in TOOL_CATEGORIES.items():
        for row in cat.get("providers", []):
            if row.get("managed_nous_feature") or row.get("requires_nous_auth"):
                continue
            config: dict = {}
            apply_provider_selection(ts_key, row["name"], config)
            # Firecrawl Self-Hosted requires FIRECRAWL_API_URL to be considered active; skip env-gated web rows.
            if ts_key == "web" and row.get("env_vars"):
                continue
            assert _is_provider_active(row, config) is True, (ts_key, row["name"], config)


def test_x_search_active_normalizes_case_and_non_dict_config_is_safe(monkeypatch):
    """Case/whitespace in x_search.provider still matches, and non-dict x_search never crashes."""
    from plugins.web.xai.x_search import _load_x_search_config

    oauth_row = TOOL_CATEGORIES["x_search"]["providers"][0]
    assert _is_provider_active(oauth_row, {"x_search": {"provider": "  XAI-OAUTH  "}}) is True

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"x_search": "malformed"})
    assert _load_x_search_config() == {}


def test_post_setup_xai_oauth_does_not_short_circuit_on_api_key(monkeypatch):
    """Explicit OAuth row must still invoke OAuth login even when XAI_API_KEY is set."""
    called = []
    monkeypatch.setattr("hermes_cli.auth.get_xai_oauth_auth_status", lambda: {"logged_in": False})
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
    monkeypatch.setattr("hermes_cli.setup.is_noninteractive", lambda: False)
    monkeypatch.setattr("hermes_cli.setup_tts._run_xai_oauth_login_from_setup", lambda: called.append(True) or True)
    _post_setup_xai_oauth()
    assert called == [True]


def test_x_search_needs_configuration_prompt_when_no_credentials(monkeypatch):
    monkeypatch.setattr("tools.toolsets._xai_credentials_present", lambda: False)
    assert _toolset_needs_configuration_prompt("x_search", {}) is True
    monkeypatch.setattr("tools.toolsets._xai_credentials_present", lambda: True)
    assert _toolset_needs_configuration_prompt("x_search", {}) is False


def test_codex_worker_preserves_existing_active_provider(tmp_path, monkeypatch):
    """Signing in to Codex from image_gen must not hijack an existing active_provider."""
    from hermes_cli.web_routers import oauth as oauth_router

    saved_calls = []
    marked = []
    monkeypatch.setattr(oauth_router, "_codex_request_user_code", lambda _httpx: {
        "user_code": "CDX-1234", "device_auth_id": "auth-1", "interval": 1,
    })
    monkeypatch.setattr(oauth_router, "_codex_poll_authorization", lambda _httpx, _sess, _sid: {"code": "ok"})
    monkeypatch.setattr(oauth_router, "_codex_exchange_tokens", lambda _httpx, _code: {
        "access_token": "tok", "refresh_token": "ref",
    })
    monkeypatch.setattr("hermes_cli.auth._save_codex_tokens", lambda tokens, **kw: saved_calls.append(kw))
    monkeypatch.setattr("hermes_cli.auth.mark_provider_active_if_unset", lambda p: marked.append(p))

    sid = "test-codex-preserve"
    with oauth_router._oauth_sessions_lock:
        oauth_router._oauth_sessions[sid] = {"status": "pending", "cancelled": False, "profile": None}
    try:
        oauth_router._codex_full_login_worker(sid)
        assert saved_calls == [{"set_active": False}]
        assert marked == ["openai-codex"]
    finally:
        with oauth_router._oauth_sessions_lock:
            oauth_router._oauth_sessions.pop(sid, None)



def test_gateway_picker_readback_and_request_routing(tmp_path, monkeypatch):
    import json

    from hermes_cli.config import save_config
    from plugins.web.xai import x_search
    from tools.toolsets import _get_platform_tools

    gateway_row = "Self-hosted gateway"
    api_row = "xAI API key"
    oauth_row = "xAI Grok OAuth (SuperGrok / Premium+)"
    gateway = {"base_url": "https://gateway.example/v1", "key_env": "X_SEARCH_GATEWAY_KEY", "model": "gw-model"}
    client = _make_client(tmp_path, monkeypatch)
    auth = ("api-fixture", "oauth-fixture")
    calls = []

    def credentials(*, prefer_api_key=False):
        secret = auth[0] if prefer_api_key else auth[1]
        assert secret, "gateway mode must not call the official resolver"
        return {"api_key": secret, "provider": "xai" if prefer_api_key else "xai-oauth"}

    def post(url, *, headers, json, timeout, **_kwargs):
        calls.append((url, headers["Authorization"], json["model"]))
        from types import SimpleNamespace
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"output_text": "ok"})

    monkeypatch.setattr(x_search, "resolve_xai_http_credentials", credentials)
    monkeypatch.setattr(x_search.requests, "post", post)
    monkeypatch.setattr("tools.toolsets._xai_credentials_present", lambda: False)
    xcfg = {"x_search": {"gateway": gateway}}
    save_config(xcfg)
    for label, provider, host, expected in (
        (gateway_row, "gateway", "gateway.example", "gateway-fixture"),
        (api_row, "xai", "api.x.ai", "api-fixture"),
        (oauth_row, "xai-oauth", "api.x.ai", "oauth-fixture"),
        (gateway_row, "gateway", "gateway.example", "gateway-fixture"),
    ):
        response = client.put("/api/tools/toolsets/x_search/provider", json={"provider": label})
        assert response.status_code == 200, response.text
        config = load_config()
        assert config["x_search"]["provider"] == provider
        assert config["x_search"]["gateway"] == gateway
        if provider == "gateway":
            auth = (None, None)
            before = client.get("/api/tools/toolsets/x_search/config").json()
            assert before["active_provider"] == gateway_row
            assert next(p for p in before["providers"] if p["name"] == gateway_row)["status"] == "needs_setup"
            assert _toolset_needs_configuration_prompt("x_search", config) is True
            monkeypatch.setenv("X_SEARCH_GATEWAY_KEY", "gateway-fixture")
            assert x_search.check_x_search_requirements() is True
            assert _toolset_needs_configuration_prompt("x_search", config) is False
            assert "x_search" in _get_platform_tools(config, "cli")
            opted_out = {**config, "platform_toolsets": {"cli": []}}
            assert "x_search" not in _get_platform_tools(opted_out, "cli")
            after = client.get("/api/tools/toolsets/x_search/config").json()
            assert after["active_provider"] == gateway_row
            assert next(p for p in after["providers"] if p["name"] == gateway_row)["status"] == "ready"
        result = json.loads(x_search.x_search_tool(query="latest posts"))
        assert result["success"] is True, result
        assert calls[-1][:2] == (f"https://{host}/v1/responses", f"Bearer {expected}")
        if provider == "gateway":
            assert calls[-1][2] == "gw-model"
            monkeypatch.delenv("X_SEARCH_GATEWAY_KEY")
            auth = ("api-fixture", "oauth-fixture")
