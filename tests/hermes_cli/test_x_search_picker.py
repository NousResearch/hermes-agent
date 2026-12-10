"""Tests for X (Twitter) Search provider persistence and readiness (HADESK-652)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from hermes_cli.config import load_config
from hermes_cli.tools_config import TOOL_CATEGORIES, _is_provider_active, apply_provider_selection
from hermes_cli.tools_config_post_setup import _post_setup_xai_grok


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
    monkeypatch.setattr("hermes_cli.config.get_env_value", lambda name, default=None: default)
    monkeypatch.setattr("hermes_cli.setup.is_noninteractive", lambda: True)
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
