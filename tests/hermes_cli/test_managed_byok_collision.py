"""HADESK-655: a managed Nous picker row and its BYOK sibling must never both read active.

The managed TTS/STT rows carry ``tts_provider``/``stt_provider`` = ``"openai"`` (the vendor the
gateway serves) and the managed browser row carries ``browser_provider`` = ``"browser-use"``; the BYOK
rows carry the same values. A managed pick persists ``"nous"`` (the value runtime ``read_selection``
treats as the gateway), so a stored vendor name must never light the managed row — runtime uses that
vendor's own credentials only.
"""

import types

import pytest

from hermes_cli.nous_account import NousPortalAccountInfo


def _feature_snapshot(monkeypatch, *, managed: bool = True):
    """Stub the subscription snapshot everywhere the picker/router resolve it."""
    import hermes_cli.nous_subscription as ns
    import hermes_cli.tools_config as tools_config

    account = NousPortalAccountInfo(
        logged_in=True, source="jwt", fresh=True, paid_service_access=True)
    features = {
        key: types.SimpleNamespace(managed_by_nous=managed, available=True, active=True)
        for key in ("tts", "stt", "browser", "web")
    }
    snapshot = types.SimpleNamespace(features=features, account_info=account, nous_auth_present=True)
    monkeypatch.setattr(ns, "get_nous_subscription_features", lambda *a, **k: snapshot)
    monkeypatch.setattr(tools_config, "get_nous_subscription_features", lambda *a, **k: snapshot)
    return snapshot


@pytest.fixture()
def client(monkeypatch, _isolate_hermes_home):
    starlette = pytest.importorskip("starlette.testclient")
    _feature_snapshot(monkeypatch)
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    test_client = starlette.TestClient(app)
    test_client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return test_client


# feature, row marker, config section/key, the vendor name the managed row shares with its BYOK row.
COLLIDING_ROWS = [
    ("tts", "tts_provider", "tts", "provider", "openai"),
    ("stt", "stt_provider", "stt", "provider", "openai"),
    ("browser", "browser_provider", "browser", "cloud_provider", "browser-use"),
]


@pytest.mark.parametrize("feature,marker,section,key,vendor", COLLIDING_ROWS)
def test_explicit_byok_never_matches_the_managed_row(monkeypatch, feature, marker, section, key, vendor):
    """Only ``nous`` (or the legacy ``use_gateway`` shim) is the managed selection."""
    from hermes_cli.tools_config_providers import _managed_provider_active

    _feature_snapshot(monkeypatch)
    row = {"name": "Nous Subscription", marker: vendor, "managed_nous_feature": feature}

    assert _managed_provider_active(row, {section: {key: "nous"}}, feature, True) is True
    assert _managed_provider_active(row, {section: {key: vendor}}, feature, True) is False
    # Legacy managed configs only wrote the gateway flag.
    assert _managed_provider_active(row, {section: {"use_gateway": True}}, feature, True) is True


def test_unselected_browser_is_served_by_the_managed_gateway(monkeypatch):
    """A fresh subscriber has no ``browser.cloud_provider``: runtime auto-detects Browser Use through
    the gateway, so the managed row (not a vendor row) is the truthful active pick."""
    from hermes_cli.tools_config_providers import _managed_provider_active

    _feature_snapshot(monkeypatch)
    row = {"name": "Nous Subscription (Browser Use cloud)", "browser_provider": "browser-use",
           "managed_nous_feature": "browser"}
    assert _managed_provider_active(row, {}, "browser", True) is True
    # An explicitly written empty selection means local (runtime normalizes it to "local").
    assert _managed_provider_active(row, {"browser": {"cloud_provider": ""}}, "browser", True) is False


def test_real_subscription_snapshot_treats_stored_openai_as_byok(monkeypatch, _isolate_hermes_home):
    """With real feature computation, a logged-in subscriber who stored ``openai`` is on direct
    credentials: the managed row stays off and the BYOK row is the only active one."""
    import hermes_cli.nous_subscription as ns
    from hermes_cli.tools_config import TOOL_CATEGORIES
    from hermes_cli.tools_config_providers import _is_provider_active

    for var in ("OPENAI_API_KEY", "VOICE_TOOLS_OPENAI_KEY"):
        monkeypatch.delenv(var, raising=False)
    account = NousPortalAccountInfo(
        logged_in=True, source="jwt", fresh=True, paid_service_access=True)
    monkeypatch.setattr(ns, "get_nous_portal_account_info", lambda *a, **k: account)
    monkeypatch.setattr(ns, "is_managed_tool_gateway_ready", lambda *a, **k: True)

    config = {"tts": {"provider": "openai"}, "platform_toolsets": {"cli": ["tts"]}}
    assert ns.get_nous_subscription_features(config).features["tts"].managed_by_nous is False

    rows = TOOL_CATEGORIES["tts"]["providers"]
    managed = next(row for row in rows if row.get("managed_nous_feature"))
    byok = next(row for row in rows if row["name"] == "OpenAI TTS")
    assert _is_provider_active(managed, config, force_fresh=True) is False
    assert _is_provider_active(byok, config, force_fresh=True) is True


@pytest.mark.parametrize("toolset,managed_name,byok_name,section,key,vendor", [
    ("tts", "Nous Subscription", "OpenAI TTS", "tts", "provider", "openai"),
    ("stt", "Nous Subscription", "OpenAI", "stt", "provider", "openai"),
])
def test_selection_survives_reload_under_a_nous_subscription(
        client, toolset, managed_name, byok_name, section, key, vendor):
    """BYOK pick persists its vendor, the managed pick persists ``nous``, and each reload lights
    exactly one of the two colliding rows."""
    from hermes_cli.config import load_config

    def reload():
        data = client.get(f"/api/tools/toolsets/{toolset}/config").json()
        return data["active_provider"], {p["name"]: p["is_active"] for p in data["providers"]}

    assert client.put(
        f"/api/tools/toolsets/{toolset}/provider", json={"provider": byok_name}).status_code == 200
    assert load_config()[section][key] == vendor
    active, rows = reload()
    assert active == byok_name
    assert (rows[byok_name], rows[managed_name]) == (True, False)

    assert client.put(
        f"/api/tools/toolsets/{toolset}/provider", json={"provider": managed_name}).status_code == 200
    assert load_config()[section][key] == "nous"
    active, rows = reload()
    assert active == managed_name
    assert (rows[managed_name], rows[byok_name]) == (True, False)


def test_byok_pick_clears_the_legacy_gateway_flag(client):
    """A config written by the old managed row (``use_gateway: true``) must stop reading as managed
    the moment the user picks BYOK — otherwise both rows stay lit."""
    from hermes_cli.config import load_config, save_config

    config = load_config()
    config.setdefault("tts", {}).update({"provider": "nous", "use_gateway": True})
    save_config(config)

    assert client.put(
        "/api/tools/toolsets/tts/provider", json={"provider": "OpenAI TTS"}).status_code == 200
    saved = load_config()["tts"]
    assert saved["provider"] == "openai"
    assert "use_gateway" not in saved

    data = client.get("/api/tools/toolsets/tts/config").json()
    assert data["active_provider"] == "OpenAI TTS"
    assert {p["name"]: p["is_active"] for p in data["providers"]}["Nous Subscription"] is False
