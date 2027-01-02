"""Regression tests for profile-scoped dashboard Channels endpoints.

Before the ``profile`` parameter existed, ``/api/messaging/platforms`` always
read/wrote the dashboard process's own (root) ``.env`` via ``load_env()`` /
``save_env_value()`` — so a dashboard switched to a freshly created profile
still displayed and persisted the ROOT install's messaging credentials.
These tests pin the new behavior: reads and writes land in the REQUESTED
profile's HERMES_HOME, and the dashboard's own profile stays untouched.
"""
import os

import pytest
import hermes_yaml as yaml
import gateway.status as _gw_status


_VALID_WORKER_BOT_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ_1234"
_VALID_BODY_BOT_TOKEN = "987654321:ZYXWVUTSRQPONMLKJIHGFEDCBA_4321"


@pytest.fixture
def isolated_profiles(tmp_path, monkeypatch, _isolate_hermes_home):
    """Isolated default home + one named profile, each with its own .env."""
    from hermes_constants import get_hermes_home
    from hermes_cli import profiles

    default_home = get_hermes_home()
    profiles_root = default_home / "profiles"
    worker_home = profiles_root / "worker_alpha"
    for home in (default_home, worker_home):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")

    (default_home / ".env").write_text(
        "TELEGRAM_BOT_TOKEN=root-token\n", encoding="utf-8"
    )
    (worker_home / ".env").write_text("", encoding="utf-8")

    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    return {"default": default_home, "worker_alpha": worker_home}


@pytest.fixture
def client(monkeypatch, isolated_profiles):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")

    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    # The dashboard process's os.environ may carry root-install credentials;
    # make sure the scoped path never falls back to them.
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _api_server(payload):
    return next(p for p in payload["platforms"] if p["id"] == "api_server")


def _telegram(payload):
    return next(p for p in payload["platforms"] if p["id"] == "telegram")


def _env_field(platform, key):
    return next(f for f in platform["env_vars"] if f["key"] == key)


def _on(platform_id, **block):
    return {"platforms": {platform_id: {"enabled": True, **block}}}


@pytest.fixture
def no_platform_env(monkeypatch):
    """The token-free tables below assume none of these leak in from the host (a hosted container
    stamps GATEWAY_RELAY_URL, which disables direct platforms)."""
    for name in ("GATEWAY_RELAY_URL", "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS", "WHATSAPP_ENABLED", "WEBHOOK_ENABLED",
                 "API_SERVER_ENABLED", "API_SERVER_KEY", "MSGRAPH_WEBHOOK_ENABLED", "MSGRAPH_WEBHOOK_CLIENT_STATE"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("platform_id, config, env, enabled, configured", [
    # Dashboard QR onboarding writes both; ``hermes whatsapp`` writes only the env flag.
    pytest.param("whatsapp", _on("whatsapp"), "WHATSAPP_ENABLED=true\n", True, True, id="whatsapp-paired"),
    pytest.param("whatsapp", {}, "WHATSAPP_ENABLED=true\n", True, True, id="whatsapp-env-flag-only"),
    # Declared but never paired: the gateway would not start the bridge.
    pytest.param("whatsapp", _on("whatsapp"), "", True, False, id="whatsapp-unpaired"),
    # The flag off wins over an enabled block (the explicit enable stops the plugin's re-enable pass).
    pytest.param("whatsapp", _on("whatsapp", extra={"mode": "bot"}), "WHATSAPP_ENABLED=false\n",
                 False, False, id="whatsapp-flag-off"),
    # The dashboard's disable writes only ``enabled: false``; the leftover env flag must not re-enable it.
    pytest.param("whatsapp", {"platforms": {"whatsapp": {"enabled": False}}}, "WHATSAPP_ENABLED=true\n",
                 False, True, id="whatsapp-disabled-flag-on"),
    pytest.param("webhook", _on("webhook"), "", True, True, id="webhook"),
    # Settings without ``enabled``: the gateway leaves it off, so the card must not say enabled.
    pytest.param("webhook", {"platforms": {"webhook": {"extra": {"port": 8123}}}}, "", False, True, id="webhook-not-enabled"),
    pytest.param("api_server", {}, "", False, False, id="api-server-absent"),
    # The API server refuses to start without a usable key.
    pytest.param("api_server", _on("api_server"), "", True, False, id="api-server-no-key"),
    pytest.param("api_server", _on("api_server", extra={"key": "k" * 24}), "", True, True, id="api-server-key"),
    pytest.param("api_server", {"platforms": {"api_server": {"enabled": False}}}, "API_SERVER_KEY=" + "k" * 32 + "\n",
                 False, True, id="api-server-disabled-env-key"),
    # A top-level block is the gateway's too, explicit disable included.
    pytest.param("whatsapp", {"whatsapp": {"enabled": False}}, "WHATSAPP_ENABLED=true\n", False, True,
                 id="whatsapp-toplevel-disabled-flag-on"),
    pytest.param("msgraph_webhook", _on("msgraph_webhook"), "", True, False, id="msgraph-no-client-state"),
    pytest.param("msgraph_webhook", _on("msgraph_webhook", extra={"client_state": "state"}), "", True, True,
                 id="msgraph-client-state"),
    pytest.param("msgraph_webhook", {"platforms": {"msgraph_webhook": {"enabled": False}}},
                 "MSGRAPH_WEBHOOK_ENABLED=true\nMSGRAPH_WEBHOOK_CLIENT_STATE=state\n", False, True,
                 id="msgraph-disabled-env-on"),
    pytest.param("relay", _on("relay"), "", True, False, id="relay-no-url"),
])
def test_scoped_token_free_platform_status_matches_the_gateway(
    client, isolated_profiles, no_platform_env, platform_id, config, env, enabled, configured
):
    """Token-free built-ins show exactly what the profile's gateway decides for them."""
    worker_home = isolated_profiles["worker_alpha"]
    (worker_home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (worker_home / ".env").write_text(env, encoding="utf-8")

    resp = client.get("/api/messaging/platforms", params={"profile": "worker_alpha"})

    assert resp.status_code == 200
    platform = next((p for p in resp.json()["platforms"] if p["id"] == platform_id), None)
    assert platform is not None, platform_id
    assert (platform["enabled"], platform["configured"]) == (enabled, configured)


_MSGRAPH = {"msgraph_webhook": {"enabled": True, "extra": {"client_state": "state"}}}


@pytest.mark.parametrize("config, direct_enabled", [
    pytest.param({"platforms": {**_MSGRAPH, "relay": {"enabled": True}}}, False, id="relay-owns-connections"),
    pytest.param({"platforms": {**_MSGRAPH, "relay": {"enabled": False}}}, True, id="relay-opted-out"),
    pytest.param({"platforms": _MSGRAPH, "relay": {"enabled": False}}, True, id="relay-opted-out-toplevel"),
])
def test_scoped_status_follows_the_profiles_relay_block(
    client, isolated_profiles, no_platform_env, monkeypatch, config, direct_enabled
):
    """A container's relay URL disables direct platforms unless the profile's relay is turned off."""
    monkeypatch.setenv("GATEWAY_RELAY_URL", "https://relay.example.test")
    worker_home = isolated_profiles["worker_alpha"]
    (worker_home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    platforms = client.get("/api/messaging/platforms", params={"profile": "worker_alpha"}).json()["platforms"]

    msgraph = next(p for p in platforms if p["id"] == "msgraph_webhook")
    assert (msgraph["enabled"], msgraph["configured"]) == (direct_enabled, True)


@pytest.mark.parametrize("source_enabled, token, counts", [
    pytest.param(True, "1" * 9 + ":" + "a" * 35, True, id="enabled"),
    pytest.param(False, "1" * 9 + ":" + "a" * 35, False, id="disabled"),
    pytest.param(True, "", False, id="enabled-empty-value"),
    pytest.param(True, "  ", False, id="enabled-blank-value"),
])
def test_scoped_onepassword_credential_counts_only_when_the_source_is_enabled(
    client, isolated_profiles, monkeypatch, source_enabled, token, counts
):
    """A 1Password-mapped token is set/configured only when the profile's source is on and resolves it
    to a value."""
    from agent.secret_sources.base import FetchResult
    from agent.secret_sources.onepassword import OnePasswordSource

    fetched = []

    def fake_fetch(self, cfg, home_path):
        fetched.append(home_path)
        return FetchResult(secrets={"TELEGRAM_BOT_TOKEN": token})

    monkeypatch.setattr(OnePasswordSource, "fetch", fake_fetch)
    worker_home = isolated_profiles["worker_alpha"]
    (worker_home / "config.yaml").write_text(yaml.safe_dump({
        "secrets": {"onepassword": {"enabled": source_enabled,
                                    "env": {"TELEGRAM_BOT_TOKEN": "op://vault/item/credential"}}},
    }), encoding="utf-8")

    telegram = _telegram(client.get("/api/messaging/platforms", params={"profile": "worker_alpha"}).json())

    assert telegram["configured"] is counts
    assert _env_field(telegram, "TELEGRAM_BOT_TOKEN")["is_set"] is counts
    assert bool(fetched) is source_enabled


class TestProfileScopedMessagingReads:
    @pytest.mark.parametrize("is_password", [True, False])
    def test_option_fields_only_expose_nonsecret_values(self, is_password):
        from hermes_cli.web_routers.messaging import _messaging_platform_payload

        saved_value = "saved-dropdown-value-not-in-options"
        platform = _messaging_platform_payload(
            {
                "id": "test_options",
                "name": "Test options",
                "description": "",
                "docs_url": "",
                "env_vars": ("TEST_OPTION",),
                "required_env": ("TEST_OPTION",),
                "env_info": {"TEST_OPTION": {
                    "password": is_password,
                    "options": [{"value": "choice", "label": "Choice"}],
                }},
            },
            {"TEST_OPTION": saved_value},
            runtime=None,
            scoped=True,
            gateway_running=False,
            read_config=dict,
        )

        field = _env_field(platform, "TEST_OPTION")
        assert field["is_set"] is True
        assert field["is_password"] is is_password
        assert field["value"] == (None if is_password else saved_value)
        if is_password:
            assert saved_value not in str(platform)

    def test_scoped_read_does_not_show_root_credentials(
        self, client, isolated_profiles
    ):
        resp = client.get(
            "/api/messaging/platforms", params={"profile": "worker_alpha"}
        )
        assert resp.status_code == 200
        telegram = _telegram(resp.json())
        token = _env_field(telegram, "TELEGRAM_BOT_TOKEN")
        # The worker profile has an empty .env — the root token must not leak.
        assert token["is_set"] is False
        assert telegram["configured"] is False

    def test_allowlist_value_is_readable_but_secrets_stay_redacted(
        self, client, isolated_profiles
    ):
        """Clients edit an allowlist one ID per entry, so they need its saved value;
        the bot token next to it must still only ever leave as a redacted preview."""
        (isolated_profiles["worker_alpha"] / ".env").write_text(
            f"TELEGRAM_BOT_TOKEN={_VALID_WORKER_BOT_TOKEN}\nTELEGRAM_ALLOWED_USERS=111,222\n",
            encoding="utf-8",
        )
        telegram = _telegram(
            client.get("/api/messaging/platforms", params={"profile": "worker_alpha"}).json()
        )
        allowlist = _env_field(telegram, "TELEGRAM_ALLOWED_USERS")
        token = _env_field(telegram, "TELEGRAM_BOT_TOKEN")
        assert (allowlist["is_list"], allowlist["value"]) == (True, "111,222")
        assert (token["is_list"], token["value"]) == (False, None)
        assert _VALID_WORKER_BOT_TOKEN not in str(token)

    def test_unknown_profile_returns_404(self, client, isolated_profiles):
        resp = client.get(
            "/api/messaging/platforms", params={"profile": "no_such_profile"}
        )
        assert resp.status_code == 404

    def test_local_photon_does_not_require_cloud_credentials(self):
        from hermes_cli.web_routers.messaging import _messaging_platform_payload

        photon = _messaging_platform_payload(
            {
                "id": "photon",
                "name": "iMessage via Photon",
                "description": "",
                "docs_url": "",
                "env_vars": (
                    "PHOTON_IMESSAGE_MODE",
                    "PHOTON_PROJECT_ID",
                    "PHOTON_PROJECT_SECRET",
                ),
                "required_env": (
                    "PHOTON_PROJECT_ID",
                    "PHOTON_PROJECT_SECRET",
                ),
            },
            {"PHOTON_IMESSAGE_MODE": "local"},
            runtime=None,
            scoped=True,
            gateway_running=False,
            read_config=dict,
        )

        assert photon["configured"] is True
        assert _env_field(photon, "PHOTON_IMESSAGE_MODE")["value"] == "local"
        assert _env_field(photon, "PHOTON_PROJECT_ID")["required"] is True
        assert _env_field(photon, "PHOTON_PROJECT_SECRET")["required"] is True

    def test_scoped_read_returns_profile_path_command_and_startup_failure(
        self, client, isolated_profiles, monkeypatch
    ):
        from hermes_cli import web_server

        worker_home = isolated_profiles["worker_alpha"]
        (worker_home / ".env").write_text(
            "TELEGRAM_BOT_TOKEN=worker-token\n", encoding="utf-8"
        )
        (worker_home / "config.yaml").write_text(
            yaml.safe_dump({"platforms": {"telegram": {"enabled": True}}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(_gw_status, "get_running_pid", lambda *a, **k: None)
        monkeypatch.setattr(
            _gw_status, "get_running_pid_cached", lambda *a, **k: None
        )
        monkeypatch.setattr(
            _gw_status,
            "read_runtime_status",
            # Accepts path= : the profile-scoped read now passes the
            # profile's own gateway_state.json explicitly rather than
            # relying on process-level HERMES_HOME resolution (#71211).
            lambda *a, **k: {
                "gateway_state": "startup_failed",
                "exit_reason": "all configured messaging platforms failed to connect",
                "platforms": {},
            },
        )

        resp = client.get(
            "/api/messaging/platforms", params={"profile": "worker_alpha"}
        )

        assert resp.status_code == 200
        payload = resp.json()
        assert payload["env_path"] == str(worker_home / ".env")
        assert payload["gateway_start_command"] == (
            "hermes -p worker_alpha gateway start"
        )
        telegram = _telegram(payload)
        assert telegram["state"] == "startup_failed"
        assert telegram["error_code"] == "startup_failed"
        assert telegram["error_message"] == (
            "all configured messaging platforms failed to connect"
        )


class TestProfileScopedMessagingWrites:
    def test_scoped_write_lands_in_target_profile_env(
        self, client, isolated_profiles
    ):
        resp = client.put(
            "/api/messaging/platforms/telegram",
            params={"profile": "worker_alpha"},
            json={
                "enabled": True,
                "env": {"TELEGRAM_BOT_TOKEN": _VALID_WORKER_BOT_TOKEN},
            },
        )
        assert resp.status_code == 200

        worker_env = (
            isolated_profiles["worker_alpha"] / ".env"
        ).read_text(encoding="utf-8")
        assert f"TELEGRAM_BOT_TOKEN={_VALID_WORKER_BOT_TOKEN}" in worker_env

        # The dashboard's own .env must stay untouched — this was the bug.
        root_env = (isolated_profiles["default"] / ".env").read_text(
            encoding="utf-8"
        )
        assert _VALID_WORKER_BOT_TOKEN not in root_env
        assert "TELEGRAM_BOT_TOKEN=root-token" in root_env

        # Enablement lands in the target profile's config.yaml.
        worker_cfg = yaml.safe_load(
            (isolated_profiles["worker_alpha"] / "config.yaml").read_text(encoding="utf-8")
        ) or {}
        assert worker_cfg.get("platforms", {}).get("telegram", {}).get("enabled") is True
        root_cfg = yaml.safe_load(
            (isolated_profiles["default"] / "config.yaml").read_text(encoding="utf-8")
        ) or {}
        assert "telegram" not in (root_cfg.get("platforms") or {})


def _enable_multiplex(default_home):
    (default_home / "config.yaml").write_text(
        yaml.safe_dump({"gateway": {"multiplex_profiles": True}}),
        encoding="utf-8",
    )


class TestMultiplexPortBindingGuard:
    """Enabling api_server/webhook on a secondary multiplexed profile is rejected BEFORE anything
    is persisted: the default profile's listener already mirrors them at ``/p/<profile>/`` (#62791).
    Every other inbound-port platform is allowed — the gateway serves it on the shared listener.
    """

    @pytest.fixture(autouse=True)
    def _no_multiplex_env_override(self, monkeypatch):
        # The operator env override must not leak into these tests: the
        # multiplex flag under test comes from the default profile's config.
        monkeypatch.delenv("GATEWAY_MULTIPLEX_PROFILES", raising=False)

    def test_rejects_only_mirrored_listeners_on_secondary(
        self, client, isolated_profiles
    ):
        from gateway.config import PORT_BINDING_PLATFORM_VALUES, SHARED_LISTENER_MIRROR_PLATFORMS

        _enable_multiplex(isolated_profiles["default"])
        assert SHARED_LISTENER_MIRROR_PLATFORMS  # guard set must not be empty
        catalog = {p["id"] for p in client.get("/api/messaging/platforms").json()["platforms"]}
        for platform_id in sorted(PORT_BINDING_PLATFORM_VALUES & catalog):
            resp = client.put(
                f"/api/messaging/platforms/{platform_id}",
                params={"profile": "worker_alpha"},
                json={"enabled": True},
            )
            if platform_id in SHARED_LISTENER_MIRROR_PLATFORMS:
                assert resp.status_code == 409, platform_id
            else:  # served at /p/worker_alpha/<path> on the shared listener
                assert resp.status_code == 200, (platform_id, resp.text)





    def test_secondary_can_disable_and_clear_invalid_config(
        self, client, isolated_profiles
    ):
        _enable_multiplex(isolated_profiles["default"])
        worker_home = isolated_profiles["worker_alpha"]
        (worker_home / "config.yaml").write_text(
            yaml.safe_dump({"platforms": {"api_server": {"enabled": True}}}),
            encoding="utf-8",
        )

        resp = client.put(
            "/api/messaging/platforms/api_server",
            params={"profile": "worker_alpha"},
            json={"enabled": False},
        )
        assert resp.status_code == 200
        cfg = yaml.safe_load((worker_home / "config.yaml").read_text(encoding="utf-8"))
        assert cfg["platforms"]["api_server"]["enabled"] is False

        catalog = client.get(
            "/api/messaging/platforms", params={"profile": "worker_alpha"}
        ).json()
        api_server = next(p for p in catalog["platforms"] if p["id"] == "api_server")
        if api_server["env_vars"]:
            resp = client.put(
                "/api/messaging/platforms/api_server",
                params={"profile": "worker_alpha"},
                json={"clear_env": [api_server["env_vars"][0]["key"]]},
            )
            assert resp.status_code == 200

def test_named_current_home_matches_unscoped(client, isolated_profiles, monkeypatch):
    from hermes_cli.web_server_profiles import _config_profile_scope, _hermes_home_scope
    from hermes_constants import get_hermes_home

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "root-token")
    for scope in (None, "current", "default"):
        response = client.get("/api/messaging/platforms", params={"profile": scope} if scope else {})
        assert response.status_code == 200
        assert _telegram(response.json())["enabled"] is True
    with _hermes_home_scope(isolated_profiles["worker_alpha"]):
        with _config_profile_scope("default") as scoped:
            assert scoped is None
            assert get_hermes_home() == isolated_profiles["default"]


def test_scoped_enablement_uses_only_own_credentials(client, isolated_profiles, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "root-token")
    worker = isolated_profiles["worker_alpha"]
    params = {"profile": "worker_alpha"}
    assert _telegram(client.get("/api/messaging/platforms", params=params).json())["enabled"] is False
    (worker / ".env").write_text("TELEGRAM_BOT_TOKEN=worker-token\n", encoding="utf-8")
    payload = client.get("/api/messaging/platforms", params=params).json()
    assert _telegram(payload)["enabled"] is True
    assert _telegram(payload)["configured"] is True
    assert _telegram(payload)["state"] != "disabled"
    from hermes_cli.web_server_messaging import _messaging_platform_catalog
    empty = {entry["id"] for entry in _messaging_platform_catalog() if not entry["required_env"]}
    for platform in payload["platforms"]:
        if platform["id"] in empty:
            assert platform["enabled"] is False
            assert platform["configured"] is False
    for enabled in (False, True):
        (worker / "config.yaml").write_text(yaml.safe_dump({"platforms": {"telegram": {"enabled": enabled}}}), encoding="utf-8")
        platform = _telegram(client.get("/api/messaging/platforms", params=params).json())
        assert platform["enabled"] is enabled
        assert platform["configured"] is True
    assert "root-token" in (isolated_profiles["default"] / ".env").read_text(encoding="utf-8")


@pytest.mark.parametrize("topology", ["scoped_query", "pooled_unscoped"])
def test_credential_write_hot_serves_a_multiplexed_profile(client, isolated_profiles, monkeypatch, topology):
    """A token saved for a profile the live multiplexer serves is handed to the multiplexer right
    away (``hot_served``), so the UI skips its restart banner. Both Desktop topologies: the dashboard's
    ``?profile=`` and a pooled ``hermes --profile X serve`` that receives the PUT unscoped (#109088)."""
    import hermes_cli.gateway as gateway_cli
    import hermes_cli.gateway_multiplex_served as served_mod
    notified = []
    monkeypatch.setattr(gateway_cli, "named_profile_served_by_running_multiplexer", lambda name=None: name == "worker_alpha")
    monkeypatch.setattr(served_mod, "notify_multiplexer_profiles_changed", lambda name, **kw: notified.append(name) or ["default", name])
    if topology == "pooled_unscoped":
        monkeypatch.setattr(gateway_cli, "_current_profile_name", lambda: "worker_alpha")
        params = {}
    else:
        params = {"profile": "worker_alpha"}
    resp = client.put("/api/messaging/platforms/telegram", params=params,
                      json={"enabled": True, "env": {"TELEGRAM_BOT_TOKEN": _VALID_WORKER_BOT_TOKEN}})
    assert resp.status_code == 200
    assert resp.json()["hot_served"] is True
    assert notified == ["worker_alpha"]


def test_credential_write_on_default_profile_is_not_hot_served(client, isolated_profiles, monkeypatch):
    """The default profile is the multiplexer itself (its own adapters are restart-managed): never
    claim a hot serve for it."""
    import hermes_cli.gateway_multiplex_served as served_mod
    monkeypatch.setattr(served_mod, "notify_multiplexer_profiles_changed",
                        lambda name, **kw: pytest.fail("default profile must not ping the multiplexer"))
    resp = client.put("/api/messaging/platforms/telegram",
                      json={"enabled": True, "env": {"TELEGRAM_BOT_TOKEN": _VALID_WORKER_BOT_TOKEN}})
    assert resp.status_code == 200
    assert resp.json()["hot_served"] is False


class TestMultiplexedLaunchProfileEnvClear:
    """The launch (``default``) profile's own ``.env`` writes reach ``os.environ`` and the frozen
    launch env even while the dashboard hosts several profiles (#181656).

    ``serves_routed_profile()`` is true under multi-profile hosting for ``default`` too, so a
    ``clear_env`` used to land only in the request's throwaway scope dict: the cleared key stayed live
    in ``os.environ`` and in the frozen launch env ``load_gateway_config()`` falls back on, and the very
    next ``GET /api/messaging/platforms?profile=default`` still reported it ``is_set``/``configured``
    until the dashboard process restarted.
    """

    CLEARED = ("API_SERVER_ENABLED", "API_SERVER_KEY")

    def _boot_multiplexed_launch(self, monkeypatch, default_home):
        """Multi-profile dashboard boot: the launch ``.env`` is live in ``os.environ``, then frozen."""
        (default_home / ".env").write_text(
            "API_SERVER_ENABLED=true\nAPI_SERVER_KEY=" + "k" * 32 + "\n", encoding="utf-8"
        )
        (default_home / "config.yaml").write_text(
            yaml.safe_dump({"platforms": {"api_server": {"enabled": True}}}), encoding="utf-8"
        )
        monkeypatch.setenv("API_SERVER_ENABLED", "true")
        monkeypatch.setenv("API_SERVER_KEY", "k" * 32)

        from tui_gateway.launch_profile_policy import activate_multi_profile_hosting, capture_launch_env

        activate_multi_profile_hosting()
        assert capture_launch_env()["API_SERVER_KEY"] == "k" * 32

    def test_clear_env_on_default_profile_evicts_live_and_frozen_env(self, client, isolated_profiles, monkeypatch):
        self._boot_multiplexed_launch(monkeypatch, isolated_profiles["default"])
        before = _api_server(client.get("/api/messaging/platforms", params={"profile": "default"}).json())
        assert before["configured"] is True

        resp = client.put(
            "/api/messaging/platforms/api_server",
            params={"profile": "default"},
            json={"clear_env": list(self.CLEARED)},
        )
        assert resp.status_code == 200

        from tui_gateway.launch_profile_policy import capture_launch_env

        frozen = capture_launch_env()
        for key in self.CLEARED:
            assert key not in os.environ
            assert key not in frozen

        api_server = _api_server(client.get("/api/messaging/platforms", params={"profile": "default"}).json())
        assert all(field["is_set"] is False for field in api_server["env_vars"] if field["key"] in self.CLEARED)
        assert api_server["configured"] is False

    def test_clear_env_on_secondary_profile_leaves_launch_env_alone(self, client, isolated_profiles, monkeypatch):
        """A routed secondary home's clear must never reach the launch profile's live or frozen env."""
        self._boot_multiplexed_launch(monkeypatch, isolated_profiles["default"])
        worker_home = isolated_profiles["worker_alpha"]
        (worker_home / ".env").write_text(
            "API_SERVER_ENABLED=true\nAPI_SERVER_KEY=" + "w" * 32 + "\n", encoding="utf-8"
        )

        resp = client.put(
            "/api/messaging/platforms/api_server",
            params={"profile": "worker_alpha"},
            json={"clear_env": list(self.CLEARED)},
        )
        assert resp.status_code == 200
        assert (worker_home / ".env").read_text(encoding="utf-8").strip() == ""

        from tui_gateway.launch_profile_policy import capture_launch_env

        assert capture_launch_env()["API_SERVER_KEY"] == "k" * 32
        assert os.environ["API_SERVER_KEY"] == "k" * 32
        worker_api = _api_server(client.get("/api/messaging/platforms", params={"profile": "worker_alpha"}).json())
        assert all(field["is_set"] is False for field in worker_api["env_vars"] if field["key"] in self.CLEARED)


class TestLaunchProfileEnvPublish:
    """What a launch-profile ``.env`` edit publishes beyond the file: the ``config.yaml`` fallback a
    removed setting now resolves from, a process-only credential a refused delete must not evict, and an
    external secret source that outranks the ``.env`` (#181656)."""

    KEY = "TELEGRAM_REQUIRE_MENTION"

    def _boot_multiplexed_launch(self, monkeypatch, default_home, *, dotenv="", environ=None, config=None):
        """Dashboard boot on a multi-profile host: YAML bridges, then the launch env is frozen."""
        (default_home / ".env").write_text(dotenv, encoding="utf-8")
        (default_home / "config.yaml").write_text(yaml.safe_dump(config or {}), encoding="utf-8")
        from gateway.config import load_gateway_config
        from hermes_cli.env_loader import load_hermes_dotenv
        from tui_gateway.launch_profile_policy import activate_multi_profile_hosting

        # As at boot: the launch .env reaches the process env, with its dotenv publication record.
        load_hermes_dotenv(hermes_home=default_home, project_env=default_home / "absent.env",
                           load_external_secrets=False)
        for key, value in (environ or {}).items():
            monkeypatch.setenv(key, value)  # a source / systemd value that outranks the .env
        load_gateway_config()  # config.yaml's bridges
        activate_multi_profile_hosting()

    @pytest.mark.parametrize("stored", [False, True])
    def test_launch_clear_falls_back_to_yaml(self, monkeypatch, isolated_profiles, stored):
        """The YAML bridge supplies the key once the ``.env`` line is gone, so clearing must re-publish
        that value instead of leaving the launch env without it until the next reload."""
        from hermes_cli.config import remove_env_value
        from tui_gateway.launch_profile_policy import capture_launch_env

        default_home = isolated_profiles["default"]
        self._boot_multiplexed_launch(
            monkeypatch, default_home, config={"telegram": {"require_mention": True}},
            dotenv=f"{self.KEY}=false\n" if stored else "",
            environ={self.KEY: "false"} if stored else None,
        )
        assert os.environ[self.KEY] == ("false" if stored else "true")

        remove_env_value(self.KEY)

        assert self.KEY not in (default_home / ".env").read_text(encoding="utf-8")
        assert os.environ[self.KEY] == "true"  # config.yaml's value, not the cleared .env one
        assert self.KEY not in capture_launch_env()  # a YAML bridge is read live, never frozen in

    def test_delete_env_404_keeps_process_only_launch_key(self, client, isolated_profiles, monkeypatch):
        """``DELETE /api/env`` answers 404 for a key that was never in ``.env``: the process-only launch
        credential it did not remove must still be live and still be in the frozen launch env."""
        from tui_gateway.launch_profile_policy import capture_launch_env

        self._boot_multiplexed_launch(monkeypatch, isolated_profiles["default"],
                                      environ={"OPENROUTER_API_KEY": "sk-or-v1-process-only"})

        resp = client.request("DELETE", "/api/env", json={"key": "OPENROUTER_API_KEY"})

        assert resp.status_code == 404
        assert os.environ["OPENROUTER_API_KEY"] == "sk-or-v1-process-only"
        assert capture_launch_env()["OPENROUTER_API_KEY"] == "sk-or-v1-process-only"

    @pytest.mark.parametrize("action", ["save", "clear"])
    def test_authoritative_secret_source_survives_launch_dotenv_edit(self, monkeypatch, isolated_profiles, action):
        """A source that applied the key over the ``.env`` (``override_existing``) keeps it: the ``.env``
        edit persists, but neither ``os.environ`` nor the frozen launch env shadows the source's value."""
        from hermes_cli import env_loader
        from hermes_cli.config import remove_env_value, save_env_value
        from tui_gateway.launch_profile_policy import capture_launch_env

        default_home = isolated_profiles["default"]
        self._boot_multiplexed_launch(monkeypatch, isolated_profiles["default"],
                                      dotenv="OPENROUTER_API_KEY=dotenv-key\n",
                                      environ={"OPENROUTER_API_KEY": "vault-key"})
        monkeypatch.setattr(env_loader, "get_secret_source_record",
                            lambda _home: ({"OPENROUTER_API_KEY": "vault-key"},
                                           frozenset({"OPENROUTER_API_KEY"})))

        if action == "save":
            save_env_value("OPENROUTER_API_KEY", "rotated-key")
            assert "OPENROUTER_API_KEY=rotated-key" in (default_home / ".env").read_text(encoding="utf-8")
        else:
            remove_env_value("OPENROUTER_API_KEY")
            assert "OPENROUTER_API_KEY" not in (default_home / ".env").read_text(encoding="utf-8")

        assert os.environ["OPENROUTER_API_KEY"] == "vault-key"
        assert capture_launch_env()["OPENROUTER_API_KEY"] == "vault-key"

    def test_launch_clear_keeps_the_bridged_allow_all_grant(self, monkeypatch, isolated_profiles):
        """``allow_all_users`` is bridged without a marker (``config_loader`` tracks that grant itself), so
        clearing the ``.env`` override must still hand the key back to config.yaml in the live env, the
        request's own scope and a fresh launch scope."""
        from agent.secret_scope import current_secret_scope
        from gateway import config_loader
        from hermes_cli.config import remove_env_value
        from hermes_cli.web_server_profiles import _config_profile_scope
        from hermes_constants import get_hermes_home
        from tui_gateway.launch_profile_policy import launch_secret_scope

        # The bridge's grant flag is a process global: never leak this test's value into the next one.
        monkeypatch.setattr(config_loader, "_BRIDGED_ALLOW_ALL_USERS", False)
        self._boot_multiplexed_launch(
            monkeypatch, isolated_profiles["default"], config={"allow_all_users": True},
            dotenv="GATEWAY_ALLOW_ALL_USERS=false\n", environ={"GATEWAY_ALLOW_ALL_USERS": "false"},
        )

        with _config_profile_scope(None):
            remove_env_value("GATEWAY_ALLOW_ALL_USERS")
            assert current_secret_scope().get("GATEWAY_ALLOW_ALL_USERS") == "true"

        assert os.environ["GATEWAY_ALLOW_ALL_USERS"] == "true"
        assert launch_secret_scope(get_hermes_home()).get("GATEWAY_ALLOW_ALL_USERS") == "true"

    def test_launch_clear_releases_the_dotenv_claim_for_later_yaml_edits(self, monkeypatch, isolated_profiles):
        """Once the key came from ``.env``, the deleted line must stop claiming it: a later config.yaml edit
        has to be able to refresh or retract the restored bridge value."""
        from gateway.config import load_gateway_config
        from hermes_cli.config import remove_env_value

        default_home = isolated_profiles["default"]
        self._boot_multiplexed_launch(
            monkeypatch, default_home, config={"telegram": {"require_mention": True}},
            dotenv=f"{self.KEY}=false\n", environ={self.KEY: "false"},
        )
        assert os.environ[self.KEY] == "false"

        remove_env_value(self.KEY)
        assert os.environ[self.KEY] == "true"

        (default_home / "config.yaml").write_text(
            yaml.safe_dump({"telegram": {"require_mention": False}}), encoding="utf-8"
        )
        load_gateway_config(strict=True)

        assert os.environ[self.KEY] == "false"

    def test_delete_env_evicts_the_credential_even_when_config_yaml_is_broken(self, client, isolated_profiles,
                                                                             monkeypatch):
        """``remove_env_value`` deletes the ``.env`` line before the reload: a ``config.yaml`` this process
        cannot parse must not resurrect the removed credential in ``os.environ`` or the frozen launch env,
        and the clear still completes (the dashboard answers 200, not an error)."""
        from tui_gateway.launch_profile_policy import capture_launch_env

        default_home = isolated_profiles["default"]
        self._boot_multiplexed_launch(monkeypatch, default_home, dotenv="OPENROUTER_API_KEY=sk-or-v1-stored\n")
        assert capture_launch_env()["OPENROUTER_API_KEY"] == "sk-or-v1-stored"

        (default_home / "config.yaml").write_text("platforms: [unterminated\n", encoding="utf-8")
        resp = client.request("DELETE", "/api/env", json={"key": "OPENROUTER_API_KEY"})

        assert resp.status_code == 200
        assert "OPENROUTER_API_KEY" not in (default_home / ".env").read_text(encoding="utf-8")
        assert "OPENROUTER_API_KEY" not in os.environ
        assert "OPENROUTER_API_KEY" not in capture_launch_env()

    def test_launch_clear_drops_a_bridged_value_the_yaml_no_longer_sets(self, monkeypatch, isolated_profiles):
        """A reload that no longer sets the key must leave it cleared: the pre-reload bridge value is for a
        reload that never ran, never a fallback for a config.yaml edit that removed the setting."""
        from agent.secret_scope import current_secret_scope
        from hermes_cli.config import remove_env_value
        from hermes_cli.web_server_profiles import _config_profile_scope

        default_home = isolated_profiles["default"]
        self._boot_multiplexed_launch(monkeypatch, default_home, config={"telegram": {"require_mention": True}})
        assert os.environ[self.KEY] == "true"  # bridged from config.yaml at boot

        (default_home / "config.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")
        with _config_profile_scope(None):
            remove_env_value(self.KEY)
            assert self.KEY not in (current_secret_scope() or {})

        assert os.environ.get(self.KEY) is None

    def test_cancelled_launch_refresh_keeps_yaml_list(self, monkeypatch, isolated_profiles):
        """A plugin-discovery failure cancels the refresh: the YAML-bridged list must survive in the live env
        and the launch scope (a cancelled reload is not evidence the operator deleted the setting)."""
        from hermes_cli import plugins
        from hermes_cli.config import remove_env_value
        from hermes_constants import get_hermes_home
        from tui_gateway.launch_profile_policy import launch_secret_scope

        default_home = isolated_profiles["default"]
        self._boot_multiplexed_launch(monkeypatch, default_home, config={"telegram": {"allow_from": [111]}})
        assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"
        discover = plugins.discover_plugins

        def _discovery_failed():
            raise RuntimeError("plugin discovery failed")

        monkeypatch.setattr(plugins, "discover_plugins", _discovery_failed)
        remove_env_value("TELEGRAM_ALLOWED_USERS")
        monkeypatch.setattr(plugins, "discover_plugins", discover)

        assert os.environ.get("TELEGRAM_ALLOWED_USERS") == "111"
        assert launch_secret_scope(get_hermes_home()).get("TELEGRAM_ALLOWED_USERS") == "111"
