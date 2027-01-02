"""Tests for the dashboard admin API endpoints (MCP, pairing, webhooks,
credential pool, memory, gateway lifecycle, ops, skills hub).

These endpoints turn the web dashboard into an administration panel for
operators without CLI access to the host. The tests assert the request
contract and the CLI-config parity (servers/keys written via the API are
visible to the CLI data layer), not specific catalog values.
"""

import pytest
import hermes_cli.config as _cfg_mod
import hermes_cli.web_server_files as _web_server_files
import hermes_cli.web_server_gateway as _web_server_gateway


def _client():
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client, _SESSION_HEADER_NAME


class TestMcpEndpoints:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, self.header = _client()


    def test_stdio_env_is_redacted_on_read(self):
        self.client.post(
            "/api/mcp/servers",
            json={
                "name": "srv2",
                "command": "npx",
                "args": ["-y", "pkg"],
                "env": {"API_KEY": "sk-secret-1234567890"},
            },
        )
        srv = self.client.get("/api/mcp/servers").json()["servers"][0]
        assert srv["env"]["API_KEY"] != "sk-secret-1234567890"

    def test_http_bearer_auth_separates_secret_from_config(
        self, _isolate_hermes_home
    ):
        from hermes_constants import get_hermes_home

        secret = "dashboard-secret-value"
        response = self.client.post(
            "/api/mcp/servers",
            json={
                "name": "Bearer Server",
                "url": "https://example.com/mcp",
                "auth": "header",
                "bearer_token": f"Bearer {secret}",
            },
        )

        assert response.status_code == 200
        assert response.json()["auth"] == "header"
        assert "bearer_token" not in response.json()

        hermes_home = get_hermes_home()
        config_text = (hermes_home / "config.yaml").read_text()
        env_text = (hermes_home / ".env").read_text()
        assert secret not in config_text
        assert "Bearer ${MCP_BEARER_SERVER_API_KEY}" in config_text
        assert f"MCP_BEARER_SERVER_API_KEY={secret}" in env_text

    def test_http_oauth_mode_is_persisted_for_existing_auth_flow(self):
        response = self.client.post(
            "/api/mcp/servers",
            json={
                "name": "oauth-server",
                "url": "https://example.com/mcp",
                "auth": "oauth",
            },
        )

        assert response.status_code == 200
        assert response.json()["auth"] == "oauth"

        from hermes_cli.mcp_config import _get_mcp_servers

        assert _get_mcp_servers()["oauth-server"]["auth"] == "oauth"

    @pytest.mark.parametrize(
        ("payload", "error"),
        [
            (
                {"name": "bad", "url": "https://x/mcp", "env": {"KEY": "value"}},
                "only supported for stdio",
            ),
            (
                {"name": "bad", "url": "https://x/mcp", "args": ["ignored"]},
                "only supported for stdio",
            ),
            (
                {"name": "bad", "command": "npx", "auth": "oauth"},
                "not supported for stdio",
            ),
            (
                {"name": "bad", "url": "https://x/mcp", "auth": "header"},
                "Bearer token is required",
            ),
            (
                {
                    "name": "bad",
                    "url": "https://x/mcp",
                    "auth": "header",
                    "bearer_token": "Bearer   ",
                },
                "Bearer token is required",
            ),
            (
                {"name": "bad", "url": "https://x/mcp", "bearer_token": "secret"},
                "requires header authentication",
            ),
            (
                {"name": "bad", "url": "https://x/mcp", "command": "npx"},
                "exactly one",
            ),
            (
                {"name": "bad", "url": "https://x/mcp", "auth": "unknown"},
                "Unsupported auth mode",
            ),
        ],
    )
    def test_transport_auth_contract_is_enforced(self, payload, error):
        response = self.client.post("/api/mcp/servers", json=payload)

        assert response.status_code == 400
        assert error in response.json()["detail"]


class TestCredentialPoolEndpoints:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()


    def test_env_seeded_delete_stays_deleted(self):
        """#55217: DELETE must suppress the source or load_pool() resurrects it.

        load_pool() re-seeds from ~/.hermes/.env on every call, so removing
        just the pool row silently reverts on the next dashboard refresh.
        The endpoint must mirror `hermes auth remove`: clean up the backing
        source and suppress (provider, source).
        """
        from agent.credential_pool import load_pool
        from hermes_cli.auth import is_source_suppressed
        from hermes_cli.config import save_env_value

        fake_key = "sk-or-" + "x" * 20  # constructed, never a real key shape
        save_env_value("OPENROUTER_API_KEY", fake_key)

        entries = load_pool("openrouter").entries()
        assert [e.source for e in entries] == ["env:OPENROUTER_API_KEY"]

        r = self.client.delete("/api/credentials/pool/openrouter/1")
        assert r.status_code == 200

        # Suppressed exactly like the CLI removal path.
        assert is_source_suppressed("openrouter", "env:OPENROUTER_API_KEY")

        # Even if the backing var comes back (shell export, another process
        # rewriting .env), the removal must stay sticky.
        save_env_value("OPENROUTER_API_KEY", fake_key)
        assert load_pool("openrouter").entries() == []
        assert self.client.get("/api/credentials/pool").json()["providers"] == []

    def test_post_readd_lifts_suppression(self):
        """Re-adding via POST is an explicit re-engagement — suppressions lift.

        Mirrors `hermes auth add`, which clears every suppression for the
        provider so a user who deleted a credential and re-adds one isn't
        silently blocked from env re-seeding.
        """
        from agent.credential_pool import load_pool
        from hermes_cli.auth import is_source_suppressed
        from hermes_cli.config import save_env_value

        fake_key = "sk-or-" + "y" * 20
        save_env_value("OPENROUTER_API_KEY", fake_key)
        load_pool("openrouter")
        assert self.client.delete("/api/credentials/pool/openrouter/1").status_code == 200
        assert is_source_suppressed("openrouter", "env:OPENROUTER_API_KEY")

        r = self.client.post(
            "/api/credentials/pool",
            json={"provider": "openrouter", "api_key": "sk-or-" + "z" * 20},
        )
        assert r.status_code == 200
        assert not is_source_suppressed("openrouter", "env:OPENROUTER_API_KEY")

        # Key back in .env + suppression lifted → env entry seeds alongside
        # the manual one.
        save_env_value("OPENROUTER_API_KEY", fake_key)
        sources = sorted(e.source for e in load_pool("openrouter").entries())
        assert sources == ["env:OPENROUTER_API_KEY", "manual"]


class TestMemoryEndpoints:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()
        from hermes_constants import get_hermes_home

        (get_hermes_home() / "memories").mkdir(parents=True, exist_ok=True)

    def test_status_and_select(self):
        data = self.client.get("/api/memory").json()
        assert "active" in data and "providers" in data and "builtin_files" in data

        r = self.client.put("/api/memory/provider", json={"provider": "built-in"})
        assert r.status_code == 200 and r.json()["active"] == ""

        r = self.client.put(
            "/api/memory/provider", json={"provider": "no-such-provider-xyz"}
        )
        assert r.status_code == 400

    def test_reset_targets(self):
        from hermes_constants import get_hermes_home

        mem = get_hermes_home() / "memories"
        (mem / "MEMORY.md").write_text("notes")
        (mem / "USER.md").write_text("user")

        r = self.client.post("/api/memory/reset", json={"target": "user"})
        assert r.status_code == 200 and "USER.md" in r.json()["deleted"]
        assert (mem / "MEMORY.md").exists()

        assert self.client.post(
            "/api/memory/reset", json={"target": "bogus"}
        ).status_code == 400

    _SCOPEDPROV_INIT = """
from agent.memory_provider import MemoryProvider
from agent.secret_scope import get_secret


class ScopedProvMemoryProvider(MemoryProvider):
    @property
    def name(self):
        return "scopedprov"

    def is_available(self):
        # A credentialed provider: availability IS a scoped secret read.
        return bool(get_secret("SCOPEDPROV_API_KEY"))

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []
"""

    def test_plugins_hub_resolves_launch_profile_secrets_under_multiplex(self):
        """The hub is built for the dashboard's own (launch) profile. Once the process hosts a
        second profile home, ``get_secret`` fails closed for unscoped reads; a provider whose
        ``is_available`` reads the launch profile's credential must still resolve it from the
        launch home's ``.env`` instead of rendering "unavailable" with no visible error
        (``probe_availability`` swallows the ``UnscopedSecretError``)."""
        from hermes_constants import get_hermes_home
        from hermes_cli.web_server_dashboard import _invalidate_plugins_hub_cache
        from tui_gateway.launch_profile_policy import activate_multi_profile_hosting

        home = get_hermes_home()
        (home / ".env").write_text("SCOPEDPROV_API_KEY=launch-key\n", encoding="utf-8")
        (home / "config.yaml").write_text("plugins:\n  enabled: [scopedprov]\n", encoding="utf-8")
        plugin_dir = home / "plugins" / "scopedprov"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "__init__.py").write_text(self._SCOPEDPROV_INIT, encoding="utf-8")
        _invalidate_plugins_hub_cache()
        activate_multi_profile_hosting()  # the conftest resets the latch after the test

        hub = self.client.get("/api/dashboard/plugins/hub")
        assert hub.status_code == 200, hub.text
        providers = hub.json()["providers"]["memory_options"]
        row = next(p for p in providers if p["name"] == "scopedprov")
        assert row["available"] is True and row["status"] == "ready", row

    _BADBOOL_INIT = """
from agent.memory_provider import MemoryProvider


class BadBoolMemoryProvider(MemoryProvider):
    @property
    def name(self):
        return "badbool"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def get_config_schema(self):
        return [{"key": "flag", "label": "Flag", "kind": "boolean", "required": True,
                 "default": False, "env_var": "BADBOOL_FLAG"}]
"""

    _BADDEFAULT_INIT = """
from agent.memory_provider import MemoryProvider


class BadDefaultMemoryProvider(MemoryProvider):
    @property
    def name(self):
        return "baddefault"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def get_config_schema(self):
        # A provider-authoring bug: the schema's own default is not a boolean.
        return [{"key": "flag", "label": "Flag", "kind": "boolean", "required": True, "default": "enabled"}]
"""

    _BADSCHEMA_INIT = """
from agent.memory_provider import MemoryProvider


class BadSchemaMemoryProvider(MemoryProvider):
    @property
    def name(self):
        return "badschema"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def get_config_schema(self):
        raise RuntimeError("schema read failed")
"""

    def _install_badbool_provider(self, stored_flag=None):
        from hermes_constants import get_hermes_home

        home = get_hermes_home()
        plugin_dir = home / "plugins" / "badbool"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "__init__.py").write_text(self._BADBOOL_INIT, encoding="utf-8")
        config = "plugins:\n  enabled: [badbool]\n"
        if stored_flag is not None:
            rendered = ("true" if stored_flag else "false") if isinstance(stored_flag, bool) else f'"{stored_flag}"'
            config += f"memory:\n  badbool:\n    flag: {rendered}\n"
        (home / "config.yaml").write_text(config, encoding="utf-8")

    def _install_baddefault_provider(self):
        from hermes_constants import get_hermes_home

        home = get_hermes_home()
        plugin_dir = home / "plugins" / "baddefault"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "__init__.py").write_text(self._BADDEFAULT_INIT, encoding="utf-8")
        (home / "config.yaml").write_text("plugins:\n  enabled: [baddefault]\n", encoding="utf-8")

    def _install_badschema_provider(self):
        from hermes_constants import get_hermes_home

        home = get_hermes_home()
        plugin_dir = home / "plugins" / "badschema"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "__init__.py").write_text(self._BADSCHEMA_INIT, encoding="utf-8")
        (home / "config.yaml").write_text("plugins:\n  enabled: [badschema]\n", encoding="utf-8")

    def test_malformed_boolean_config_value_does_not_500_the_listing(self, caplog):
        """A hand-edited memory.<provider>.<flag> that is not a recognized boolean must
        degrade to the field default, not raise out of _coerce_bool and kill every
        provider row in the listing, and must not count as configured input."""
        self._install_badbool_provider("notabool")

        resp = self.client.get("/api/memory")
        assert resp.status_code == 200, resp.text
        row = next(p for p in resp.json()["providers"] if p["name"] == "badbool")
        assert row["configured"] is False and row["status"] == "needs_config", row
        assert "flag" in caplog.text and "default False" in caplog.text, caplog.text
        assert "notabool" not in caplog.text, caplog.text

    def test_malformed_boolean_config_value_does_not_500_the_config_view(self):
        """The per-provider config surface reads the same field helpers: the value
        displays as the default but is not reported as set."""
        self._install_badbool_provider("notabool")

        resp = self.client.get("/api/memory/providers/badbool/config")
        assert resp.status_code == 200, resp.text
        field = next(f for f in resp.json()["fields"] if f["key"] == "flag")
        assert field["value"] is False and field["is_set"] is False, field

    def test_malformed_boolean_stored_value_refuses_activation_without_changing_selection(self):
        """Direct selection must reject the malformed required field rather than make it active."""
        self._install_badbool_provider("notabool")

        resp = self.client.put("/api/memory/provider", json={"provider": "badbool"})
        assert resp.status_code == 400, resp.text
        data = self.client.get("/api/memory").json()
        assert data["active"] == "", data
        row = next(p for p in data["providers"] if p["name"] == "badbool")
        assert row["configured"] is False and row["status"] == "needs_config", row

    def test_explicit_false_boolean_still_counts_as_configured_and_selectable(self):
        """An explicit boolean False is valid input, not a missing or malformed value."""
        self._install_badbool_provider(False)

        resp = self.client.get("/api/memory")
        assert resp.status_code == 200, resp.text
        row = next(p for p in resp.json()["providers"] if p["name"] == "badbool")
        assert row["configured"] is True and row["status"] == "ready", row
        select = self.client.put("/api/memory/provider", json={"provider": "badbool"})
        assert select.status_code == 200, select.text
        assert self.client.get("/api/memory").json()["active"] == "badbool"

    def test_provider_with_broken_schema_is_isolated_in_the_listing(self):
        """A provider whose own field evaluation raises (e.g. a malformed schema default)
        degrades to needs_config instead of failing every provider row."""
        self._install_baddefault_provider()

        resp = self.client.get("/api/memory")
        assert resp.status_code == 200, resp.text
        row = next(p for p in resp.json()["providers"] if p["name"] == "baddefault")
        assert row["configured"] is False and row["status"] == "needs_config", row

    def test_broken_schema_provider_refuses_activation_with_400_not_500(self):
        """_require_memory_provider_ready must reach its intended 400, not die inside
        _discover_memory_provider_statuses on the broken provider."""
        self._install_baddefault_provider()

        resp = self.client.put("/api/memory/provider", json={"provider": "baddefault"})
        assert resp.status_code == 400, resp.text

    def test_broken_schema_default_config_view_returns_400(self):
        """The config surface maps the malformed schema default's ValueError to 400."""
        self._install_baddefault_provider()

        resp = self.client.get("/api/memory/providers/baddefault/config")
        assert resp.status_code == 400, resp.text

    def test_provider_whose_schema_read_fails_is_not_reported_ready(self):
        """A schema that failed to load is not an empty schema: readiness is unknown."""
        self._install_badschema_provider()

        resp = self.client.get("/api/memory")
        assert resp.status_code == 200, resp.text
        row = next(p for p in resp.json()["providers"] if p["name"] == "badschema")
        assert row["configured"] is False and row["status"] == "needs_config", row

    def test_malformed_boolean_env_value_does_not_500_the_listing(self, monkeypatch):
        """The env_var fallback reads through the same coercion: a bad env value degrades
        to the field default for display but does not count as configured input."""
        self._install_badbool_provider()
        monkeypatch.setenv("BADBOOL_FLAG", "notabool")

        resp = self.client.get("/api/memory")
        assert resp.status_code == 200, resp.text
        row = next(p for p in resp.json()["providers"] if p["name"] == "badbool")
        assert row["configured"] is False and row["status"] == "needs_config", row


class TestPairingEndpoints:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()

    def test_approve_pending_request_id(self):
        from gateway.pairing import PairingStore

        store = PairingStore()
        bot_code = store.generate_code("telegram", "user1", "Alice")
        data = self.client.get("/api/pairing").json()
        request_id = data["pending"][0]["request_id"]

        assert request_id
        assert request_id != bot_code

        r = self.client.post(
            "/api/pairing/approve",
            json={"platform": "telegram", "request_id": request_id},
        )

        assert r.status_code == 200
        assert r.json()["user"]["user_id"] == "user1"
        assert self.client.get("/api/pairing").json()["pending"] == []

    def test_pairing_is_isolated_per_profile(self):
        """A named profile's approvals must land in the store its own gateway reads.

        The gateway keeps one PairingStore per served profile, so an approval
        written to the global store grants access the running gateway never
        consults — the user stays locked out with the dashboard showing them
        as approved.
        """
        from gateway.pairing import PairingStore
        from hermes_constants import get_hermes_home

        (get_hermes_home() / "profiles" / "work").mkdir(parents=True, exist_ok=True)
        (get_hermes_home() / "profiles" / "work" / "config.yaml").write_text("{}\n")  # identity marker
        PairingStore().generate_code("telegram", "global-1", "GlobalGuy")
        PairingStore(profile="work").generate_code("telegram", "work-1", "WorkGal")

        listed = self.client.get("/api/pairing?profile=work").json()["pending"]
        assert [row["user_id"] for row in listed] == ["work-1"]

        r = self.client.post(
            "/api/pairing/approve",
            json={
                "platform": "telegram",
                "request_id": listed[0]["request_id"],
                "profile": "work",
            },
        )
        assert r.status_code == 200

        # The grant is visible to the profile's own store — what the gateway reads.
        assert PairingStore(profile="work").is_approved("telegram", "work-1") is True

        # ...and it never leaked into the global store, whose own pending row
        # is still waiting. (Asserted against this user rather than an empty
        # list: the module-level PAIRING_DIR is bound at import, so the global
        # store carries whatever earlier cases in this class approved.)
        global_view = self.client.get("/api/pairing").json()
        assert PairingStore().is_approved("telegram", "work-1") is False
        assert "work-1" not in [row["user_id"] for row in global_view["approved"]]
        assert "global-1" in [row["user_id"] for row in global_view["pending"]]

    @pytest.mark.parametrize("via", ["request_id", "code"])
    def test_grant_and_revoke_edit_only_the_named_profiles_allowlist(self, monkeypatch, via):
        """#77490: the allowlist mirror of a named profile's grant went into the root ``.env``, which
        let the user into the default profile too. A revoke clears that profile's live bot only."""
        from types import SimpleNamespace

        import gateway.run as gateway_run
        from gateway.pairing import PairingStore
        from hermes_constants import get_hermes_home

        def allowed(home):
            return next(line.partition("=")[2].strip("'\"") for line in (home / ".env").read_text().splitlines()
                        if line.startswith("TELEGRAM_ALLOWED_USERS="))

        def bot(*users):
            return SimpleNamespace(platform=SimpleNamespace(value="telegram"), _allowed_user_ids=set(users))

        root, work = get_hermes_home(), get_hermes_home() / "profiles" / "work"
        work.mkdir(parents=True, exist_ok=True)
        (work / "config.yaml").write_text("{}\n")  # identity marker
        (root / ".env").write_text("TELEGRAM_ALLOWED_USERS=111,333\n")
        (work / ".env").write_text("TELEGRAM_ALLOWED_USERS=222\n")
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111,333")
        root_bot, work_bot = bot("111", "333"), bot("222", "333")
        runner = SimpleNamespace(adapters={"telegram": root_bot}, _profile_adapters={"work": {"telegram": work_bot}},
                                 _primary_profile_name="default")
        monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)
        code = PairingStore(profile="work").generate_code("telegram", "333", "Eve")
        pending = self.client.get("/api/pairing?profile=work").json()["pending"]
        target = {"code": code} if via == "code" else {"request_id": pending[0]["request_id"]}

        r = self.client.post("/api/pairing/approve", json={"platform": "telegram", "profile": "work", **target})
        assert r.status_code == 200, r.text
        assert (allowed(root), allowed(work)) == ("111,333", "222,333")

        r = self.client.post("/api/pairing/revoke",
                             json={"platform": "telegram", "user_id": "333", "profile": "work"})
        assert r.status_code == 200, r.text
        assert (allowed(root), allowed(work)) == ("111,333", "222")
        assert (root_bot._allowed_user_ids, work_bot._allowed_user_ids) == ({"111", "333"}, {"222"})

    def test_grant_and_revoke_without_a_profile_edit_the_dashboards_own_allowlist(self, monkeypatch):
        import os
        from types import SimpleNamespace

        import gateway.run as gateway_run
        from gateway.pairing import PairingStore
        from hermes_constants import get_hermes_home

        env = get_hermes_home() / ".env"
        env.write_text("TELEGRAM_ALLOWED_USERS=111\n")
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111")
        bot = SimpleNamespace(platform=SimpleNamespace(value="telegram"), _allowed_user_ids={"111", "444"})
        monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: SimpleNamespace(
            adapters={"telegram": bot}, _profile_adapters={}, _primary_profile_name="default"))
        code = PairingStore().generate_code("telegram", "444", "Dan")

        assert self.client.post("/api/pairing/approve", json={"platform": "telegram", "code": code}).status_code == 200
        assert "111,444" in env.read_text() and os.environ["TELEGRAM_ALLOWED_USERS"] == "111,444"
        assert self.client.post("/api/pairing/revoke",
                                json={"platform": "telegram", "user_id": "444"}).status_code == 200
        assert "444" not in env.read_text() and os.environ["TELEGRAM_ALLOWED_USERS"] == "111"
        assert bot._allowed_user_ids == {"111"}

        # A user only the running process still lists is cleared from the live bot too.
        PairingStore()._approve_user("telegram", "555", "")
        env.write_text("TELEGRAM_ALLOWED_USERS=111\n")
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111,555")
        bot._allowed_user_ids.add("555")
        assert self.client.post("/api/pairing/revoke",
                                json={"platform": "telegram", "user_id": "555"}).status_code == 200
        assert bot._allowed_user_ids == {"111"} and os.environ["TELEGRAM_ALLOWED_USERS"] == "111"

    @staticmethod
    def _telegram_bot(*users):
        from types import SimpleNamespace

        return SimpleNamespace(platform=SimpleNamespace(value="telegram"), _allowed_user_ids=set(users))

    @staticmethod
    def _run_gateway(monkeypatch, primary, **secondary):
        from types import SimpleNamespace

        import gateway.run as gateway_run

        runner = SimpleNamespace(adapters={"telegram": primary}, _primary_profile_name="default",
                                 _profile_adapters={name: {"telegram": bot} for name, bot in secondary.items()})
        monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)

    @staticmethod
    def _allowed(home):
        for line in (home / ".env").read_text().splitlines():
            if line.startswith("TELEGRAM_ALLOWED_USERS="):
                return line.partition("=")[2].strip("'\"")
        return None

    def _approve(self, user_id, profile=None):
        from gateway.pairing import PairingStore

        code = PairingStore(profile=profile).generate_code("telegram", user_id, "")
        r = self.client.post("/api/pairing/approve", json={"platform": "telegram", "code": code, "profile": profile})
        assert r.status_code == 200, r.text

    def _revoke(self, user_id, profile=None):
        r = self.client.post("/api/pairing/revoke",
                             json={"platform": "telegram", "user_id": user_id, "profile": profile})
        assert r.status_code == 200, r.text

    @pytest.mark.parametrize("profile", ["default", "current"])
    def test_revoke_naming_the_launch_profile_clears_a_user_only_the_process_lists(self, monkeypatch, profile):
        import os

        from gateway.pairing import PairingStore
        from hermes_constants import get_hermes_home

        (get_hermes_home() / ".env").write_text("TELEGRAM_ALLOWED_USERS=111\n")
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111,555")
        bot = self._telegram_bot("111", "555")
        self._run_gateway(monkeypatch, bot)
        PairingStore()._approve_user("telegram", "555", "")

        self._revoke("555", profile)
        assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111" and bot._allowed_user_ids == {"111"}

    @pytest.mark.parametrize(("process", "saved", "left"), [
        ("111", "111,444", "111"),
        (None, "111,444", "111"),
        ("*,222", "111,444", "111"),  # entries the operator took out of the file stay out
        ("111", "${OWNER_ID},444", "111"),
    ])
    def test_revoke_clears_a_user_only_the_env_file_lists(self, monkeypatch, process, saved, left):
        """``hermes pairing approve`` in another process adds the user to ``.env`` only."""
        from gateway.pairing import PairingStore
        from hermes_constants import get_hermes_home

        PairingStore()._approve_user("telegram", "444", "")
        monkeypatch.setenv("OWNER_ID", "111")
        monkeypatch.delenv("TELEGRAM_ALLOWED_USERS", raising=False)
        if process:
            monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", process)
        (get_hermes_home() / ".env").write_text(f"TELEGRAM_ALLOWED_USERS={saved}\n")

        self._revoke("444", "default")
        assert self._allowed(get_hermes_home()) == left

    def test_revoke_keeps_entries_the_settings_page_removed_out(self, monkeypatch):
        from hermes_constants import get_hermes_home

        root, work = get_hermes_home(), get_hermes_home() / "profiles" / "work"
        work.mkdir(parents=True)
        (work / "config.yaml").write_text("{}\n")
        (root / ".env").write_text("TELEGRAM_ALLOWED_USERS=111,222\n")
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111,222")
        assert self.client.get("/api/messaging/platforms?profile=work").status_code == 200  # serves two profiles now
        self._approve("444")
        assert self.client.put("/api/env", json={"key": "TELEGRAM_ALLOWED_USERS", "value": "111,444"}).status_code == 200

        self._revoke("444")
        assert self._allowed(root) == "111"

    def test_revoke_of_a_user_named_through_a_template_holds(self, monkeypatch):
        from gateway.pairing import PairingStore
        from hermes_constants import get_hermes_home

        PairingStore()._approve_user("telegram", "111", "")
        monkeypatch.setenv("OWNER_ID", "111")
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111,444")
        (get_hermes_home() / ".env").write_text("TELEGRAM_ALLOWED_USERS=${OWNER_ID},444\n")

        self._revoke("111")
        assert self._allowed(get_hermes_home()) == "444"

    @pytest.mark.parametrize("profile", [None, "default"])
    @pytest.mark.parametrize("others", ["111", ""])
    def test_launch_revoke_holds_once_another_profile_is_served(self, monkeypatch, profile, others):
        """The process env and the frozen launch env must follow the change, or the next grant (or, for
        the last user, the launch profile's own scope) brings the revoked user back."""
        import os

        from hermes_constants import get_hermes_home
        from tui_gateway.launch_profile_policy import launch_secret_scope

        root, work = get_hermes_home(), get_hermes_home() / "profiles" / "work"
        work.mkdir(parents=True)
        (work / "config.yaml").write_text("{}\n")
        (work / ".env").write_text("TELEGRAM_ALLOWED_USERS=222\n")
        listed = ",".join(filter(None, [others, "444"]))
        (root / ".env").write_text(f"TELEGRAM_ALLOWED_USERS={listed}\n")
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", listed)
        self._approve("444", profile)
        self._approve("333", "work")  # from here on the process serves several profiles
        assert os.environ["TELEGRAM_ALLOWED_USERS"] == listed

        self._revoke("444", profile)
        assert launch_secret_scope(root).get("TELEGRAM_ALLOWED_USERS", "") == others
        self._approve("555", profile)
        assert self._allowed(root) == (f"{others},555" if others else "")
        assert self._allowed(work) == "222,333"

    def test_overlapping_changes_of_a_named_profile_keep_the_revoke(self, monkeypatch):
        from gateway.pairing import PairingStore
        from hermes_constants import get_hermes_home

        work = get_hermes_home() / "profiles" / "work"
        work.mkdir(parents=True)
        (work / "config.yaml").write_text("{}\n")
        (work / ".env").write_text("TELEGRAM_ALLOWED_USERS=222\n")
        self._approve("333", "work")
        approve_code = PairingStore.approve_code

        def approve_after_a_revoke(store, platform, code):
            self._revoke("333", "work")  # lands after this request entered its scope
            return approve_code(store, platform, code)

        monkeypatch.setattr(PairingStore, "approve_code", approve_after_a_revoke)
        self._approve("444", "work")
        assert self._allowed(work) == "222,444"

    def test_overlapping_changes_of_a_named_profile_keep_the_approval(self, monkeypatch):
        from gateway.pairing import PairingStore
        from hermes_constants import get_hermes_home

        work = get_hermes_home() / "profiles" / "work"
        work.mkdir(parents=True)
        (work / "config.yaml").write_text("{}\n")
        (work / ".env").write_text("TELEGRAM_ALLOWED_USERS=222\n")
        self._approve("333", "work")
        revoke = PairingStore.revoke

        def revoke_after_an_approval(store, platform, user_id):
            self._approve("444", "work")  # lands after this request entered its scope
            return revoke(store, platform, user_id)

        monkeypatch.setattr(PairingStore, "revoke", revoke_after_an_approval)
        self._revoke("333", "work")
        assert self._allowed(work) == "222,444"

    @pytest.mark.platforms("posix")  # creating a symlink needs a privilege on Windows
    @pytest.mark.parametrize("launched", [False, True])
    def test_revoke_reaches_the_bot_of_a_linked_profile_folder(self, monkeypatch, tmp_path, launched):
        from hermes_constants import get_hermes_home

        root, real = get_hermes_home(), tmp_path / "elsewhere"
        real.mkdir()
        (real / "config.yaml").write_text("{}\n")
        (real / ".env").write_text("TELEGRAM_ALLOWED_USERS=222\n")
        (root / "profiles").mkdir(exist_ok=True)
        (root / "profiles" / "work").symlink_to(real)
        root_bot, work_bot = self._telegram_bot("333"), self._telegram_bot("222", "333")
        self._run_gateway(monkeypatch, root_bot, work=work_bot)
        if launched:
            monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
            monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "222")
        profile = None if launched else "work"
        self._approve("333", profile)

        self._revoke("333", profile)
        assert self._allowed(real) == "222"
        assert (root_bot._allowed_user_ids, work_bot._allowed_user_ids) == ({"333"}, {"222"})

    @pytest.mark.parametrize(("home", "primary", "reached"), [
        ("other", "default", True),           # a launch home that is no profile folder
        ("other", "custom", True),            # the same on a single-profile gateway
        ("profiles/work", "work", True),      # a single-profile gateway of a named profile
        ("profiles/work", "default", False),  # a launch profile with no bot of its own
    ])
    def test_revoke_reaches_the_primary_bots_only_for_their_own_profile(self, monkeypatch, tmp_path, home, primary,
                                                                       reached):
        import gateway.run as gateway_run
        from gateway.pairing import PairingStore

        root = tmp_path / ".hermes"
        launch = root / home
        launch.mkdir(parents=True)
        (launch / "config.yaml").write_text("{}\n")
        monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
        monkeypatch.setenv("HERMES_HOME", str(launch))
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111")
        bot = self._telegram_bot("111", "444")
        self._run_gateway(monkeypatch, bot)
        gateway_run._gateway_runner_ref()._primary_profile_name = primary
        PairingStore()._approve_user("telegram", "444", "")

        self._revoke("444")
        assert bot._allowed_user_ids == ({"111"} if reached else {"111", "444"})

    def test_unknown_profile_is_rejected(self):
        assert self.client.get("/api/pairing?profile=ghost").status_code == 404


class TestWebhookEndpoints:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()


    def test_create_webhook_persists_script(self):
        from hermes_cli.config import load_config, save_config

        cfg = load_config()
        cfg.setdefault("platforms", {})["webhook"] = {
            "enabled": True,
            "extra": {"host": "0.0.0.0", "port": 8644},
        }
        save_config(cfg)

        r = self.client.post(
            "/api/webhooks",
            json={
                "name": "todoist",
                "deliver": "log",
                "script": "todoist_filter.py",
            },
        )
        assert r.status_code == 200
        assert r.json()["script"] == "todoist_filter.py"

        subs = self.client.get("/api/webhooks").json()["subscriptions"]
        assert subs[0]["script"] == "todoist_filter.py"

        # A re-POST is a general update, not an enable: an explicit disable must survive it.
        assert self.client.put("/api/webhooks/todoist/enabled", json={"enabled": False}).status_code == 200
        assert self.client.post("/api/webhooks", json={"name": "todoist", "deliver": "log"}).status_code == 200
        from hermes_cli.webhook import _load_subscriptions
        assert _load_subscriptions()["todoist"]["enabled"] is False

    @pytest.mark.parametrize("pin", ["github", False, ""])  # the gateway refuses an invalid pin; dropping it unpins
    def test_re_post_keeps_the_route_signature_pin(self, pin):
        """A re-POST replaces the record; losing the pin would republish the route accepting body-only
        GitHub/Linear MACs again (#84265)."""
        from hermes_cli.config import load_config, save_config
        from hermes_cli.webhook import _load_subscriptions, _mutate_subscriptions

        cfg = load_config()
        cfg.setdefault("platforms", {})["webhook"] = {"enabled": True, "extra": {"host": "0.0.0.0", "port": 8644}}
        save_config(cfg)
        assert self.client.post("/api/webhooks", json={"name": "gh", "deliver": "log"}).status_code == 200
        assert _load_subscriptions()["gh"]["signature"] == "generic"  # new dashboard routes are pinned
        _mutate_subscriptions(lambda subs: subs["gh"].update(signature=pin))

        assert self.client.post("/api/webhooks", json={"name": "gh", "deliver": "log"}).status_code == 200

        assert _load_subscriptions()["gh"]["signature"] == pin

    def test_enable_platform_starts_gateway_restart(self, monkeypatch):
        from hermes_cli.config import load_config

        _web_server_gateway._ACTION_PROCS.pop("gateway-restart", None)
        restart_calls = []

        class FakeRestartProc:
            pid = 4242

        def fake_spawn_action(subcommand, name):
            restart_calls.append((subcommand, name))
            return FakeRestartProc()

        monkeypatch.setattr(_web_server_gateway, "_spawn_hermes_action", fake_spawn_action)

        r = self.client.post("/api/webhooks/enable")

        assert r.status_code == 200
        assert r.json() == {
            "ok": True,
            "platform": "webhook",
            "enabled": True,
            "needs_restart": False,
            "restart_started": True,
            "restart_action": "gateway-restart",
            "restart_pid": 4242,
        }
        # The default home is named explicitly: a bare child would re-read the sticky active_profile.
        assert restart_calls == [(["-p", "default", "gateway", "restart"], "gateway-restart")]
        assert load_config()["platforms"]["webhook"]["enabled"] is True
        assert self.client.get("/api/webhooks").json()["enabled"] is True


    def test_enable_platform_reuses_inflight_gateway_restart(self, monkeypatch):
        from hermes_cli.config import load_config

        _web_server_gateway._ACTION_PROCS.pop("gateway-restart", None)

        class FakeRunningProc:
            pid = 5151

            def poll(self):
                return None

        monkeypatch.setitem(_web_server_gateway._ACTION_PROCS, "gateway-restart", FakeRunningProc())

        def fail_spawn_action(subcommand, name):
            raise AssertionError("must not spawn a second concurrent restart")

        monkeypatch.setattr(_web_server_gateway, "_spawn_hermes_action", fail_spawn_action)

        r = self.client.post("/api/webhooks/enable")

        assert r.status_code == 200
        data = r.json()
        assert data["needs_restart"] is False
        assert data["restart_started"] is True
        assert data["restart_pid"] == 5151
        assert load_config()["platforms"]["webhook"]["enabled"] is True


class TestOpsEndpoints:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()


    def test_hooks_list_reads_config(self):
        from hermes_cli.config import load_config, save_config

        cfg = load_config()
        cfg["hooks"] = {
            "pre_tool_call": [
                {"matcher": "terminal", "command": "/bin/echo hi", "timeout": 5}
            ]
        }
        save_config(cfg)
        data = self.client.get("/api/ops/hooks").json()
        assert data["hooks"][0]["command"] == "/bin/echo hi"
        assert "valid_events" in data and len(data["valid_events"]) >= 1

    def test_hook_create_and_delete(self):
        # Create with consent approval.
        r = self.client.post(
            "/api/ops/hooks",
            json={
                "event": "pre_tool_call",
                "command": "/bin/echo created",
                "matcher": "terminal",
                "timeout": 7,
                "approve": True,
            },
        )
        assert r.status_code == 200 and r.json()["approved"] is True

        hooks = self.client.get("/api/ops/hooks").json()["hooks"]
        created = [h for h in hooks if h["command"] == "/bin/echo created"]
        assert created and created[0]["allowed"] is True

        # Unknown event rejected.
        assert self.client.post(
            "/api/ops/hooks", json={"event": "no_such_event", "command": "/x"}
        ).status_code == 400

        # Delete it.
        r = self.client.request(
            "DELETE",
            "/api/ops/hooks",
            json={"event": "pre_tool_call", "command": "/bin/echo created"},
        )
        assert r.status_code == 200
        hooks2 = self.client.get("/api/ops/hooks").json()["hooks"]
        assert not [h for h in hooks2 if h["command"] == "/bin/echo created"]


class TestSessionManagementEndpoints:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_session

        with open_persistence(profile_scope()) as db:
            seed_session(db, "sess-x", "cli")


    def test_prune_attr_filter_suppresses_default_cutoff(self):
        # An attribute filter without an explicit older_than_days matches all
        # ages (mirrors the CLI: any filter disables the implicit 90-day
        # default). dry_run so nothing is deleted; the seeded session is
        # recent + ended, so it would be invisible under a 90-day cutoff.
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_session

        with open_persistence(profile_scope()) as db:
            seed_session(db, "sess-recent-ended", "cli", end_reason="completed")

        r = self.client.post(
            "/api/sessions/prune",
            json={"source": "cli", "dry_run": True},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["matched"] >= 1
        assert "skipped_open" in body
        assert "oldest_started_at" in body and "newest_started_at" in body
        assert "oldest_last_active" in body and "newest_last_active" in body
        assert all("last_active" in session for session in body["sessions"])

    def test_prune_reports_open_sessions_excluded_by_safety_guard(self):
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_holder import raw_holder
        from tests.fixtures.storage_seed import seed_session

        with open_persistence(profile_scope()) as db:
            seed_session(db, "sess-old-open", "skip-test")
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET started_at = ? WHERE id = ?",
                (1.0, "sess-old-open"),
            ))

        r = self.client.post(
            "/api/sessions/prune",
            json={"older_than_days": 1, "source": "skip-test"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["removed"] == 0
        assert body["skipped_open"] == 1

        with open_persistence(profile_scope()) as db:
            assert db.sessions.get("sess-old-open") is not None


class _FakeMeta:
    """Minimal SkillMeta stand-in for monkeypatched source search."""

    def __init__(self, identifier, trust_level="community", source="github"):
        self.name = identifier.rsplit("/", 1)[-1]
        self.description = "desc"
        self.source = source
        self.identifier = identifier
        self.trust_level = trust_level
        self.repo = "owner/repo"
        self.tags = ["a", "b"]
        # Used by the preview endpoint's getattr() fallbacks.
        self.files = {}


class _FakeBundle:
    def __init__(self, identifier, source="github", trust_level="community"):
        self.name = identifier.rsplit("/", 1)[-1]
        self.identifier = identifier
        self.source = source
        self.trust_level = trust_level
        self.description = "desc"
        self.repo = "owner/repo"
        self.tags = ["a", "b"]
        # Mix str + bytes to exercise the decode-or-placeholder branch.
        self.files = {
            "SKILL.md": b"---\nname: x\n---\nbody text",
            "icon.png": b"\xff\xd8\xff\xe0binary",
            "notes.txt": "plain string content",
        }
        self.metadata = {}


class TestSkillsHubSourcesEndpoint:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()

    def test_sources_lists_configured_hubs(self, monkeypatch):
        # The endpoint should enumerate the configured hub sources without
        # requiring any live network — monkeypatch the router.
        class _Src:
            is_available = False

            def __init__(self, sid):
                self._sid = sid

            def source_id(self):
                return self._sid

            def search(self, q, limit=10):
                return [_FakeMeta("hermes-index/featured-skill", "trusted")]

        def _fake_router():
            srcs = [_Src("official"), _Src("github")]
            # hermes-index source advertises availability + featured search.
            idx = _Src("hermes-index")
            idx.is_available = True
            srcs.insert(1, idx)
            return srcs

        monkeypatch.setattr(
            "tools.skills_hub_search.create_source_router", _fake_router
        )
        r = self.client.get("/api/skills/hub/sources")
        assert r.status_code == 200
        body = r.json()
        ids = {s["id"] for s in body["sources"]}
        assert {"official", "github", "hermes-index"} <= ids
        # Every source carries a human label.
        assert all(s.get("label") for s in body["sources"])
        assert body["index_available"] is True
        # Featured pulled from the index (zero extra API calls).
        assert len(body["featured"]) == 1
        assert body["featured"][0]["trust_level"] == "trusted"
        assert isinstance(body["installed"], dict)


class TestOfficialSkillsCatalogEndpoint:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()

    def test_lists_full_catalog_with_installed_flags(self, monkeypatch):
        # Serve the catalog from OptionalSkillSource.list_local() (no network),
        # with the per-profile installed map marking already-installed rows.
        metas = [
            _FakeMeta("official/gifs/gif-search", "builtin", "official"),
            _FakeMeta("official/creative/ascii-art", "builtin", "official"),
        ]
        monkeypatch.setattr(
            "tools.skills_hub_official.OptionalSkillSource.list_local",
            lambda self: metas,
        )
        monkeypatch.setattr(
            "hermes_cli.web_routers.skills._installed_hub_identifiers",
            lambda profile=None: {"official/gifs/gif-search": {"name": "gif-search"}},
        )
        r = self.client.get("/api/skills/hub/official")
        assert r.status_code == 200
        skills = r.json()["skills"]
        by_ident = {s["identifier"]: s for s in skills}
        assert set(by_ident) == {
            "official/gifs/gif-search",
            "official/creative/ascii-art",
        }
        # Category derived from the identifier's directory segment.
        assert by_ident["official/gifs/gif-search"]["category"] == "gifs"
        assert by_ident["official/creative/ascii-art"]["category"] == "creative"
        # Installed flag comes from the profile's hub lock.
        assert by_ident["official/gifs/gif-search"]["installed"] is True
        assert by_ident["official/creative/ascii-art"]["installed"] is False


class TestSkillsHubPreviewEndpoint:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()


    def test_preview_returns_skill_md_text(self, monkeypatch):
        monkeypatch.setattr(
            "tools.skills_hub_search.create_source_router", list
        )
        bundle = _FakeBundle("github/owner/repo/x")
        meta = _FakeMeta("github/owner/repo/x")
        monkeypatch.setattr(
            "hermes_cli.skills_hub._resolve_source_meta_and_bundle",
            lambda ident, sources: (meta, bundle, None),
        )
        r = self.client.get(
            "/api/skills/hub/preview?identifier=github/owner/repo/x"
        )
        assert r.status_code == 200
        body = r.json()
        # Bytes-stored SKILL.md decodes to text.
        assert "body text" in body["skill_md"]
        # Binary file is masked, text files decode.
        assert "icon.png" in body["files"]
        assert sorted(body["files"]) == ["SKILL.md", "icon.png", "notes.txt"]

    def test_preview_404_when_unresolved(self, monkeypatch):
        monkeypatch.setattr(
            "tools.skills_hub_search.create_source_router", list
        )
        monkeypatch.setattr(
            "hermes_cli.skills_hub._resolve_source_meta_and_bundle",
            lambda ident, sources: (None, None, None),
        )
        r = self.client.get("/api/skills/hub/preview?identifier=nope/x")
        assert r.status_code == 404


class TestSkillsHubScanEndpoint:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()


    def test_scan_returns_verdict_and_policy(self, monkeypatch):
        from tools.skills_guard import ScanResult, Finding

        monkeypatch.setattr(
            "tools.skills_hub_search.create_source_router", list
        )
        bundle = _FakeBundle("github/owner/repo/x", trust_level="community")
        monkeypatch.setattr(
            "hermes_cli.skills_hub._resolve_source_meta_and_bundle",
            lambda ident, sources: (None, bundle, None),
        )

        from pathlib import Path

        monkeypatch.setattr(
            "tools.skills_hub_install.quarantine_bundle", lambda b: Path("/tmp/_fake_q")
        )

        fake_result = ScanResult(
            skill_name="x",
            source="github/owner/repo/x",
            trust_level="community",
            verdict="caution",
            findings=[
                Finding(
                    pattern_id="p",
                    severity="high",
                    category="exfiltration",
                    file="SKILL.md",
                    line=10,
                    match="m",
                    description="leaks data",
                )
            ],
            summary="s",
        )
        monkeypatch.setattr(
            "tools.skills_guard.scan_skill",
            lambda path, source="community", trust_level=None: fake_result,
        )
        # Avoid touching the filesystem during cleanup.
        monkeypatch.setattr("shutil.rmtree", lambda *a, **k: None)

        r = self.client.get(
            "/api/skills/hub/scan?identifier=github/owner/repo/x"
        )
        assert r.status_code == 200
        body = r.json()
        assert body["verdict"] == "caution"
        assert body["trust_level"] == "community"
        # community + caution => blocked by install policy.
        assert body["policy"] == "block"
        assert body["severity_counts"]["high"] == 1
        assert body["findings"][0]["category"] == "exfiltration"
        assert body["findings"][0]["file"] == "SKILL.md"


class TestUpdateCheckEndpoint:
    """``GET /api/hermes/update/check`` reports availability without applying.

    Powers the dashboard's check-before-you-update flow: the System page
    shows the commit-behind count and asks the user to confirm before
    ``POST /api/hermes/update`` runs ``hermes update``.
    """

    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()

    def test_git_install_reports_behind_count(self, monkeypatch):

        monkeypatch.setattr(_cfg_mod, "detect_install_method", lambda *a, **k: "git")
        # Stub the shared checker so the contract is deterministic (no network).
        from hermes_cli import banner

        monkeypatch.setattr("hermes_cli.source_check.check_for_updates", lambda **kw: {"behind": 5, "commits": []})

        r = self.client.get("/api/hermes/update/check")
        assert r.status_code == 200
        body = r.json()
        assert {
            "install_method",
            "current_version",
            "behind",
            "update_available",
            "can_apply",
            "update_command",
            "message",
        } <= set(body)
        assert body["install_method"] == "git"
        assert body["behind"] == 5
        assert body["update_available"] is True
        # git/pip installs can apply the update in place from the dashboard.
        assert body["can_apply"] is True


    @pytest.mark.parametrize("version", [None, "", "1.2.3"])
    @pytest.mark.parametrize("held", [True, False], ids=["held", "rollback"])
    def test_release_message_names_only_a_known_version(self, monkeypatch, version, held):
        monkeypatch.setattr(_cfg_mod, "detect_install_method", lambda *a, **k: "git")
        monkeypatch.setattr("hermes_cli.source_check.check_for_updates", lambda **kw: {
            "behind": 0 if held else -1, "held": "downgrade" if held else None,
            "rollback": not held, "sourceVersion": version, "channel": "preview", "commits": [],
        })

        response = self.client.get("/api/hermes/update/check")
        assert response.status_code == 200
        body = response.json()
        release = "preview release" + (f" v{version}" if version else "")
        assert body["message"].startswith(f"This build is newer than {release}," if held else
                                          f"This build is newer than {release}.")
        assert body["update_available"] is not held
        assert body["source_version"] == version
        if held:
            assert body["held"] == "downgrade"
        else:
            assert "Updating moves it back" in body["message"]

    def test_managed_runtime_dashboard_is_not_applyable(self, monkeypatch):

        monkeypatch.setattr(_web_server_files, "_dashboard_local_update_managed_externally", lambda: True)
        monkeypatch.setattr(
            _cfg_mod,
            "detect_install_method",
            lambda *a, **k: pytest.fail(
                "managed runtime update check should not probe install method"
            ),
        )

        body = self.client.get("/api/hermes/update/check").json()
        assert body["install_method"] == "managed-runtime"
        assert body["can_apply"] is False
        assert body["update_available"] is False
        assert body["behind"] is None
        assert "managed outside this dashboard" in body["message"]
        # No runnable command exists; clients render update_command verbatim
        # as a copyable shell line, so prose here is a fake command.
        assert body["update_command"] == ""

        refused = self.client.post("/api/hermes/update").json()
        assert refused["ok"] is False
        assert refused["error"] == "dashboard_update_managed_externally"
        assert refused["update_command"] == ""

    def test_launcher_named_install_state_offers_no_update(self, monkeypatch, tmp_path):
        """Its update is refused at admission, so the status offers no Update button either."""
        monkeypatch.setattr(_cfg_mod, "detect_install_method", lambda *a, **k: "git")
        monkeypatch.setattr("hermes_cli.source_check.check_for_updates", lambda **kw: {"behind": 5, "commits": []})
        monkeypatch.setenv("HERMES_INSTALL_STATE_DIR", str(tmp_path / "named"))

        body = self.client.get("/api/hermes/update/check").json()
        assert body["can_apply"] is False
        assert body["update_available"] is False
        assert body["update_command"] == ""
        assert "HERMES_INSTALL_STATE_DIR" in body["message"]

        refused = self.client.post("/api/hermes/update").json()
        assert refused["ok"] is False
        assert "HERMES_INSTALL_STATE_DIR" in refused["message"]


class TestDebugShareEndpoint:
    """POST /api/ops/debug-share is the System page's ``hermes debug share --nous``: the redacted
    report + full logs go privately to Nous storage (never the public paste) and the response
    carries the staff-only view URL / reference id the user hands to support."""

    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home, monkeypatch):
        self.client, self.header = _client()
        from hermes_constants import get_hermes_home

        self.root = get_hermes_home()
        self._write_logs(self.root, "default")
        import hermes_cli.debug as dbg

        # A public-paste call is the bug this class pins: record it instead of reaching paste.rs.
        self.pastes = []
        monkeypatch.setattr(dbg, "upload_to_pastebin",
                            lambda c, expiry_days=1: self.pastes.append(c) or "https://paste.rs/x")
        monkeypatch.setattr(dbg, "_schedule_auto_delete", lambda *a, **k: None)
        monkeypatch.setattr(dbg, "_best_effort_sweep_expired_pastes", lambda: None)
        from hermes_cli import dump

        self.real_run_dump = dump.run_dump
        monkeypatch.setattr(dump, "run_dump", lambda a: None)
        self.nous = []

        def fake_share(data):
            self.nous.append(data)
            return {"id": "diag-123", "viewUrl": "https://portal.example/diag/diag-123",
                    "expiresAt": "2026-12-25T00:00:00Z", "uploadUrl": "https://s3.example/put"}

        monkeypatch.setattr("hermes_cli.diagnostics_upload.share_to_nous", fake_share)

    @staticmethod
    def _write_logs(home, marker):
        logs = home / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "agent.log").write_text(f"agent line {marker}\n")
        (logs / "errors.log").write_text(f"err line {marker}\n")
        (logs / "gateway.log").write_text(f"gw line {marker}\n")

    def _envelope(self):
        import gzip
        import json as _json

        assert len(self.nous) == 1
        return _json.loads(gzip.decompress(self.nous[0]))

    def test_uploads_full_logs_to_nous_never_the_public_paste(self):
        r = self.client.post("/api/ops/debug-share", json={"nous_consent": True})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["destination"] == "nous"
        assert body["view_url"] == "https://portal.example/diag/diag-123"
        assert body["upload_id"] == "diag-123"
        assert body["expires_at"] == "2026-12-25T00:00:00Z"
        assert self.pastes == []
        envelope = self._envelope()
        assert envelope["format"] == "hermes-debug-share/1"
        assert envelope["redacted"] is True
        assert "agent line default" in envelope["files"]["agent.log"]

    def test_client_cannot_turn_redaction_off(self):
        r = self.client.post("/api/ops/debug-share",
                             json={"nous_consent": True, "redact": False})
        assert r.status_code == 200
        assert r.json()["redacted"] is True
        assert self._envelope()["redacted"] is True

    @pytest.mark.parametrize("body", [None, {}, {"consent": True}, {"nous_consent": False}])
    def test_without_nous_consent_nothing_is_uploaded(self, body):
        """An empty POST uploads nothing (#94876), and a legacy ``consent: true`` agreed to the
        old public summary, not to sending full logs to Nous."""
        r = (self.client.post("/api/ops/debug-share") if body is None
             else self.client.post("/api/ops/debug-share", json=body))
        assert r.status_code == 400
        assert self.nous == [] and self.pastes == []

    def test_scoped_profile_sends_its_own_logs(self):
        work = self.root / "profiles" / "work"
        work.mkdir(parents=True, exist_ok=True)
        (work / "config.yaml").write_text("{}\n")
        self._write_logs(work, "work")
        r = self.client.post("/api/ops/debug-share?profile=work", json={"nous_consent": True})
        assert r.status_code == 200, r.text
        agent_log = self._envelope()["files"]["agent.log"]
        assert "agent line work" in agent_log and "agent line default" not in agent_log

    def test_scoped_profile_dump_reports_its_own_keys(self, monkeypatch):
        """The dump inside the bundle reads the shared profile's secrets, not the launch process
        env: default exports only OPENAI, work holds only ANTHROPIC in its .env."""
        import re

        monkeypatch.setattr("hermes_cli.dump.run_dump", self.real_run_dump)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-launch-default-0123456789")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        work = self.root / "profiles" / "work"
        work.mkdir(parents=True, exist_ok=True)
        (work / "config.yaml").write_text("{}\n")
        (work / ".env").write_text("ANTHROPIC_API_KEY=sk-ant-work-0123456789\n")
        r = self.client.post("/api/ops/debug-share?profile=work", json={"nous_consent": True})
        assert r.status_code == 200, r.text
        report = self._envelope()["files"]["report"]
        assert re.search(r"^\s+anthropic\s+set\b", report, re.MULTILINE), report
        assert re.search(r"^\s+openai\s+not set\b", report, re.MULTILINE), report

    def test_upload_failure_returns_502(self, monkeypatch):
        def down(_data):
            raise OSError("connection refused")

        monkeypatch.setattr("hermes_cli.diagnostics_upload.share_to_nous", down)
        r = self.client.post("/api/ops/debug-share", json={"nous_consent": True})
        assert r.status_code == 502
        assert self.pastes == []

    def test_response_without_reference_is_a_failure(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.diagnostics_upload.share_to_nous",
                            lambda _data: {"uploadUrl": "https://s3.example/put"})
        r = self.client.post("/api/ops/debug-share", json={"nous_consent": True})
        assert r.status_code == 502


class TestToolsConfigEndpoints:
    """Provider selection, API-key save, and post-setup spawn for toolsets —
    the dashboard surface that replicates the `hermes tools` configurator."""

    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, self.header = _client()


    def test_save_env_writes_key_and_validates_allowlist(self, monkeypatch):
        from hermes_cli.config import get_env_value

        cfg = self.client.get("/api/tools/toolsets/web/config").json()
        # Find a real env-var key from the visible provider matrix.
        key = None
        for prov in cfg["providers"]:
            for e in prov.get("env_vars", []):
                key = e["key"]
                break
            if key:
                break
        if not key:
            pytest.skip("no env-var-bearing web provider in this build")

        # The real save publishes the key into os.environ, and a non-credential key
        # (FIRECRAWL_API_URL) is not blanked per test. Record an undo first: delenv of an
        # absent key records none, so the value would outlive this test.
        monkeypatch.setenv(key, "unset")
        monkeypatch.delenv(key)
        r = self.client.put(
            "/api/tools/toolsets/web/env", json={"env": {key: "test-secret-123"}}
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert key in body["saved"]
        assert body["is_set"][key] is True
        # CLI-config parity: the key landed in the .env store the CLI reads.
        assert get_env_value(key) == "test-secret-123"


    def test_post_setup_unknown_toolset_400(self):
        r = self.client.post(
            "/api/tools/toolsets/not_a_toolset/post-setup",
            json={"key": "agent_browser"},
        )
        assert r.status_code == 400


# ---------------------------------------------------------------------------
# _spawn_hermes_action env scrubbing (#52470)
# ---------------------------------------------------------------------------

def test_spawn_hermes_action_scrubs_gateway_loop_guard_env(monkeypatch, tmp_path):
    """The dashboard runs inside the gateway, so os.environ has
    _HERMES_GATEWAY=1. Spawned actions (e.g. `gateway restart`) must NOT inherit
    it, or the in-process restart-loop guard rejects the restart and it silently
    fails (#52470).
    """
    import hermes_cli.web_server as ws

    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "default-action-provider-key")
    monkeypatch.setattr(_web_server_gateway, "_ACTION_LOG_DIR", tmp_path)
    # Isolate the module-global proc registry: _spawn_hermes_action stores
    # _FakeProc (no poll()) in _ACTION_PROCS, and later tests' lifespan
    # shutdown (_terminate_desktop_managed_gateway) would trip over it.
    monkeypatch.setattr(_web_server_gateway, "_ACTION_PROCS", {})

    captured = {}

    class _FakeProc:
        pid = 1234

        def wait(self, timeout=None):  # the spawn helper hands the child to a reaper thread
            return 0

    def _fake_popen(cmd, **kwargs):
        captured["env"] = kwargs.get("env")
        return _FakeProc()

    monkeypatch.setattr(ws.subprocess, "Popen", _fake_popen)

    _web_server_gateway._spawn_hermes_action(["gateway", "restart"], "gateway-restart")

    assert "_HERMES_GATEWAY" not in captured["env"]
    assert captured["env"]["HERMES_NONINTERACTIVE"] == "1"
    # Default-profile actions preserve the historical process environment.
    assert captured["env"]["OPENAI_API_KEY"] == "default-action-provider-key"


# ---------------------------------------------------------------------------
# _spawn_hermes_action breakaway fallback (#139592)
# ---------------------------------------------------------------------------

@pytest.mark.platforms("windows")
def test_spawn_hermes_action_retries_without_breakaway_when_job_denies(monkeypatch, tmp_path):
    """A parent job object that forbids breakaway (an Electron/Tauri-launched dashboard, some
    Windows Terminal configs) refuses CREATE_BREAKAWAY_FROM_JOB with access-denied. The action
    must still spawn — retried without the flag — and the refusal must land in the action log,
    which otherwise shows a bare started-header and no reason (#139592).
    """
    import hermes_cli.web_server as ws
    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(_web_server_gateway, "_ACTION_LOG_DIR", tmp_path)
    monkeypatch.setattr(_web_server_gateway, "_ACTION_PROCS", {})

    denied = PermissionError("breakaway denied")
    denied.winerror = 5
    flags_seen = []

    class _FakeProc:
        pid = 4321

        def wait(self, timeout=None):  # the spawn helper hands the child to a reaper thread
            return 0

    def _fake_popen(cmd, **kwargs):
        flags_seen.append(kwargs.get("creationflags"))
        if len(flags_seen) == 1:
            raise denied
        return _FakeProc()

    monkeypatch.setattr(ws.subprocess, "Popen", _fake_popen)

    proc = _web_server_gateway._spawn_hermes_action(["gateway", "restart"], "gateway-restart")

    assert proc.pid == 4321
    assert flags_seen == [
        _subprocess_compat.windows_detach_flags(),
        _subprocess_compat.windows_detach_flags_without_breakaway(),
    ]
    log = (tmp_path / _web_server_gateway._ACTION_LOG_FILES["gateway-restart"]).read_text()
    assert "retrying without CREATE_BREAKAWAY_FROM_JOB" in log


def test_spawn_hermes_action_records_a_failed_spawn_and_reraises(monkeypatch, tmp_path):
    """A spawn that never happened leaves the reason in the action log (previously a bare
    started-header) and still raises to the endpoint (#139592)."""
    import hermes_cli.web_server as ws

    monkeypatch.setattr(_web_server_gateway, "_ACTION_LOG_DIR", tmp_path)
    monkeypatch.setattr(_web_server_gateway, "_ACTION_PROCS", {})

    def _fake_popen(cmd, **kwargs):
        raise FileNotFoundError("runtime command missing")

    monkeypatch.setattr(ws.subprocess, "Popen", _fake_popen)

    with pytest.raises(FileNotFoundError):
        _web_server_gateway._spawn_hermes_action(["gateway", "restart"], "gateway-restart")

    log = (tmp_path / _web_server_gateway._ACTION_LOG_FILES["gateway-restart"]).read_text()
    assert "spawn failed" in log


def test_named_profile_action_isolates_parent_env_and_loads_target_env(monkeypatch, tmp_path):
    """A dashboard action for a named profile must not borrow the dashboard profile's
    platform/provider environment, while the target profile's own dotenv still loads in the child."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    from hermes_cli import env_loader
    import hermes_cli.web_server as ws

    user_home = tmp_path / "user"
    default_home = user_home / ".hermes"
    target_home = default_home / "profiles" / "verifier"
    target_home.mkdir(parents=True)

    (default_home / ".env").write_text(
        "\n".join([
            "DISCORD_BOT_TOKEN=default-discord",
            "API_SERVER_ENABLED=true",
            "API_SERVER_KEY=default-api-server",
            "BLUEBUBBLES_SERVER_URL=http://127.0.0.1:1234",
            "BLUEBUBBLES_PASSWORD=default-bluebubbles",
            "NTFY_TOPIC=default-topic",
            "NTFY_TOKEN=default-ntfy",
            "OPENAI_API_KEY=default-openai",
            "ZAI_API_KEY=default-zai",
            # Locally named routing credentials must be isolated too, even without a secret suffix.
            "A2A_AUTH_MINI=default-a2a-auth",
        ]) + "\n",
        encoding="utf-8",
    )
    (target_home / ".env").write_text(
        "\n".join(["A2A_PORT=9917", "OPENAI_API_KEY=target-openai", "TARGET_ONLY_TOKEN=target-only"]) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", lambda: user_home)
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    for key, value in {
        "DISCORD_BOT_TOKEN": "default-discord",
        "API_SERVER_ENABLED": "true",
        "API_SERVER_KEY": "default-api-server",
        "BLUEBUBBLES_SERVER_URL": "http://127.0.0.1:1234",
        "BLUEBUBBLES_PASSWORD": "default-bluebubbles",
        "NTFY_TOPIC": "default-topic",
        "NTFY_TOKEN": "default-ntfy",
        "OPENAI_API_KEY": "default-openai",
        "ZAI_API_KEY": "default-zai",
        "A2A_AUTH_MINI": "default-a2a-auth",
        "EXTERNAL_PROFILE_AUTH": "default-secret-source-auth",
        "HERMES_ACP_AUTH_METHOD": "default-acp",
        "PROFILE_ENV_TEST_BENIGN": "keep-me",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(_web_server_gateway, "_ACTION_LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(_web_server_gateway, "_ACTION_PROCS", {})
    monkeypatch.setattr(
        env_loader,
        "get_secret_source_values",
        lambda home: (
            {"EXTERNAL_PROFILE_AUTH": "default-secret-source-auth"}
            if Path(home).resolve() == default_home.resolve() else {}
        ),
    )

    captured = {}
    real_popen = subprocess.Popen

    class _FakeProc:
        pid = 4321

        def wait(self, timeout=None):  # the spawn helper hands the child to a reaper thread
            return 0

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return _FakeProc()

    monkeypatch.setattr(ws.subprocess, "Popen", _fake_popen)
    _web_server_gateway._spawn_hermes_action(["-p", "verifier", "gateway", "restart"], "gateway-restart")

    child_env = captured["env"]
    assert captured["cmd"][-4:] == ["-p", "verifier", "gateway", "restart"]
    assert child_env["HERMES_HOME"] == str(target_home)
    assert child_env["HERMES_NONINTERACTIVE"] == "1"
    assert child_env["PROFILE_ENV_TEST_BENIGN"] == "keep-me"
    for leaked_key in (
        "DISCORD_BOT_TOKEN", "API_SERVER_ENABLED", "API_SERVER_KEY", "BLUEBUBBLES_SERVER_URL",
        "BLUEBUBBLES_PASSWORD", "NTFY_TOPIC", "NTFY_TOKEN", "OPENAI_API_KEY", "ZAI_API_KEY",
        "A2A_AUTH_MINI", "EXTERNAL_PROFILE_AUTH", "HERMES_ACP_AUTH_METHOD",
    ):
        assert leaked_key not in child_env, leaked_key

    # Exercise the real dotenv loader in a fresh interpreter with precisely the environment handed
    # to the named child: the target profile's own values must load without reviving any
    # default-profile value.
    monkeypatch.setattr(ws.subprocess, "Popen", real_popen)
    probe = subprocess.run(
        [
            sys.executable, "-c",
            "import json, os; "
            "from hermes_cli.env_loader import load_hermes_dotenv; "
            "load_hermes_dotenv(hermes_home=os.environ['HERMES_HOME']); "
            "keys=['A2A_PORT','OPENAI_API_KEY','TARGET_ONLY_TOKEN','DISCORD_BOT_TOKEN',"
            "'API_SERVER_ENABLED','API_SERVER_KEY','BLUEBUBBLES_SERVER_URL','BLUEBUBBLES_PASSWORD',"
            "'NTFY_TOPIC','NTFY_TOKEN','ZAI_API_KEY','A2A_AUTH_MINI','EXTERNAL_PROFILE_AUTH']; "
            "print(json.dumps({key: os.environ.get(key) for key in keys}))",
        ],
        cwd=Path(ws.PROJECT_ROOT), env=child_env, check=True, capture_output=True, text=True,
    )
    loaded = json.loads(probe.stdout.strip().splitlines()[-1])
    assert loaded == {
        "A2A_PORT": "9917",
        "OPENAI_API_KEY": "target-openai",
        "TARGET_ONLY_TOKEN": "target-only",
        "DISCORD_BOT_TOKEN": None,
        "API_SERVER_ENABLED": None,
        "API_SERVER_KEY": None,
        "BLUEBUBBLES_SERVER_URL": None,
        "BLUEBUBBLES_PASSWORD": None,
        "NTFY_TOPIC": None,
        "NTFY_TOKEN": None,
        "ZAI_API_KEY": None,
        "A2A_AUTH_MINI": None,
        "EXTERNAL_PROFILE_AUTH": None,
    }


# ---------------------------------------------------------------------------
# Desktop lifespan reaps orphan gateways at serve startup (#77276)
# ---------------------------------------------------------------------------


def test_desktop_lifespan_terminates_managed_gateway_restart(monkeypatch):
    """A Desktop-owned gateway child must not survive its serve backend."""
    import hermes_cli.web_server as ws

    calls = []

    class _FakeRunningProc:
        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", "desktop-spawn-token")
    monkeypatch.setattr(ws, "_warm_gateway_module", lambda: None)
    monkeypatch.setattr(ws, "_start_desktop_cron_ticker", lambda *_args: None)
    monkeypatch.setitem(_web_server_gateway._ACTION_PROCS, "gateway-restart", _FakeRunningProc())

    client, _header = _client()
    with client:
        pass

    assert calls == ["terminate"]


def test_desktop_lifespan_reaps_orphans_with_a_startup_grace(monkeypatch):
    """The boot sweep must pass the startup grace, not reap a just-launching gateway (#122533).

    Asserting only "the reaper ran" would not catch a revert to the bare
    ``_reap_unsupervised_gateway_orphans()`` call, which is exactly the regression.
    """
    import hermes_cli.web_server as ws
    from hermes_cli.dashboard_procs import _REAP_MIN_AGE_SECONDS

    seen = {}

    def _fake_reap(extra_exclude=None, *, min_age_s=0.0):
        seen["min_age_s"] = min_age_s
        return False

    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", "desktop-spawn-token")
    monkeypatch.setattr(ws, "_warm_gateway_module", lambda: None)
    monkeypatch.setattr(ws, "_start_desktop_cron_ticker", lambda *_args: None)
    monkeypatch.setattr("hermes_cli.gateway._reap_unsupervised_gateway_orphans", _fake_reap)

    client, _header = _client()
    with client:
        pass

    assert seen["min_age_s"] == _REAP_MIN_AGE_SECONDS


class TestSkillHubUpdatesEndpoint:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home):
        self.client, _ = _client()

    def test_lists_only_skills_with_an_upstream_update(self, monkeypatch):
        rows = [
            {"name": "gif-search", "identifier": "official/gifs/gif-search", "source": "official",
             "status": "update_available", "bundle": object()},
            {"name": "ascii-art", "identifier": "official/creative/ascii-art", "source": "official",
             "status": "up_to_date"},
            {"name": "gone", "identifier": "x/gone", "source": "github", "status": "orphaned"},
        ]
        monkeypatch.setattr("tools.skills_hub_install.check_for_skill_updates", lambda **_: rows)
        r = self.client.get("/api/skills/hub/updates")
        assert r.status_code == 200
        assert r.json() == {"updates": [
            {"name": "gif-search", "identifier": "official/gifs/gif-search", "source": "official"}]}


class TestSkillHubUpdateEndpoint:
    @pytest.fixture(autouse=True)
    def _setup(self, _isolate_hermes_home, monkeypatch):
        import hermes_cli.web_server_gateway as gw

        self.client, _ = _client()
        self.calls = []

        class _Proc:
            pid = 4242

        def fake_spawn(argv, name):
            self.calls.append((list(argv), name))
            return _Proc()

        monkeypatch.setattr(gw, "_spawn_hermes_action", fake_spawn)

    def test_named_update_targets_one_skill(self):
        r = self.client.post("/api/skills/hub/update-one", json={"name": "anatomy"})
        assert r.status_code == 200
        argv, name = self.calls[-1]
        assert argv[-4:] == ["skills", "update", "--", "anatomy"]
        assert name == r.json()["name"] and name.startswith("skills-update-anatomy-")

    @pytest.mark.parametrize("valid", ["数据分析", "café", "a b", "a..b"])
    def test_hub_supported_unicode_and_spaced_names_succeed(self, valid):
        r = self.client.post("/api/skills/hub/update-one", json={"name": valid})
        assert r.status_code == 200
        argv, _ = self.calls[-1]
        assert argv[-4:] == ["skills", "update", "--", valid]

    def test_the_bulk_route_updates_everything(self):
        r = self.client.post("/api/skills/hub/update", json={})
        assert r.status_code == 200
        argv, name = self.calls[-1]
        assert argv[-2:] == ["skills", "update"]
        assert name == "skills-update"

    @pytest.mark.parametrize("bad", ["--force", "-f", "   ", "", "../bad", "a/b", "a:b", "--profile=researcher", "a\nb"])
    def test_invalid_name_is_rejected_without_spawning(self, bad):
        r = self.client.post("/api/skills/hub/update-one", json={"name": bad})
        assert r.status_code == 400
        assert self.calls == []


def test_skill_rows_carry_the_recorded_hub_name(_isolate_hermes_home):
    """Update and uninstall know a hub install by its folder, which its SKILL.md may not declare."""
    import json

    from hermes_constants import get_hermes_home

    skills = get_hermes_home() / "skills"
    folders = {"field-notes": "Field Notes", "one/notes": "Journal", "two/diary": "Journal", "mine": "own-skill"}
    for folder, declared in folders.items():
        (skills / folder).mkdir(parents=True)
        (skills / folder / "SKILL.md").write_text(f"---\nname: {declared}\ndescription: d\n---\n\n{folder}\n")
    installed = {path.rsplit("/", 1)[-1]: {"install_path": path} for path in ("field-notes", "one/notes", "two/diary")}
    (skills / ".hub").mkdir()
    (skills / ".hub" / "lock.json").write_text(json.dumps(
        {"version": 1, "installed": {**installed, "gone": {"install_path": "gone"}, "bad": {"install_path": "../bad"}}}))

    rows = {row["path"]: row for row in _client()[0].get("/api/skills").json()}
    recorded = {folder: rows[str(skills / folder)]["hub_name"] for folder in folders}
    assert recorded == {"field-notes": "field-notes", "one/notes": "notes", "two/diary": "diary", "mine": None}
    assert rows[str(skills / "two/diary")]["provenance"] == "hub"
