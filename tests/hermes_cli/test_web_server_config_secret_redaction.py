"""GET /api/config must never expose expanded env secrets or literal credentials, and
``PUT /api/config`` must not persist the display masks GET emits.

The dashboard reads the user's saved config to seed its Settings forms. Returning
``load_config()`` handed the client every ``${VAR}`` reference already resolved against the
environment, plus literal credentials stored in ``config.yaml``. The endpoint now serves the
unexpanded config (with every load invariant intact) and masks literal secrets, while keeping
``${VAR}`` / ``${env:VAR}`` indirection verbatim.
"""

import pytest


class TestConfigSecretRedaction:
    @pytest.fixture(autouse=True)
    def _home(self, _isolate_hermes_home):
        pass

    @pytest.fixture
    def client(self):
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")
        from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

        client = TestClient(app)
        client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
        return client

    def _seed(self):
        from hermes_cli.config import save_config

        save_config({
            "agent": {"max_turns": 42},
            "display": {"skin": "mono"},
            "voice": {"record_key": "ctrl+b"},
            "webhooks": {
                "secret": "${WEBHOOK_GLOBAL_SECRET}",
                "routes": {
                    "literal": {"secret": "raw-hmac-literal-value"},
                    "partial": {"secret": "prefix-${PARTIAL_REF}-suffix"},
                    "reference": {"secret": "${ROUTE_HMAC_SECRET}"},
                },
            },
            "mcp_servers": {
                "docs": {
                    "headers": {
                        "Authorization": "Bearer ${MCP_TOKEN}",
                        "X-Api-Key": "literal-mcp-api-key",
                    },
                    "env": {
                        "GITHUB_TOKEN": "literal-github-token",
                        "NUMERIC_TOKEN": 123456,
                        "PATH": "/usr/bin",
                    },
                }
            },
            "dashboard": {
                "basic_auth": {
                    "password": "dash-password",
                    "password_hash": "dash-password-hash",
                    "secret": "dash-session-secret",
                }
            },
            "hooks": {
                "outbound": [
                    {"name": "first", "secret": "hook-secret-one"},
                    {"name": "second", "secret": "${HOOK_REF}"},
                ]
            },
            "providers": {
                "proxy": {
                    "base_url": "https://proxy.test/v1",
                    "extra_headers": {
                        "Authorization": "Bearer provider-literal",
                        "Content-Type": "application/json",
                        "X-Api-Key": "provider-header-key",
                    },
                }
            },
            "auxiliary": {"vision": {"api_key": "sk-literal-aux-key"}},
            "custom_providers": [
                {
                    "base_url": "https://example.test/v1",
                    "extra_headers": {"X-Api-Key": "custom-header-key"},
                    "name": "example",
                    "api_key": "${CUSTOM_KEY}",
                }
            ],
        })

    def test_preserves_env_refs_and_masks_literal_secrets(self, client, monkeypatch):
        for name in ("WEBHOOK_GLOBAL_SECRET", "ROUTE_HMAC_SECRET", "MCP_TOKEN", "CUSTOM_KEY",
                     "PARTIAL_REF", "HOOK_REF"):
            monkeypatch.setenv(name, f"expanded-{name.lower()}-value")
        self._seed()

        body = client.get("/api/config").json()

        # Indirection survives verbatim: no expanded env value reaches the client.
        assert body["webhooks"]["secret"] == "${WEBHOOK_GLOBAL_SECRET}"
        assert body["webhooks"]["routes"]["reference"]["secret"] == "${ROUTE_HMAC_SECRET}"
        assert body["custom_providers"][0]["api_key"] == "${CUSTOM_KEY}"
        assert body["hooks"]["outbound"][1]["secret"] == "${HOOK_REF}"
        assert body["mcp_servers"]["docs"]["headers"]["Authorization"] == "Bearer ${MCP_TOKEN}"

        # Literal credentials are masked, not echoed.
        assert body["webhooks"]["routes"]["literal"]["secret"] == "***"
        assert body["webhooks"]["routes"]["partial"]["secret"] == "***"  # substring ref is still a literal
        assert body["mcp_servers"]["docs"]["headers"]["X-Api-Key"] == "***"
        assert body["mcp_servers"]["docs"]["env"]["GITHUB_TOKEN"] == "***"
        assert body["mcp_servers"]["docs"]["env"]["NUMERIC_TOKEN"] == "***"  # YAML int secret
        assert body["auxiliary"]["vision"]["api_key"] == "***"
        assert body["dashboard"]["basic_auth"]["password"] == "***"
        assert body["dashboard"]["basic_auth"]["password_hash"] == "***"
        assert body["dashboard"]["basic_auth"]["secret"] == "***"
        assert body["hooks"]["outbound"][0]["secret"] == "***"
        assert body["providers"]["proxy"]["extra_headers"]["Authorization"] == "***"
        assert body["providers"]["proxy"]["extra_headers"]["X-Api-Key"] == "***"
        assert body["custom_providers"][0]["extra_headers"]["X-Api-Key"] == "***"

        # Non-secret fields and headers stay readable for the Settings forms.
        assert body["mcp_servers"]["docs"]["env"]["PATH"] == "/usr/bin"
        assert body["voice"]["record_key"] == "ctrl+b"  # hotkey, not a credential
        assert body["providers"]["proxy"]["extra_headers"]["Content-Type"] == "application/json"
        assert body["agent"]["max_turns"] == 42
        assert body["display"]["skin"] == "mono"
        assert "approvals" in body  # DEFAULT_CONFIG merged by load_config

        serialized = str(body)
        for leaked in ("expanded-webhook_global_secret-value", "raw-hmac-literal-value",
                       "literal-mcp-api-key", "literal-github-token", "sk-literal-aux-key",
                       "dash-password", "dash-session-secret", "hook-secret-one",
                       "provider-literal", "provider-header-key", "custom-header-key",
                       "expanded-partial_ref-value"):
            assert leaked not in serialized

    def test_defaults_can_be_omitted_without_leaking_secrets(self, client):
        self._seed()

        body = client.get("/api/config?include_defaults=false").json()

        assert body["agent"]["max_turns"] == 42
        assert "approvals" not in body  # no DEFAULT_CONFIG merge
        assert body["webhooks"]["routes"]["literal"]["secret"] == "***"
        assert body["mcp_servers"]["docs"]["env"]["GITHUB_TOKEN"] == "***"

    def test_partial_settings_save_still_round_trips_non_secret_fields(self, client):
        """Settings autosave PUTs only the changed fields; masking secrets must not block it."""
        self._seed()

        resp = client.put("/api/config", json={"config": {"display": {"skin": "ocean"}}})

        assert resp.status_code == 200
        from hermes_cli.config import load_config

        persisted = load_config()
        assert persisted["display"]["skin"] == "ocean"
        assert persisted["agent"]["max_turns"] == 42
        assert persisted["webhooks"]["routes"]["literal"]["secret"] == "raw-hmac-literal-value"

    def test_get_put_roundtrip_restores_masked_secrets(self, client):
        """A GET record PUT back unchanged (plus one edit) must keep every on-disk secret."""
        self._seed()

        record = client.get("/api/config").json()
        record["display"]["skin"] = "ocean"
        resp = client.put("/api/config", json={"config": record})

        assert resp.status_code == 200, resp.text
        from hermes_cli.config import read_raw_config

        raw = read_raw_config()
        assert raw["display"]["skin"] == "ocean"
        assert raw["webhooks"]["routes"]["literal"]["secret"] == "raw-hmac-literal-value"
        assert raw["webhooks"]["routes"]["partial"]["secret"] == "prefix-${PARTIAL_REF}-suffix"
        assert raw["webhooks"]["routes"]["reference"]["secret"] == "${ROUTE_HMAC_SECRET}"
        assert raw["mcp_servers"]["docs"]["headers"]["X-Api-Key"] == "literal-mcp-api-key"
        assert raw["mcp_servers"]["docs"]["env"]["GITHUB_TOKEN"] == "literal-github-token"
        assert raw["dashboard"]["basic_auth"]["password"] == "dash-password"
        assert raw["dashboard"]["basic_auth"]["password_hash"] == "dash-password-hash"
        assert raw["hooks"]["outbound"][0]["secret"] == "hook-secret-one"
        assert raw["providers"]["proxy"]["extra_headers"]["X-Api-Key"] == "provider-header-key"
        assert raw["custom_providers"][0]["extra_headers"]["X-Api-Key"] == "custom-header-key"

    def test_put_masked_secret_without_existing_value_is_dropped(self, client):
        """Importing an export into a profile that never had the secret must not store ``***``."""
        from hermes_cli.config import read_raw_config, save_config

        save_config({"agent": {"max_turns": 5}})

        resp = client.put("/api/config", json={"config": {
            "webhooks": {"routes": {"fresh": {"secret": "***"}}},
            "dashboard": {"basic_auth": {"password": "***", "password_hash": "***"}},
            "mcp_servers": {"fresh": {
                "headers": {"X-Api-Key": "***"},
                "env": {"GITHUB_TOKEN": "***"},
            }},
            "custom_providers": [{"name": "fresh", "api_key": "***"}],
        }})

        assert resp.status_code == 200, resp.text
        raw = read_raw_config()
        assert "***" not in str(raw)
        assert raw["agent"]["max_turns"] == 5
        assert "api_key" not in (raw.get("custom_providers") or [{}])[0]
        assert "secret" not in (raw.get("webhooks", {}).get("routes", {}).get("fresh") or {})

    def test_imported_provider_with_unmatched_identity_drops_mask(self, client):
        """A new named provider must not inherit the old index-0 provider's secret."""
        from hermes_cli.config import read_raw_config, save_config

        save_config({"custom_providers": [{
            "name": "existing",
            "base_url": "https://existing.example/v1",
            "api_key": "sk-real-provider-key",
        }]})

        resp = client.put("/api/config", json={"config": {
            "custom_providers": [{
                "name": "other",
                "base_url": "https://other.example/v1",
                "api_key": "***",
            }],
        }})

        assert resp.status_code == 200, resp.text
        raw = read_raw_config()
        imported = raw["custom_providers"][0]
        assert imported["name"] == "other"
        assert imported["base_url"] == "https://other.example/v1"
        assert "api_key" not in imported
        assert imported.get("api_key") != "sk-real-provider-key"
