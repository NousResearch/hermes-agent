"""GET /api/config must never expose expanded env secrets or literal credentials.

The dashboard reads the user's saved config to seed its Settings forms. Returning
``load_config()`` handed the client every ``${VAR}`` reference already resolved against the
environment, plus literal HMAC/MCP/API-key secrets stored in ``config.yaml``. The endpoint now
serves the unexpanded config merged over defaults and masks literal secrets, while keeping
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
            "webhooks": {
                "secret": "${WEBHOOK_GLOBAL_SECRET}",
                "routes": {
                    "literal": {"secret": "raw-hmac-literal-value"},
                    "reference": {"secret": "${ROUTE_HMAC_SECRET}"},
                },
            },
            "mcp_servers": {
                "docs": {
                    "headers": {
                        "Authorization": "Bearer ${MCP_TOKEN}",
                        "X-Api-Key": "literal-mcp-api-key",
                    },
                    "env": {"GITHUB_TOKEN": "literal-github-token", "PATH": "/usr/bin"},
                }
            },
            "auxiliary": {"vision": {"api_key": "sk-literal-aux-key"}},
            "custom_providers": [
                {"base_url": "https://example.test/v1", "name": "example", "api_key": "${CUSTOM_KEY}"}
            ],
        })

    def test_preserves_env_refs_and_masks_literal_secrets(self, client, monkeypatch):
        for name in ("WEBHOOK_GLOBAL_SECRET", "ROUTE_HMAC_SECRET", "MCP_TOKEN", "CUSTOM_KEY"):
            monkeypatch.setenv(name, f"expanded-{name.lower()}-value")
        self._seed()

        body = client.get("/api/config").json()

        # Indirection survives verbatim: no expanded env value reaches the client.
        assert body["webhooks"]["secret"] == "${WEBHOOK_GLOBAL_SECRET}"
        assert body["webhooks"]["routes"]["reference"]["secret"] == "${ROUTE_HMAC_SECRET}"
        assert body["custom_providers"][0]["api_key"] == "${CUSTOM_KEY}"

        # Literal credentials are masked, not echoed.
        assert body["webhooks"]["routes"]["literal"]["secret"] == "***"
        assert body["mcp_servers"]["docs"]["headers"]["X-Api-Key"] == "***"
        assert body["mcp_servers"]["docs"]["env"]["GITHUB_TOKEN"] == "***"
        assert body["auxiliary"]["vision"]["api_key"] == "***"
        # Non-secret MCP header/env values stay readable for the Settings forms.
        assert body["mcp_servers"]["docs"]["headers"]["Authorization"] == "Bearer ${MCP_TOKEN}"
        assert body["mcp_servers"]["docs"]["env"]["PATH"] == "/usr/bin"

        # Ordinary settings and merged defaults are untouched.
        assert body["agent"]["max_turns"] == 42
        assert body["display"]["skin"] == "mono"
        assert "approvals" in body

        serialized = str(body)
        for leaked in ("expanded-webhook_global_secret-value", "raw-hmac-literal-value",
                       "literal-mcp-api-key", "literal-github-token", "sk-literal-aux-key"):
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
