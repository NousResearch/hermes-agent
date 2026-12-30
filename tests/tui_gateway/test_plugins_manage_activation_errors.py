"""Typed RPC forwarding of ``backend_error`` / ``gateway_error`` and stale-cache suppression."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tui_gateway import methods_tools, server
from tui_gateway.contracts.tools_mcp_plugins import PluginsManageResult

_STALE_ACTIVATION = {
    "name": "demo",
    "key": "demo",
    "live_now": {},
    "deferred": {},
    "missing_dependencies": [],
}


@pytest.fixture(autouse=True)
def _isolate_activation_cache(monkeypatch):
    monkeypatch.setattr(methods_tools, "_plugin_activations", {})
    monkeypatch.setattr(methods_tools, "_ensure_plugin_activation_listener", lambda: None)


@pytest.mark.parametrize(
    ("extra", "expected_backend", "expected_gateway"),
    [
        (
            {"backend_error": "backend reload failed", "gateway_error": "gateway timeout"},
            "backend reload failed",
            "gateway timeout",
        ),
        ({"backend_error": "backend reload failed"}, "backend reload failed", None),
        ({"gateway_error": "gateway timeout"}, None, "gateway timeout"),
        ({}, None, None),
    ],
)
def test_plugins_update_forwards_activation_errors_and_validates_contract(
    extra, expected_backend, expected_gateway
):
    core_result = {
        "ok": True,
        "unchanged": False,
        "name": "demo",
        "sha": "a" * 40,
        "gateway_reloaded": False,
        "restart_required": True,
        "activation": None,
        **extra,
    }
    with patch("hermes_cli.plugins_cmd.dashboard_update_user_plugin", return_value=core_result):
        resp = server.handle_request(
            {"id": "1", "method": "plugins.manage", "params": {"action": "update", "name": "demo"}}
        )

    assert "result" in resp
    payload = resp["result"]
    if expected_backend is None:
        assert "backend_error" not in payload
    else:
        assert payload["backend_error"] == expected_backend
    if expected_gateway is None:
        assert "gateway_error" not in payload
    else:
        assert payload["gateway_error"] == expected_gateway

    parsed = PluginsManageResult.model_validate(payload)
    assert parsed.backend_error == expected_backend
    assert parsed.gateway_error == expected_gateway


def test_plugins_update_does_not_backfill_stale_activation_cache_on_backend_error(monkeypatch):
    monkeypatch.setitem(methods_tools._plugin_activations, "demo", dict(_STALE_ACTIVATION))
    core_result = {
        "ok": True,
        "unchanged": False,
        "name": "demo",
        "sha": "b" * 40,
        "gateway_reloaded": False,
        "restart_required": True,
        "activation": None,
        "backend_error": "import error in v2",
    }
    with patch("hermes_cli.plugins_cmd.dashboard_update_user_plugin", return_value=core_result):
        resp = server.handle_request(
            {"id": "1", "method": "plugins.manage", "params": {"action": "update", "name": "demo"}}
        )

    payload = resp["result"]
    assert payload["backend_error"] == "import error in v2"
    assert payload["activation"] is None
    parsed = PluginsManageResult.model_validate(payload)
    assert parsed.activation is None
    assert parsed.backend_error == "import error in v2"


def test_with_activation_still_backfills_cache_without_backend_error(monkeypatch):
    monkeypatch.setitem(methods_tools._plugin_activations, "demo", dict(_STALE_ACTIVATION))
    out = methods_tools._with_activation({"ok": True, "name": "demo", "activation": None}, "demo")
    assert out["activation"] == _STALE_ACTIVATION


@pytest.mark.parametrize(
    ("extra", "expected_backend", "expected_gateway"),
    [
        (
            {"backend_error": "backend failed", "gateway_error": "gateway failed"},
            "backend failed",
            "gateway failed",
        ),
        ({"backend_error": "backend failed"}, "backend failed", None),
        ({"gateway_error": "gateway failed"}, None, "gateway failed"),
        ({}, None, None),
    ],
)
def test_plugins_toggle_enable_forwards_activation_errors_and_validates_contract(
    monkeypatch, extra, expected_backend, expected_gateway
):
    monkeypatch.setitem(methods_tools._plugin_activations, "demo", dict(_STALE_ACTIVATION))
    core_result = {
        "ok": True,
        "unchanged": False,
        "name": "demo",
        "gateway_reloaded": False,
        "restart_required": True,
        "activation": None,
        **extra,
    }
    with (
        patch("hermes_cli.plugins_cmd.dashboard_set_agent_plugin_enabled", return_value=core_result),
        patch.object(methods_tools, "_plugin_rows", return_value=[]),
    ):
        resp = server.handle_request(
            {
                "id": "1",
                "method": "plugins.manage",
                "params": {"action": "toggle", "key": "demo", "enable": True},
            }
        )

    assert "result" in resp
    payload = resp["result"]
    if expected_backend is None:
        assert "backend_error" not in payload
    else:
        assert payload["backend_error"] == expected_backend
        assert payload["activation"] is None
    if expected_gateway is None:
        assert "gateway_error" not in payload
    else:
        assert payload["gateway_error"] == expected_gateway

    parsed = PluginsManageResult.model_validate(payload)
    assert parsed.backend_error == expected_backend
    assert parsed.gateway_error == expected_gateway
