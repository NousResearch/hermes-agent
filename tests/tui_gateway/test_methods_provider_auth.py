"""Tests for ``provider.auth.status`` and ``provider.auth.refresh`` gateway RPC handlers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from hermes_cli.provider_auth_health import AuthHealthStatus, make_health
from tui_gateway import methods_provider_auth


def test_hot_swap_live_sessions_handles_real_dict_records_and_matching_provider_only():
    codex_agent = SimpleNamespace(
        provider="openai-codex",
        _try_refresh_codex_client_credentials=MagicMock(return_value=True),
    )
    nous_agent = SimpleNamespace(
        provider="nous",
        _try_refresh_nous_client_credentials=MagicMock(return_value=True),
    )
    fake_sessions = {
        "s1": {"agent": codex_agent},
        "s2": {"agent": nous_agent},
    }
    with patch.dict(methods_provider_auth.__dict__, {"_sessions": fake_sessions}):
        swapped = methods_provider_auth._hot_swap_live_sessions("openai-codex")
    assert swapped == 1
    codex_agent._try_refresh_codex_client_credentials.assert_called_once_with(force=False)
    nous_agent._try_refresh_nous_client_credentials.assert_not_called()


def test_provider_auth_refresh_handler_returns_health():
    from tui_gateway import server as gw_server

    healthy = make_health("anthropic", AuthHealthStatus.HEALTHY)
    handler = gw_server._methods["provider.auth.refresh"]
    with patch.object(gw_server, "_ensure_monitor_started"), \
         patch("hermes_cli.provider_auth_monitor.report_provider_auth_restored", return_value=healthy) as restore:
        resp = handler("req-1", {"provider": "anthropic"})

    assert resp["result"]["health"]["status"] == "healthy"
    restore.assert_called_once_with("anthropic", newly_minted=False, profile=None)
