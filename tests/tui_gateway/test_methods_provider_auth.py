"""Tests for ``provider.auth.status`` and ``provider.auth.refresh`` gateway RPC handlers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from hermes_cli.provider_auth_health import AuthHealthStatus, make_health
from tui_gateway import methods_provider_auth


def test_hot_swap_live_sessions_refreshes_matching_provider_only():
    codex_agent = SimpleNamespace(
        provider="openai-codex",
        _credentials_terminal=True,
        _refresh_managed_auth_if_needed=MagicMock(return_value=True),
    )
    anthropic_agent = SimpleNamespace(
        provider="anthropic",
        _credentials_terminal=True,
        _refresh_anthropic_credentials_if_needed=MagicMock(return_value=True),
    )
    fake_sessions = {
        "s1": SimpleNamespace(agent=codex_agent),
        "s2": SimpleNamespace(agent=anthropic_agent),
    }
    with patch.dict(methods_provider_auth.__dict__, {"_sessions": fake_sessions}):
        swapped = methods_provider_auth._hot_swap_live_sessions("openai-codex")
    assert swapped == 1
    codex_agent._refresh_managed_auth_if_needed.assert_called_once()
    assert codex_agent._credentials_terminal is False
    anthropic_agent._refresh_anthropic_credentials_if_needed.assert_not_called()
    assert anthropic_agent._credentials_terminal is True


def test_provider_auth_refresh_handler_returns_health_and_hot_swaps():
    from tui_gateway import server as gw_server

    healthy = make_health("anthropic", AuthHealthStatus.HEALTHY)
    handler = gw_server._methods["provider.auth.refresh"]
    with patch.object(gw_server, "_ensure_monitor_started"), \
         patch.object(gw_server, "_hot_swap_live_sessions") as hot_swap, \
         patch("hermes_cli.provider_auth_monitor.report_provider_auth_restored", return_value=healthy) as restore:
        resp = handler("req-1", {"provider": "anthropic"})

    assert resp["result"]["health"]["status"] == "healthy"
    restore.assert_called_once_with("anthropic", newly_minted=False, profile=None)
    hot_swap.assert_called_once_with("anthropic")
