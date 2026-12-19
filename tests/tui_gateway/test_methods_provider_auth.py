"""Tests for ``provider.auth.status`` and ``provider.auth.refresh`` gateway RPC handlers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from hermes_cli.provider_auth_health import AuthHealthStatus, make_health
from tui_gateway import server as gw_server


def test_server_bound_hot_swap_handles_real_dict_records_signatures_and_home_scope(tmp_path: Path):
    home_a = tmp_path / "profile-a"
    home_b = tmp_path / "profile-b"
    home_a.mkdir()
    home_b.mkdir()

    codex_a = SimpleNamespace(
        provider="openai-codex",
        _try_refresh_codex_client_credentials=MagicMock(return_value=True),
    )
    codex_b = SimpleNamespace(
        provider="openai-codex",
        _try_refresh_codex_client_credentials=MagicMock(return_value=True),
    )
    anthropic_calls: list[str] = []

    def _anthropic_no_args() -> bool:
        anthropic_calls.append("ok")
        return True

    anthropic_a = SimpleNamespace(
        provider="anthropic",
        _try_refresh_anthropic_client_credentials=_anthropic_no_args,
    )
    fake_sessions = {
        "s1": {"agent": codex_a, "profile_home": str(home_a)},
        "s2": {"agent": codex_b, "profile_home": str(home_b)},
        "s3": {"agent": anthropic_a, "profile_home": str(home_a)},
    }
    hot_swap = gw_server.__dict__["_hot_swap_live_sessions"]
    with patch.dict(gw_server.__dict__, {"_sessions": fake_sessions}):
        assert hot_swap("openai-codex", owner_home=home_a) == 1
        assert hot_swap("anthropic", owner_home=home_a) == 1

    codex_a._try_refresh_codex_client_credentials.assert_called_once_with(force=False)
    codex_b._try_refresh_codex_client_credentials.assert_not_called()
    assert anthropic_calls == ["ok"]


def test_provider_auth_refresh_handler_returns_health():
    healthy = make_health("anthropic", AuthHealthStatus.HEALTHY)
    handler = gw_server._methods["provider.auth.refresh"]
    with patch.object(gw_server, "_ensure_monitor_started"), \
         patch("hermes_cli.provider_auth_monitor.report_provider_auth_restored", return_value=healthy) as restore:
        resp = handler("req-1", {"provider": "anthropic"})

    assert resp["result"]["health"]["status"] == "healthy"
    restore.assert_called_once_with("anthropic", newly_minted=False)
