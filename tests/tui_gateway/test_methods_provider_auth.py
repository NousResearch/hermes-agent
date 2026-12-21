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


def test_provider_auth_rpc_error_paths():
    status_handler = gw_server._methods["provider.auth.status"]
    refresh_handler = gw_server._methods["provider.auth.refresh"]
    with patch.object(gw_server, "_ensure_monitor_started"):
        missing = refresh_handler("req-2", {})
        assert missing["error"]["code"] == 4002
        with patch("hermes_cli.provider_auth_monitor.snapshot_provider_auth_health", side_effect=RuntimeError("boom")):
            status_err = status_handler("req-3", {})
        assert status_err["error"]["code"] == 5410
        with patch("hermes_cli.provider_auth_monitor.report_provider_auth_restored", side_effect=RuntimeError("boom")):
            refresh_err = refresh_handler("req-4", {"provider": "openai-codex"})
        assert refresh_err["error"]["code"] == 5410


def test_deliver_provider_auth_event_scopes_peers_and_launch_home(tmp_path: Path):
    launch_home = tmp_path / "launch"
    other_home = tmp_path / "work"
    launch_home.mkdir()
    other_home.mkdir()

    peer_other = SimpleNamespace(host_scoped=False, skin_home=str(other_home), write=MagicMock())
    peer_launch_bound = SimpleNamespace(host_scoped=False, skin_home=str(launch_home), write=MagicMock())
    peer_unbound = SimpleNamespace(host_scoped=False, skin_home=None, write=MagicMock())
    peer_host = SimpleNamespace(host_scoped=True, skin_home=None, write=MagicMock())

    health = make_health("openai-codex", AuthHealthStatus.STALE, detail="expired")
    deliver = gw_server.__dict__["_deliver_provider_auth_event"]

    with patch("hermes_constants.get_process_hermes_home", return_value=launch_home), \
         patch.dict(gw_server.__dict__, {"_live_transports": [peer_other, peer_launch_bound, peer_unbound, peer_host]}):
        deliver(health, other_home)
        assert peer_other.write.call_count == 1
        assert peer_host.write.call_count == 1
        assert peer_launch_bound.write.call_count == 0
        assert peer_unbound.write.call_count == 0

        deliver(health, launch_home)
        assert peer_other.write.call_count == 1
        assert peer_host.write.call_count == 2
        assert peer_launch_bound.write.call_count == 1
        assert peer_unbound.write.call_count == 1


def test_hot_swap_refreshes_session_authority_tuple_cache_entries(tmp_path: Path):
    """Issue 1 & 2: shared runner._agent_cache refreshes ONLY sessions owned by the matching authority profile."""
    import threading
    from gateway.session_authority import SessionAuthority
    from tui_gateway.methods_provider_auth import register_session_authority

    home_a = tmp_path / "profiles" / "profile-a"
    home_b = tmp_path / "profiles" / "profile-b"
    home_a.mkdir(parents=True)
    home_b.mkdir(parents=True)

    # Production AIAgents carry NO _hermes_home attribute; ownership must resolve via authority.profile_id + sessions.
    agent_a = SimpleNamespace(
        provider="openai-codex",
        _try_refresh_codex_client_credentials=MagicMock(return_value=True),
    )
    agent_b = SimpleNamespace(
        provider="openai-codex",
        _try_refresh_codex_client_credentials=MagicMock(return_value=True),
    )
    shared_runner = SimpleNamespace(
        _agent_cache_lock=threading.Lock(),
        _agent_cache={
            "sid-a": (agent_a, ("sig-a",), 3, "sid-a"),
            "sid-b": (agent_b, ("sig-b",), 1, "sid-b"),
        },
    )
    auth_a = object.__new__(SessionAuthority)
    auth_a.profile_id = "profile-a"
    auth_a.runner = shared_runner
    auth_a.sessions = {"sid-a": SimpleNamespace(route=None)}

    auth_b = object.__new__(SessionAuthority)
    auth_b.profile_id = "profile-b"
    auth_b.runner = shared_runner
    auth_b.sessions = {"sid-b": SimpleNamespace(route=None)}

    register_session_authority(auth_a)
    register_session_authority(auth_b)
    hot_swap = gw_server.__dict__["_hot_swap_live_sessions"]
    with patch("hermes_constants.profile_name_for_home", side_effect=lambda p: Path(p).name), \
         patch.dict(gw_server.__dict__, {"_sessions": {}}):
        assert hot_swap("openai-codex", owner_home=home_a) == 1

    agent_a._try_refresh_codex_client_credentials.assert_called_once_with(force=False)
    agent_b._try_refresh_codex_client_credentials.assert_not_called()
