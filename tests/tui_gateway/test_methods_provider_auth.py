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
    restore.assert_called_once_with("anthropic")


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
    auth_a.profile_id = str(home_a)
    auth_a.runner = shared_runner
    auth_a.sessions = {"sid-a": SimpleNamespace(route=None)}

    auth_b = object.__new__(SessionAuthority)
    auth_b.profile_id = str(home_b)
    auth_b.runner = shared_runner
    auth_b.sessions = {"sid-b": SimpleNamespace(route=None)}

    register_session_authority(auth_a)
    register_session_authority(auth_b)
    hot_swap = gw_server.__dict__["_hot_swap_live_sessions"]
    with patch.dict(gw_server.__dict__, {"_sessions": {}}):
        assert hot_swap("openai-codex", owner_home=home_a) == 1

    agent_a._try_refresh_codex_client_credentials.assert_called_once_with(force=False)
    agent_b._try_refresh_codex_client_credentials.assert_not_called()


def _make_fake_jwt(sub: str, exp: int, *, chatgpt_account_id: str | None = None) -> str:
    import base64
    import json

    def _b64(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    claims: dict = {"sub": sub, "exp": exp}
    if chatgpt_account_id is not None:
        claims["https://api.openai.com/auth"] = {
            "chatgpt_account_id": chatgpt_account_id,
            "chatgpt_user_id": sub,
        }
    return f"{_b64({'alg': 'none'})}.{_b64(claims)}.sig"


def test_real_codex_and_nous_refreshers_adopt_same_account_and_refuse_cross_account(tmp_path: Path):
    """Greptile R5/R6: real Codex & Nous refreshers adopt same workspace/account and refuse swaps."""
    import threading
    import time
    from agent.client_lifecycle import ClientLifecycleMixin
    from gateway.session_provider_auth import refresh_single_agent_credentials

    future = int(time.time()) + 3600
    codex_old = _make_fake_jwt("user-A", future, chatgpt_account_id="ws-personal")
    codex_same_ws_new = _make_fake_jwt("user-A", future + 100, chatgpt_account_id="ws-personal")
    codex_other_ws = _make_fake_jwt("user-A", future + 100, chatgpt_account_id="ws-team")

    class _FakeAgent(ClientLifecycleMixin):
        def __init__(self, provider: str, api_mode: str, api_key: str):
            self.provider = provider
            self.api_mode = api_mode
            self.api_key = api_key
            self.base_url = "https://example.test/v1"
            self._credential_lock = threading.RLock()
            self._client_kwargs: dict = {}
            self.adopted: list[tuple[str, str]] = []

        def _adopt_openai_credentials(self, api_key: str, base_url: str, *, reason: str = "") -> bool:
            self.api_key = api_key
            self.base_url = base_url
            self.adopted.append((api_key, reason))
            return True

    # Codex: same user but DIFFERENT workspace (chatgpt_account_id) refuses swap;
    # Astra #3: two-read sequence (A then B) with force=False also refuses B; same workspace adopts.
    codex_agent = _FakeAgent("openai-codex", "codex_responses", codex_old)
    with patch(
        "hermes_cli.auth.resolve_codex_runtime_credentials",
        side_effect=[
            {"api_key": codex_old, "base_url": "https://example.test/v1"},
            {"api_key": codex_other_ws, "base_url": "https://example.test/v1"},
        ],
    ):
        assert refresh_single_agent_credentials(
            codex_agent, "openai-codex", "_try_refresh_codex_client_credentials", {"force": False}
        ) is False
    assert codex_agent.api_key == codex_old

    with patch(
        "hermes_cli.auth.resolve_codex_runtime_credentials",
        return_value={"api_key": codex_other_ws, "base_url": "https://example.test/v1"},
    ):
        assert refresh_single_agent_credentials(
            codex_agent, "openai-codex", "_try_refresh_codex_client_credentials", {"force": False}
        ) is False
    assert codex_agent.api_key == codex_old

    with patch(
        "hermes_cli.auth.resolve_codex_runtime_credentials",
        return_value={"api_key": codex_same_ws_new, "base_url": "https://example.test/v1"},
    ):
        assert refresh_single_agent_credentials(
            codex_agent, "openai-codex", "_try_refresh_codex_client_credentials", {"force": False}
        ) is True
    assert codex_agent.api_key == codex_same_ws_new

    # Nous: different account refuses because require_account is threaded; same account adopts.
    nous_old = _make_fake_jwt("nous-A", future)
    nous_same_new = _make_fake_jwt("nous-A", future + 100)
    nous_other = _make_fake_jwt("nous-B", future + 100)
    nous_agent = _FakeAgent("nous", "chat_completions", nous_old)

    with patch(
        "hermes_cli.auth.resolve_nous_runtime_credentials",
        return_value={"api_key": nous_other, "base_url": "https://example.test/v1"},
    ):
        assert refresh_single_agent_credentials(
            nous_agent, "nous", "_try_refresh_nous_client_credentials", {"force": False}
        ) is False
    assert nous_agent.api_key == nous_old

    with patch(
        "hermes_cli.auth.resolve_nous_runtime_credentials",
        return_value={"api_key": nous_same_new, "base_url": "https://example.test/v1"},
    ):
        assert refresh_single_agent_credentials(
            nous_agent, "nous", "_try_refresh_nous_client_credentials", {"force": False}
        ) is True
    assert nous_agent.api_key == nous_same_new

    # Launch-profile session (profile_home=None) must NOT be refreshed by a secondary profile's recovery.
    launch_home = tmp_path / "launch"
    secondary_home = tmp_path / "secondary"
    launch_home.mkdir()
    secondary_home.mkdir()
    launch_agent = SimpleNamespace(
        provider="anthropic",
        _try_refresh_anthropic_client_credentials=MagicMock(return_value=True),
    )
    hot_swap = gw_server.__dict__["_hot_swap_live_sessions"]
    with patch("hermes_constants.get_process_hermes_home", return_value=launch_home), \
         patch.dict(gw_server.__dict__, {"_sessions": {"s1": {"profile_home": None, "agent": launch_agent}}}):
        assert hot_swap("anthropic", owner_home=secondary_home) == 0
        assert hot_swap("anthropic", owner_home=launch_home) == 1
    launch_agent._try_refresh_anthropic_client_credentials.assert_called_once_with()

    # Greptile P1: opaque xAI OAuth forced refresh checks expected_access_token under _auth_store_lock.
    from contextlib import nullcontext
    import pytest
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_xai import resolve_xai_oauth_runtime_credentials

    with patch("hermes_cli.auth_xai._read_xai_oauth_tokens", side_effect=[
        {"tokens": {"access_token": "opaque-a", "refresh_token": "rt-a"}},
        {"tokens": {"access_token": "opaque-b", "refresh_token": "rt-b"}},
    ]), patch("hermes_cli.auth._auth_store_lock", return_value=nullcontext()):
        with pytest.raises(AuthError) as exc_info:
            resolve_xai_oauth_runtime_credentials(force_refresh=True, expected_access_token="opaque-a")
    assert exc_info.value.code == "account_changed"
