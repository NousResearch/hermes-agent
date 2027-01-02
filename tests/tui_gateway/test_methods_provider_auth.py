"""Tests for ``provider.auth.*`` gateway RPCs, scoped peer delivery, and account-safe hot-swap."""

from __future__ import annotations

import base64
import json
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.provider_auth_health import AuthHealthStatus, make_health
from tui_gateway import server as gw_server


def _jwt(sub: str, exp: int, *, ws: str | None = None) -> str:
    b64 = lambda obj: base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")
    claims: dict = {"sub": sub, "exp": exp}
    if ws is not None:
        claims["https://api.openai.com/auth"] = {"chatgpt_account_id": ws, "chatgpt_user_id": sub}
    return f"{b64({'alg': 'none'})}.{b64(claims)}.sig"


def test_rpc_handlers_and_error_paths():
    healthy = make_health("anthropic", AuthHealthStatus.HEALTHY)
    status_fn, refresh_fn = gw_server._methods["provider.auth.status"], gw_server._methods["provider.auth.refresh"]
    with patch.object(gw_server, "_ensure_monitor_started"):
        with patch("hermes_cli.provider_auth_monitor.report_provider_auth_restored", return_value=healthy) as restore:
            assert refresh_fn("r1", {"provider": "anthropic"})["result"]["health"]["status"] == "healthy"
            restore.assert_called_once_with("anthropic")
        assert refresh_fn("r2", {})["error"]["code"] == 4002
        with patch("hermes_cli.provider_auth_monitor.snapshot_provider_auth_health", side_effect=RuntimeError("boom")):
            assert status_fn("r3", {})["error"]["code"] == 5410
        with patch("hermes_cli.provider_auth_monitor.report_provider_auth_restored", side_effect=RuntimeError("boom")):
            assert refresh_fn("r4", {"provider": "openai-codex"})["error"]["code"] == 5410


def test_scoped_peer_delivery_and_home_isolated_hot_swap(tmp_path: Path):
    from gateway.session_authority import SessionAuthority
    from tui_gateway.methods_provider_auth import register_session_authority

    launch_home, other_home = tmp_path / "launch", tmp_path / "work"
    launch_home.mkdir()
    other_home.mkdir()

    # 1. Peer delivery scopes skin_home vs launch_home vs host_scoped.
    p_other = SimpleNamespace(host_scoped=False, skin_home=str(other_home), write=MagicMock())
    p_launch = SimpleNamespace(host_scoped=False, skin_home=str(launch_home), write=MagicMock())
    p_unbound = SimpleNamespace(host_scoped=False, skin_home=None, write=MagicMock())
    p_host = SimpleNamespace(host_scoped=True, skin_home=None, write=MagicMock())
    deliver = gw_server.__dict__["_deliver_provider_auth_event"]
    health = make_health("openai-codex", AuthHealthStatus.STALE, detail="expired")
    with patch("hermes_constants.get_process_hermes_home", return_value=launch_home), \
         patch.dict(gw_server.__dict__, {"_live_transports": [p_other, p_launch, p_unbound, p_host]}):
        deliver(health, other_home)
        assert (p_other.write.call_count, p_host.write.call_count, p_launch.write.call_count, p_unbound.write.call_count) == (1, 1, 0, 0)
        deliver(health, launch_home)
        assert (p_other.write.call_count, p_host.write.call_count, p_launch.write.call_count, p_unbound.write.call_count) == (1, 2, 1, 1)

    # 2. Legacy sessions (including profile_home=None -> launch_home only) + SessionAuthority tuple cache.
    codex_a = SimpleNamespace(provider="openai-codex", _try_refresh_codex_client_credentials=MagicMock(return_value=True))
    codex_b = SimpleNamespace(provider="openai-codex", _try_refresh_codex_client_credentials=MagicMock(return_value=True))
    anth_launch = SimpleNamespace(provider="anthropic", _try_refresh_anthropic_client_credentials=MagicMock(return_value=True))
    runner = SimpleNamespace(_agent_cache_lock=threading.Lock(), _agent_cache={"sa": (codex_a, ("s",), 1, "sa"), "sb": (codex_b, ("s",), 1, "sb")})
    auth_a, auth_b = object.__new__(SessionAuthority), object.__new__(SessionAuthority)
    auth_a.profile_id, auth_a.runner, auth_a.sessions = str(launch_home), runner, {"sa": SimpleNamespace(route=None)}
    auth_b.profile_id, auth_b.runner, auth_b.sessions = str(other_home), runner, {"sb": SimpleNamespace(route=None)}
    register_session_authority(auth_a)
    register_session_authority(auth_b)

    hot_swap = gw_server.__dict__["_hot_swap_live_sessions"]
    with patch("hermes_constants.get_process_hermes_home", return_value=launch_home), \
         patch.dict(gw_server.__dict__, {"_sessions": {"s1": {"profile_home": None, "agent": anth_launch}}}):
        assert hot_swap("openai-codex", owner_home=launch_home) == 1
        assert hot_swap("anthropic", owner_home=other_home) == 0
        assert hot_swap("anthropic", owner_home=launch_home) == 1
    codex_a._try_refresh_codex_client_credentials.assert_called_once_with(force=False)
    codex_b._try_refresh_codex_client_credentials.assert_not_called()
    anth_launch._try_refresh_anthropic_client_credentials.assert_called_once_with()


def test_cross_account_swap_refusal_codex_nous_and_xai():
    from agent.client_lifecycle import ClientLifecycleMixin
    from gateway.session_provider_auth import refresh_single_agent_credentials
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_xai import resolve_xai_oauth_runtime_credentials

    future = int(time.time()) + 3600

    class _FakeAgent(ClientLifecycleMixin):
        def __init__(self, provider: str, api_mode: str, api_key: str):
            self.provider, self.api_mode, self.api_key = provider, api_mode, api_key
            self.base_url, self._credential_lock, self._client_kwargs = "https://example.test/v1", threading.RLock(), {}
        def _adopt_openai_credentials(self, api_key: str, base_url: str, *, reason: str = "") -> bool:
            self.api_key, self.base_url = api_key, base_url
            return True

    # Codex: refuses different workspace (even same sub) and 2-read A->B sequence; adopts same workspace.
    c_old, c_same, c_other = _jwt("uA", future, ws="p"), _jwt("uA", future + 100, ws="p"), _jwt("uA", future + 100, ws="t")
    codex = _FakeAgent("openai-codex", "codex_responses", c_old)
    with patch("hermes_cli.auth.resolve_codex_runtime_credentials", side_effect=[{"api_key": c_old, "base_url": "https://x"}, {"api_key": c_other, "base_url": "https://x"}]):
        assert refresh_single_agent_credentials(codex, "openai-codex", "_try_refresh_codex_client_credentials", {"force": False}) is False
    with patch("hermes_cli.auth.resolve_codex_runtime_credentials", return_value={"api_key": c_other, "base_url": "https://x"}):
        assert refresh_single_agent_credentials(codex, "openai-codex", "_try_refresh_codex_client_credentials", {"force": False}) is False
    with patch("hermes_cli.auth.resolve_codex_runtime_credentials", return_value={"api_key": c_same, "base_url": "https://x"}):
        assert refresh_single_agent_credentials(codex, "openai-codex", "_try_refresh_codex_client_credentials", {"force": False}) is True
    assert codex.api_key == c_same

    # Nous: refuses different sub via require_account; adopts same sub.
    n_old, n_same, n_other = _jwt("nA", future), _jwt("nA", future + 100), _jwt("nB", future + 100)
    nous = _FakeAgent("nous", "chat_completions", n_old)
    with patch("hermes_cli.auth.resolve_nous_runtime_credentials", return_value={"api_key": n_other, "base_url": "https://x"}):
        assert refresh_single_agent_credentials(nous, "nous", "_try_refresh_nous_client_credentials", {"force": False}) is False
    with patch("hermes_cli.auth.resolve_nous_runtime_credentials", return_value={"api_key": n_same, "base_url": "https://x"}):
        assert refresh_single_agent_credentials(nous, "nous", "_try_refresh_nous_client_credentials", {"force": False}) is True
    assert nous.api_key == n_same

    # xAI: locked expected_access_token check rejects concurrent opaque-token swap.
    with patch("hermes_cli.auth_xai._read_xai_oauth_tokens", side_effect=[
        {"tokens": {"access_token": "opaque-a", "refresh_token": "rt-a"}},
        {"tokens": {"access_token": "opaque-b", "refresh_token": "rt-b"}},
    ]), patch("hermes_cli.auth._auth_store_lock", return_value=nullcontext()):
        with pytest.raises(AuthError) as exc_info:
            resolve_xai_oauth_runtime_credentials(force_refresh=True, expected_access_token="opaque-a")
    assert exc_info.value.code == "account_changed"


def test_root_events_and_hot_swap_reach_borrowing_named_profiles(tmp_path: Path, monkeypatch):
    """Root's login change reaches peers and residents of named profiles that borrow it."""
    import weakref

    from gateway.session_authority import SessionAuthority
    from tui_gateway.methods_provider_auth import register_session_authority

    root = tmp_path / "root"
    borrowed = root / "profiles" / "coder"
    own = root / "profiles" / "own"
    borrowed.mkdir(parents=True)
    own.mkdir(parents=True)
    store = {"providers": {"openai-codex": {"tokens": {"access_token": "root", "refresh_token": "r"}}}}
    (root / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    (own / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    health = make_health("openai-codex", AuthHealthStatus.STALE, detail="expired")
    p_borrowed = SimpleNamespace(host_scoped=False, skin_home=str(borrowed), write=MagicMock())
    p_own = SimpleNamespace(host_scoped=False, skin_home=str(own), write=MagicMock())
    deliver = gw_server.__dict__["_deliver_provider_auth_event"]
    with patch("hermes_constants.get_process_hermes_home", return_value=root), \
         patch.dict(gw_server.__dict__, {"_live_transports": [p_borrowed, p_own]}):
        deliver(health, root)
    assert p_borrowed.write.call_count == 1
    assert p_own.write.call_count == 0

    p_unbound = SimpleNamespace(host_scoped=False, skin_home=None, write=MagicMock())
    with patch("hermes_constants.get_process_hermes_home", return_value=borrowed), \
         patch.dict(gw_server.__dict__, {"_live_transports": [p_unbound]}):
        deliver(health, root)
    assert p_unbound.write.call_count == 1
    with patch("hermes_constants.get_process_hermes_home", return_value=own), \
         patch.dict(gw_server.__dict__, {"_live_transports": [p_unbound]}):
        deliver(health, root)
    assert p_unbound.write.call_count == 1

    emit = MagicMock()
    stdio = {
        "_live_transports": [],
        "_live_transports_lock": threading.Lock(),
        "_event_frame": lambda *_args: None,
        "_stdio_is_rpc_channel": True,
        "_emit": emit,
    }
    with patch("hermes_constants.get_process_hermes_home", return_value=borrowed), patch.dict(gw_server.__dict__, stdio):
        deliver(health, root)
    assert emit.call_count == 1
    emit.reset_mock()
    with patch("hermes_constants.get_process_hermes_home", return_value=own), patch.dict(gw_server.__dict__, stdio):
        deliver(health, root)
    emit.assert_not_called()

    borrowed_session = SimpleNamespace(provider="openai-codex", _try_refresh_codex_client_credentials=MagicMock(return_value=True))
    own_session = SimpleNamespace(provider="openai-codex", _try_refresh_codex_client_credentials=MagicMock(return_value=True))
    borrowed_cached = SimpleNamespace(provider="openai-codex", _try_refresh_codex_client_credentials=MagicMock(return_value=True))
    own_cached = SimpleNamespace(provider="openai-codex", _try_refresh_codex_client_credentials=MagicMock(return_value=True))
    runner = SimpleNamespace(
        _agent_cache_lock=threading.Lock(),
        _agent_cache={"a": (borrowed_cached, ("s",), 1, "a"), "b": (own_cached, ("s",), 1, "b")},
    )
    auth_borrowed, auth_own = object.__new__(SessionAuthority), object.__new__(SessionAuthority)
    auth_borrowed.profile_id, auth_borrowed.runner, auth_borrowed.sessions = str(borrowed), runner, {"a": SimpleNamespace(route=None)}
    auth_own.profile_id, auth_own.runner, auth_own.sessions = str(own), runner, {"b": SimpleNamespace(route=None)}
    register_session_authority(auth_borrowed)
    register_session_authority(auth_own)

    hot_swap = gw_server.__dict__["_hot_swap_live_sessions"]
    with patch("hermes_constants.get_process_hermes_home", return_value=root), \
         patch.dict(gw_server.__dict__, {
             "_registered_authorities": weakref.WeakSet([auth_borrowed, auth_own]),
             "_sessions": {
                 "s": {"profile_home": str(borrowed), "agent": borrowed_session},
                 "o": {"profile_home": str(own), "agent": own_session},
             },
         }):
        assert hot_swap("openai-codex", owner_home=root) == 2
    borrowed_cached._try_refresh_codex_client_credentials.assert_called_once_with(force=False)
    borrowed_session._try_refresh_codex_client_credentials.assert_called_once_with(force=False)
    own_cached._try_refresh_codex_client_credentials.assert_not_called()
    own_session._try_refresh_codex_client_credentials.assert_not_called()


def test_root_absent_withdrawal_reaches_only_borrowing_profiles(tmp_path: Path, monkeypatch):
    """Root's ABSENT event and stdio delivery reach borrowing profiles, not own or opted-out ones."""
    root = tmp_path / "root"
    borrowed = root / "profiles" / "coder"
    own = root / "profiles" / "own"
    optout = root / "profiles" / "isolated"
    for home in (borrowed, own, optout):
        home.mkdir(parents=True)
    (root / "auth.json").write_text('{"providers": {}}', encoding="utf-8")
    (own / "auth.json").write_text(
        json.dumps({"providers": {"nous": {"tokens": {"access_token": "own", "refresh_token": "r"}}}}),
        encoding="utf-8",
    )
    (optout / "config.yaml").write_text("auth:\n  inherit_default_logins: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    health = make_health("nous", AuthHealthStatus.ABSENT)
    writes = {name: MagicMock() for name in ("borrowed", "own", "optout")}
    p_borrowed = SimpleNamespace(host_scoped=False, skin_home=str(borrowed), write=writes["borrowed"])
    p_own = SimpleNamespace(host_scoped=False, skin_home=str(own), write=writes["own"])
    p_optout = SimpleNamespace(host_scoped=False, skin_home=str(optout), write=writes["optout"])
    deliver = gw_server.__dict__["_deliver_provider_auth_event"]
    with patch("hermes_constants.get_process_hermes_home", return_value=root), \
         patch.dict(gw_server.__dict__, {"_live_transports": [p_borrowed, p_own, p_optout]}):
        deliver(health, root)
    assert writes["borrowed"].call_count == 1
    assert writes["own"].call_count == 0
    assert writes["optout"].call_count == 0

    emit = MagicMock()
    stdio = {
        "_live_transports": [],
        "_live_transports_lock": threading.Lock(),
        "_event_frame": lambda *_args: None,
        "_stdio_is_rpc_channel": True,
        "_emit": emit,
    }
    with patch("hermes_constants.get_process_hermes_home", return_value=borrowed), patch.dict(gw_server.__dict__, stdio):
        deliver(health, root)
    emit.assert_called_once()
    emit.reset_mock()
    with patch("hermes_constants.get_process_hermes_home", return_value=own), patch.dict(gw_server.__dict__, stdio):
        deliver(health, root)
    emit.assert_not_called()


def test_hot_swap_binds_each_borrowing_owner_own_profile(tmp_path: Path, monkeypatch):
    """Borrowing authorities and sessions refresh under their own profile, not root's scope."""
    import weakref

    from gateway.session_authority import SessionAuthority
    from hermes_constants import get_hermes_home

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(
        json.dumps({"providers": {"openai-codex": {"tokens": {"access_token": "root", "refresh_token": "r"}}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(root))

    scopes = []

    def _refresh(_agent, _provider, _method, _kwargs):
        scopes.append(get_hermes_home().resolve())
        return True

    session_agent = SimpleNamespace(provider="openai-codex", _try_refresh_codex_client_credentials=MagicMock(return_value=True))
    cached_agent = SimpleNamespace(provider="openai-codex", _try_refresh_codex_client_credentials=MagicMock(return_value=True))
    runner = SimpleNamespace(_agent_cache_lock=threading.Lock(), _agent_cache={"a": (cached_agent, ("s",), 1, "a")})
    authority = object.__new__(SessionAuthority)
    authority.profile_id, authority.runner, authority.sessions = str(profile), runner, {"a": SimpleNamespace(route=None)}

    hot_swap = gw_server.__dict__["_hot_swap_live_sessions"]
    with patch("hermes_constants.get_process_hermes_home", return_value=root), \
         patch("gateway.session_provider_auth.refresh_single_agent_credentials", side_effect=_refresh), \
         patch.dict(gw_server.__dict__, {
             "_registered_authorities": weakref.WeakSet([authority]),
             "_sessions": {"s": {"profile_home": str(profile), "agent": session_agent}},
         }):
        assert hot_swap("openai-codex", owner_home=root) == 2
    assert scopes == [profile.resolve(), profile.resolve()]
