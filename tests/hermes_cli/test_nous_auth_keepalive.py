import logging

from hermes_cli import nous_auth_keepalive as keepalive

# Both lifetimes have been observed on real installs.
OBSERVED_LIFETIMES_SECONDS = (3594, 899)


def test_refresh_always_fires_before_expiry_for_observed_lifetimes():
    """Simulate the tick schedule and assert no credential expires unrefreshed.

    This is the property that actually matters: for every lifetime, some tick
    must decide to refresh while the credential is still valid. Ticking faster
    alone does not guarantee it -- the refresh horizon has to cover the gap
    between ticks too.
    """
    for lifetime in OBSERVED_LIFETIMES_SECONDS:
        tick = keepalive._tick_seconds(
            keepalive.NOUS_AUTH_KEEPALIVE_INTERVAL_SECONDS, lifetime
        )
        horizon = keepalive._refresh_horizon_seconds(
            tick, keepalive.NOUS_INVOKE_JWT_MIN_TTL_SECONDS
        )

        # Walk the ticks and find the first one that refreshes.
        refreshed_at = None
        elapsed = 0
        while elapsed <= lifetime:
            if lifetime - elapsed <= horizon:
                refreshed_at = elapsed
                break
            elapsed += tick

        assert refreshed_at is not None, f"never refreshed for lifetime={lifetime}"
        assert refreshed_at < lifetime, (
            f"refresh at {refreshed_at}s came at/after expiry {lifetime}s "
            f"(tick={tick}, horizon={horizon})"
        )


def test_interval_precedence_and_disable(monkeypatch):
    def _config(section):
        monkeypatch.setattr(keepalive, "_nous_config", lambda: section)

    # An absent section leaves the module default in place.
    _config({})
    assert (
        keepalive._interval_seconds(None)
        == keepalive.NOUS_AUTH_KEEPALIVE_INTERVAL_SECONDS
    )

    _config({keepalive.NOUS_AUTH_KEEPALIVE_INTERVAL_CONFIG_KEY: 600})
    assert keepalive._interval_seconds(None) == 600
    # An explicit argument still outranks config.yaml.
    assert keepalive._interval_seconds(300) == 300

    # A malformed value falls back to the default rather than disabling.
    _config({keepalive.NOUS_AUTH_KEEPALIVE_INTERVAL_CONFIG_KEY: "not-a-number"})
    assert (
        keepalive._interval_seconds(None)
        == keepalive.NOUS_AUTH_KEEPALIVE_INTERVAL_SECONDS
    )

    # Zero remains the documented way to turn the keepalive off.
    _config({keepalive.NOUS_AUTH_KEEPALIVE_INTERVAL_CONFIG_KEY: 0})
    assert keepalive._interval_seconds(None) == 0
    assert keepalive.start_nous_auth_keepalive() is None


def test_keepalive_refreshes_stale_pool_entry(monkeypatch):
    class _Entry:
        access_token = "pooled-access-token"
        expires_at = "2000-01-01T00:00:00+00:00"
        agent_key = ""
        agent_key_expires_at = None
        scope = "inference:invoke"

    class _Pool:
        refreshed = False

        def has_credentials(self):
            return True

        def select(self):
            return _Entry()

        def try_refresh_current(self):
            self.refreshed = True
            return _Entry()

    pool = _Pool()
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda provider: pool)

    assert keepalive.refresh_nous_auth_keepalive_once() is True
    assert pool.refreshed is True


def test_keepalive_falls_back_to_singleton_state(monkeypatch):
    calls = []

    class _Pool:
        def has_credentials(self):
            return False

    def _resolve_nous_runtime_credentials(**kwargs):
        calls.append(kwargs)
        return {
            "provider": "nous",
            "api_key": "fresh-agent-key",
            "base_url": "https://inference-api.nousresearch.com/v1",
        }

    monkeypatch.setattr("agent.credential_pool.load_pool", lambda provider: _Pool())
    monkeypatch.setattr(
        keepalive,
        "get_provider_auth_state",
        lambda provider: {"access_token": "stored-access-token"},
    )
    monkeypatch.setattr(
        keepalive,
        "resolve_nous_runtime_credentials",
        _resolve_nous_runtime_credentials,
    )

    assert keepalive.refresh_nous_auth_keepalive_once(timeout_seconds=15.0) is True
    assert calls == [{"timeout_seconds": 15.0}]


def test_keepalive_binds_launch_scope_for_multiplexed_singleton_refresh(tmp_path, monkeypatch, caplog):
    """The daemon tick must not lose the launch profile's routing secrets."""
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_cli.auth_nous import _nous_inference_env_override, _nous_portal_env_override

    launch_home = tmp_path / ".hermes"
    launch_home.mkdir()
    (launch_home / ".env").write_text(
        "NOUS_INFERENCE_BASE_URL=https://inference.example/v1\n"
        "HERMES_PORTAL_BASE_URL=https://portal.example\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda provider: None)
    monkeypatch.setattr(
        keepalive, "get_provider_auth_state", lambda provider: {"access_token": "stored-token"}
    )
    seen = []

    def _resolve(**kwargs):
        seen.append((_nous_inference_env_override(), _nous_portal_env_override(), kwargs))
        return {"provider": "nous"}

    monkeypatch.setattr(keepalive, "resolve_nous_runtime_credentials", _resolve)
    previous_multiplex = is_multiplex_active()
    set_multiplex_active(True)
    try:
        with caplog.at_level(logging.WARNING):
            assert keepalive.refresh_nous_auth_keepalive_once(timeout_seconds=15.0) is True
    finally:
        set_multiplex_active(previous_multiplex)

    assert seen == [(
        "https://inference.example/v1", "https://portal.example", {"timeout_seconds": 15.0}
    )]
    assert not [record for record in caplog.records if "no profile secret scope" in record.getMessage()]


def test_keepalive_binds_launch_scope_for_multiplexed_pool_refresh(tmp_path, monkeypatch):
    """Pool refreshes run under the same launch scope as singleton refreshes."""
    from agent.secret_scope import current_secret_scope, is_multiplex_active, set_multiplex_active

    launch_home = tmp_path / ".hermes"
    launch_home.mkdir()
    (launch_home / ".env").write_text(
        "NOUS_INFERENCE_BASE_URL=https://inference.example/v1\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    seen = []

    class _Entry:
        access_token = "pooled-access-token"
        expires_at = "2000-01-01T00:00:00+00:00"
        agent_key = ""
        agent_key_expires_at = None
        scope = "inference:invoke"

    class _Pool:
        def has_credentials(self):
            return True

        def select(self):
            seen.append((current_secret_scope() or {}).get("NOUS_INFERENCE_BASE_URL"))
            return _Entry()

        def try_refresh_current(self):
            return _Entry()

    monkeypatch.setattr("agent.credential_pool.load_pool", lambda provider: _Pool())
    previous_multiplex = is_multiplex_active()
    set_multiplex_active(True)
    try:
        assert keepalive.refresh_nous_auth_keepalive_once() is True
    finally:
        set_multiplex_active(previous_multiplex)

    assert seen == ["https://inference.example/v1"]


def test_keepalive_reports_relogin_required_to_auth_health_monitor(monkeypatch):
    """#145231: terminal keepalive refresh failures notify with canonical REFRESH_REJECTED."""
    from types import SimpleNamespace
    from agent.credential_pool import STATUS_DEAD, STATUS_EXHAUSTED, STATUS_OK
    from hermes_cli.auth import AuthError
    from hermes_cli.provider_auth_health import StaleReason

    reported: list[tuple[str, object, str]] = []
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: None)
    monkeypatch.setattr(keepalive, "get_provider_auth_state", lambda _p: {"access_token": "tok"})
    monkeypatch.setattr(
        "hermes_cli.auth_nous.get_nous_auth_status_local",
        lambda: {"error": "Invalid refresh token"},
    )
    monkeypatch.setattr(
        "hermes_cli.provider_auth_monitor.report_provider_auth_failure",
        lambda provider, *, reason=StaleReason.API_REJECTED_401, detail="": reported.append((provider, reason, detail)),
    )

    # Singleton: terminal relogin_required error notifies immediately with REFRESH_REJECTED + canonical detail.
    def _raise_relogin(**_kw):
        raise AuthError("No access token found for Nous Portal login.", code="invalid_grant", relogin_required=True)

    monkeypatch.setattr(keepalive, "resolve_nous_runtime_credentials", _raise_relogin)
    assert keepalive.refresh_nous_auth_keepalive_once() is False
    assert reported == [("nous", StaleReason.REFRESH_REJECTED, "Invalid refresh token")]

    # Singleton: transient (relogin_required=False) error must NOT emit a stale-auth failure.
    reported.clear()

    def _raise_transient(**_kw):
        raise AuthError("Upstream 503", code="http_503", relogin_required=False)

    monkeypatch.setattr(keepalive, "resolve_nous_runtime_credentials", _raise_transient)
    assert keepalive.refresh_nous_auth_keepalive_once() is False
    assert reported == []

    # Pool path: all-DEAD pool on select() -> None notifies; EXHAUSTED-only pool stays silent.
    class _Pool:
        def __init__(self, entries, selected=None, peek_entry=None):
            self._entries = entries
            self._selected = selected
            self._peek = peek_entry

        def has_credentials(self):
            return bool(self._entries)

        def select(self):
            return self._selected

        def peek(self):
            return self._peek

        def entries(self):
            return list(self._entries)

        def try_refresh_current(self):
            return None

    dead = SimpleNamespace(
        access_token="tok", expires_at="2000-01-01T00:00:00+00:00",
        agent_key="", agent_key_expires_at=None, scope="inference:invoke", last_status=STATUS_DEAD,
    )
    exhausted = SimpleNamespace(last_status=STATUS_EXHAUSTED)
    healthy = SimpleNamespace(last_status=STATUS_OK)

    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: _Pool([dead], selected=None, peek_entry=None))
    assert keepalive.refresh_nous_auth_keepalive_once() is False
    assert reported == [("nous", StaleReason.REFRESH_REJECTED, "Invalid refresh token")]

    reported.clear()
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: _Pool([exhausted], selected=None, peek_entry=None))
    assert keepalive.refresh_nous_auth_keepalive_once() is False
    assert reported == []

    # Pool path: try_refresh_current() -> None notifies when all-DEAD and peek() is None, silent when a healthy sibling survives.
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: _Pool([dead], selected=dead, peek_entry=None))
    assert keepalive.refresh_nous_auth_keepalive_once() is False
    assert reported == [("nous", StaleReason.REFRESH_REJECTED, "Invalid refresh token")]

    reported.clear()
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: _Pool([dead, healthy], selected=dead, peek_entry=healthy))
    assert keepalive.refresh_nous_auth_keepalive_once() is False
    assert reported == []

    # Pool path: terminal recovery removes the last device_code row (pool emptied) -> still notifies.
    class _EmptyingPool(_Pool):
        def try_refresh_current(self):
            self._entries.clear()
            self._peek = None

    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: _EmptyingPool([dead], selected=dead, peek_entry=dead))
    assert keepalive.refresh_nous_auth_keepalive_once() is False
    assert reported == [("nous", StaleReason.REFRESH_REJECTED, "Invalid refresh token")]
