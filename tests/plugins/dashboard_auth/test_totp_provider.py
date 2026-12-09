"""Tests for the TotpAuthProvider plugin (6-digit code, signed tokens, sliding idle timeout,
remembered devices) and the login route's device-cookie handling.

The provider's clock is ``time.time``; tests drive it through a monkeypatched ``time.time`` so a
30-minute timeout or a 3-month trust window can pass in a millisecond. Codes for a future clock
come from ``totp_code(secret, at=now)`` so the replay counter still moves forward.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.responses import Response

import plugins.dashboard_auth.totp as totp_plugin
from hermes_cli import web_server
from hermes_cli.dashboard_auth import (
    InvalidCredentialsError,
    RefreshExpiredError,
    Session,
    assert_protocol_compliance,
    clear_providers,
    register_provider,
)
from hermes_cli.dashboard_auth.cookies import DEVICE_COOKIE, SESSION_RT_COOKIE, set_session_cookies
from hermes_cli.dashboard_auth.middleware import _USER_ACTIVE_HEADER
from hermes_cli.dashboard_auth.request_utils import refresh_token_max_age
from hermes_cli.dashboard_auth.routes import _reset_password_rate_limit
from plugins.dashboard_auth.totp import TotpAuthProvider, _norm_bool, _norm_tiers, totp_code
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

SECRET = "JBSWY3DPEHPK3PXP"  # RFC 6238's example seed (base32, 20 bytes)
SIGNING = b"0123456789abcdef0123456789abcdef"
DAY = 24 * 60 * 60
MINUTE = 60


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Clock:
    """What the provider sees as ``time.time()`` (seconds)."""

    now: int = 1_800_000_000


@pytest.fixture
def clock(monkeypatch):
    """A controllable ``time.time``: ``clock.now`` is what the provider sees (seconds)."""
    holder = _Clock()
    monkeypatch.setattr(time, "time", lambda: holder.now)
    return holder


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A private Hermes home so the activity/device state file never touches the real one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _provider(home, **kwargs) -> TotpAuthProvider:
    kwargs.setdefault("idle_timeout_seconds", 30 * MINUTE)
    return TotpAuthProvider(secret=SECRET, signing_secret=SIGNING, **kwargs)


def _login(provider, clock, device="dev-a"):
    return provider.complete_password_login(
        username="", password=totp_code(SECRET, at=clock.now), device_id=device)


def _advance(clock, seconds):
    """Move the clock forward onto a fresh 30 s TOTP step (codes are per step; the replay
    counter must move forward between logins)."""
    clock.now += seconds
    clock.now += 30 - (clock.now % 30)


def _state_file(home) -> Path:
    return home / "dashboard_auth" / "totp-activity.json"


def _state(home) -> dict:
    return json.loads(_state_file(home).read_text())


def _sid(provider, session) -> str:
    payload = totp_plugin._unsign(session.access_token, provider._signing, "access")
    assert payload is not None
    return str(payload["sid"])


def _verify(provider, session) -> bool:
    """The access token is still usable (12 h TTL, idle timeout not passed)."""
    return provider.verify_session(access_token=session.access_token) is not None


def _alive(provider, session) -> bool:
    """Still signed in: a refresh succeeds. Past the access token's 12 h life this is what the
    browser runs, so it is the real test for a trust window of days."""
    try:
        return provider.refresh_session(refresh_token=session.refresh_token) is not None
    except RefreshExpiredError:
        return False


# ---------------------------------------------------------------------------
# Protocol + codes
# ---------------------------------------------------------------------------


class TestProtocolAndCodes:
    def test_protocol_compliance(self, home):
        assert_protocol_compliance(TotpAuthProvider)

    def test_login_mints_a_verifiable_session(self, home, clock):
        provider = _provider(home)
        session = _login(provider, clock)
        assert session.provider == "totp" and session.refresh_token
        assert session.refresh_expires_at == pytest.approx(clock.now + 30 * DAY)
        assert refresh_token_max_age(session) == pytest.approx(30 * DAY)
        assert _verify(provider, session)

    def test_bad_code_rejected(self, home, clock):
        provider = _provider(home)
        with pytest.raises(InvalidCredentialsError):
            provider.complete_password_login(username="", password="000000", device_id="dev-a")

    def test_same_code_cannot_be_replayed(self, home, clock):
        provider = _provider(home)
        code = totp_code(SECRET, at=clock.now)
        provider.complete_password_login(username="", password=code, device_id="dev-a")
        with pytest.raises(InvalidCredentialsError):
            provider.complete_password_login(username="", password=code, device_id="dev-a")

    def test_tokens_are_bound_to_the_seed(self, home, clock):
        a = _provider(home).complete_password_login(username="", password=totp_code(SECRET), device_id="d")
        other = TotpAuthProvider(secret="GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ", signing_secret=SIGNING)
        assert other.verify_session(access_token=a.access_token) is None

    def test_construct_rejects_bad_seed_and_short_secret(self, home):
        with pytest.raises(ValueError):
            TotpAuthProvider(secret="not base32!!", signing_secret=SIGNING)
        with pytest.raises(ValueError):
            TotpAuthProvider(secret=SECRET, signing_secret=b"short")

    def test_provider_advertises_device_trust(self):
        assert TotpAuthProvider.supports_device_trust is True


# ---------------------------------------------------------------------------
# Sliding idle timeout (tier 0 — the browser has not earned trust)
# ---------------------------------------------------------------------------


class TestIdleTimeout:
    def test_session_dies_after_the_idle_timeout(self, home, clock):
        provider = _provider(home)
        session = _login(provider, clock)
        clock.now += 29 * MINUTE
        assert _verify(provider, session)
        clock.now += 2 * MINUTE
        assert not _verify(provider, session)
        with pytest.raises(RefreshExpiredError):
            provider.refresh_session(refresh_token=session.refresh_token)

    def test_user_activity_slides_the_deadline(self, home, clock):
        provider = _provider(home)
        session = _login(provider, clock)
        for _ in range(6):  # six active half-hours: still signed in after 3 h
            clock.now += 29 * MINUTE
            provider.note_user_activity(access_token=session.access_token)
            assert _verify(provider, session)
        clock.now += 31 * MINUTE
        assert not _verify(provider, session)

    def test_background_polling_without_the_header_does_not_keep_it_alive(self, home, clock):
        # verify_session is what every poll runs; it must not count as activity.
        provider = _provider(home)
        session = _login(provider, clock)
        for _ in range(30):
            clock.now += 1 * MINUTE
            assert _verify(provider, session)
        clock.now += 1 * MINUTE
        assert not _verify(provider, session)

    def test_state_survives_a_restart(self, home, clock):
        provider = _provider(home)
        session = _login(provider, clock)
        clock.now += 10 * MINUTE
        provider.note_user_activity(access_token=session.access_token)
        clock.now += 10 * MINUTE
        restarted = _provider(home)  # same home: reads the persisted activity
        assert _verify(restarted, session)
        clock.now += 21 * MINUTE
        assert not _verify(restarted, session)

    def test_lost_state_fails_closed(self, home, clock):
        provider = _provider(home)
        session = _login(provider, clock)
        _state_file(home).unlink()
        restarted = _provider(home)  # a process that starts with no state file
        clock.now += MINUTE
        assert not _verify(restarted, session)

    def test_logout_ends_only_that_session(self, home, clock):
        provider = _provider(home)
        first = _login(provider, clock, device="dev-a")
        _advance(clock, MINUTE)
        second = _login(provider, clock, device="dev-b")
        provider.revoke_session(refresh_token=first.refresh_token)
        assert not _verify(provider, first)
        assert _verify(provider, second)
        provider.revoke_access_session(access_token=second.access_token)
        assert not _verify(provider, second)

    def test_logout_on_a_fresh_process_keeps_everyone_elses_records(self, home, clock):
        # A restart, then a logout: the not-yet-loaded in-memory state must not be written over
        # the file (that used to wipe other sessions and the replay counter).
        provider = _provider(home)
        alive = _login(provider, clock, device="dev-a")
        _advance(clock, MINUTE)
        dead = _login(provider, clock, device="dev-b")
        before = _state(home)
        assert set(before["activity"]) == {_sid(provider, alive), _sid(provider, dead)}
        fresh = _provider(home)  # a new process: nothing loaded yet
        _advance(clock, MINUTE)
        fresh.revoke_session(refresh_token=dead.refresh_token)
        after = _state(home)
        assert set(after["activity"]) == {_sid(provider, alive)}
        assert after["counter"] == before["counter"]
        assert _verify(fresh, alive)

    def test_old_sid_epoch_state_format_still_loads(self, home, clock):
        provider = _provider(home)
        session = _login(provider, clock)
        state = _state(home)
        state["activity"] = {_sid(provider, session): int(clock.now)}  # the pre-trust shape
        _state_file(home).write_text(json.dumps(state))
        restarted = _provider(home)
        assert _verify(restarted, session)
        clock.now += 31 * MINUTE
        assert not _verify(restarted, session)


# ---------------------------------------------------------------------------
# Remembered devices
# ---------------------------------------------------------------------------


class TestRememberedDevices:
    def test_one_sign_in_earns_nothing(self, home, clock):
        provider = _provider(home)
        session = _login(provider, clock, device="dev-a")
        clock.now += 31 * MINUTE
        assert not _verify(provider, session)
        assert not _alive(provider, session)

    def test_two_sign_ins_in_a_day_are_remembered_three_days(self, home, clock):
        provider = _provider(home)
        _login(provider, clock, device="dev-a")
        _advance(clock, 2 * MINUTE)  # two minutes later, same day
        second = _login(provider, clock, device="dev-a")
        # Untouched for far longer than the idle timeout, still signed in.
        clock.now += 2 * DAY
        assert _alive(provider, second)
        # ... until three days from the LAST sign-in.
        clock.now += DAY + MINUTE
        assert not _alive(provider, second)
        with pytest.raises(RefreshExpiredError):
            provider.refresh_session(refresh_token=second.refresh_token)

    def test_refresh_token_outlives_the_trust_window(self, home, clock):
        # The RT must last at least as long as the trust, or the browser would be asked to sign in
        # again while still remembered; the idle check is what ends the trust window.
        provider = _provider(home)
        _login(provider, clock, device="dev-a")
        _advance(clock, MINUTE)
        second = _login(provider, clock, device="dev-a")  # 3-day trust: the plain 30-day RT covers it
        assert second.refresh_expires_at == pytest.approx(clock.now + 30 * DAY)
        assert refresh_token_max_age(second) == pytest.approx(30 * DAY)
        # A sign-in with no device (native app) keeps the plain 30-day refresh token as well.
        plain = provider.complete_password_login(
            username="", password=totp_code(SECRET, at=clock.now + 30))
        assert plain.refresh_expires_at == pytest.approx(clock.now + 30 * DAY)
        for _ in range(3):  # three more: 5 within a month -> 3 months, and the RT follows
            _advance(clock, MINUTE)
            fifth = _login(provider, clock, device="dev-a")
        assert fifth.refresh_expires_at == pytest.approx(clock.now + 90 * DAY + DAY)
        assert refresh_token_max_age(fifth) == pytest.approx(91 * DAY)
        assert 30 * DAY < refresh_token_max_age(fifth)

    def test_three_in_five_days_then_five_in_a_month(self, home, clock):
        provider = _provider(home)
        _login(provider, clock, device="dev-a")
        _advance(clock, 3 * MINUTE)
        _login(provider, clock, device="dev-a")
        _advance(clock, 4 * DAY)  # day 4: the third sign-in within 5 days
        third = _login(provider, clock, device="dev-a")
        clock.now += 6 * DAY  # a week from the third less a day: still remembered
        assert _alive(provider, third)
        clock.now += DAY + MINUTE  # the week is over
        assert not _alive(provider, third)
        # Day 11: the 4th sign-in within 30 days (1 in 24h, 1 in 5d) -> no tier, idle-bound again.
        _advance(clock, 30)
        fourth = _login(provider, clock, device="dev-a")
        clock.now += 31 * MINUTE
        assert not _alive(provider, fourth)
        # The 5th within a month -> 3 months, from this sign-in.
        _advance(clock, 30)
        fifth = _login(provider, clock, device="dev-a")
        assert fifth.refresh_expires_at == pytest.approx(clock.now + 90 * DAY + DAY)
        clock.now += 89 * DAY
        assert _alive(provider, fifth)
        clock.now += DAY + MINUTE
        assert not _alive(provider, fifth)

    def test_devices_are_counted_independently(self, home, clock):
        provider = _provider(home)
        _login(provider, clock, device="laptop")
        _advance(clock, MINUTE)
        _login(provider, clock, device="phone")
        _advance(clock, MINUTE)
        laptop = _login(provider, clock, device="laptop")  # laptop's 2nd: 3 days
        _advance(clock, MINUTE)
        phone = _login(provider, clock, device="phone")  # phone's 2nd as well
        clock.now += 2 * DAY
        assert _alive(provider, laptop) and _alive(provider, phone)
        _advance(clock, MINUTE)
        tablet = _login(provider, clock, device="tablet")  # a third browser: nothing earned
        clock.now += 31 * MINUTE
        # tablet's session is gone; laptop and phone, each on its own ladder, are not.
        assert not _alive(provider, tablet)
        assert _alive(provider, laptop) and _alive(provider, phone)

    def test_a_new_sign_in_never_ends_another_devices_session(self, home, clock):
        provider = _provider(home)
        laptop = _login(provider, clock, device="laptop")
        _advance(clock, MINUTE)
        phone = _login(provider, clock, device="phone")
        _advance(clock, MINUTE)
        _login(provider, clock, device="laptop")  # laptop's 2nd sign-in
        _advance(clock, MINUTE)
        assert _verify(provider, laptop)
        assert _verify(provider, phone)
        assert set(provider._devices()) == {"laptop", "phone"}
        # Signing one of them out leaves the other device's session and trust alone.
        provider.revoke_session(refresh_token=laptop.refresh_token)
        assert not _alive(provider, laptop)
        assert _verify(provider, phone)
        assert provider._devices()["laptop"]["trust_until"] > clock.now

    def test_trust_survives_a_restart(self, home, clock):
        provider = _provider(home)
        _login(provider, clock, device="dev-a")
        _advance(clock, MINUTE)
        second = _login(provider, clock, device="dev-a")
        clock.now += DAY
        restarted = _provider(home)
        assert _alive(restarted, second)
        _advance(clock, MINUTE)
        third = _login(restarted, clock, device="dev-a")  # 3 within 5 days across the restart
        clock.now += 6 * DAY
        assert _alive(restarted, third)

    def test_native_sign_in_without_a_device_is_never_remembered(self, home, clock):
        provider = _provider(home)
        for _ in range(5):
            session = provider.complete_password_login(
                username="", password=totp_code(SECRET, at=clock.now))
            _advance(clock, MINUTE)
        clock.now += 31 * MINUTE
        assert not _verify(provider, session)
        assert provider._devices() == {}

    def test_trust_can_be_turned_off(self, home, clock):
        provider = _provider(home, trust_tiers=())
        _login(provider, clock, device="dev-a")
        _advance(clock, MINUTE)
        second = _login(provider, clock, device="dev-a")
        clock.now += 31 * MINUTE
        assert not _verify(provider, second)
        assert provider._devices() == {}

    def test_custom_ladder(self, home, clock):
        provider = _provider(home, trust_tiers=((3, 3600, 2 * 3600),))
        for _ in range(2):
            _login(provider, clock, device="dev-a")
            _advance(clock, MINUTE)
        third = _login(provider, clock, device="dev-a")
        clock.now += 90 * MINUTE
        assert _verify(provider, third)
        clock.now += 31 * MINUTE
        assert not _verify(provider, third)

    def test_old_logins_stop_counting_and_a_stale_device_is_pruned(self, home, clock):
        provider = _provider(home)
        _login(provider, clock, device="dev-old")
        _advance(clock, MINUTE)
        _login(provider, clock, device="dev-a")
        clock.now += 31 * DAY + 30  # a month on: both sign-ins are outside every window
        second = _login(provider, clock, device="dev-a")  # 2nd sign-in, only 1 within 30 days
        assert second.refresh_expires_at == pytest.approx(clock.now + 30 * DAY)  # not remembered
        state = _state(home)
        assert "dev-old" not in state["devices"]
        assert state["devices"]["dev-a"]["logins"] == [clock.now]

    def test_state_file_shape(self, home, clock):
        provider = _provider(home)
        _login(provider, clock, device="dev-a")
        _advance(clock, MINUTE)
        second = _login(provider, clock, device="dev-a")
        state = _state(home)
        assert state["activity"][_sid(provider, second)] == {"last": clock.now, "until": clock.now + 3 * DAY}
        assert state["devices"]["dev-a"]["trust_until"] == clock.now + 3 * DAY
        assert len(state["devices"]["dev-a"]["logins"]) == 2
        assert state["counter"] > 0

    def test_a_background_refresh_is_not_activity(self, home, clock):
        # The Webapp polls constantly; once the access token lapses those polls drive a refresh.
        # That must not reset the idle clock — only a request with the user-activity header does
        # (the middleware notes it), or an abandoned trusted tab would never go idle.
        provider = _provider(home)
        _login(provider, clock, device="dev-a")
        _advance(clock, MINUTE)
        session = _login(provider, clock, device="dev-a")  # 2nd sign-in: trusted 3 days
        login_at = clock.now
        clock.now += 13 * 3600  # access token gone; the user has been away for 13 h
        rotated = provider.refresh_session(refresh_token=session.refresh_token)
        assert rotated.refresh_token
        rec = provider._activity()[_sid(provider, rotated)]  # in memory; the file trails by <=60 s
        assert rec["last"] == login_at
        assert rec["last"] + 30 * MINUTE < clock.now  # idle by the clock, alive only through trust
        # The user comes back and clicks: the next header-carrying request is what moves it.
        provider.note_user_activity(access_token=rotated.access_token)
        assert provider._activity()[_sid(provider, rotated)]["last"] == clock.now


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


class TestConfigParsing:
    def test_tiers_default_off_and_parsed(self):
        assert _norm_tiers(None) == totp_plugin._DEFAULT_TRUST_TIERS
        assert _norm_tiers("") == totp_plugin._DEFAULT_TRUST_TIERS
        assert _norm_tiers(False) == ()
        assert _norm_tiers([]) == ()
        assert _norm_tiers([[2, 86400, 259200]]) == ((2, 86400, 259200),)
        assert _norm_tiers("[[3, 3600, 7200]]") == ((3, 3600, 7200),)
        assert _norm_tiers(["2:600:900"]) == ((2, 600, 900),)
        assert _norm_tiers([[0, 1, 1], ["x", 1, 1], [1, 1, 1]]) == ((1, 60, 60),)  # floor at 60 s
        assert _norm_tiers("not json") == ()

    def test_bool(self):
        assert _norm_bool(None, True) and _norm_bool("", True) and _norm_bool("1", False)
        assert _norm_bool(False, True) is False
        assert _norm_bool("0", True) is False and _norm_bool("off", True) is False

    def test_settings_read_trust_from_config_raw(self, monkeypatch):
        monkeypatch.delenv("HERMES_DASHBOARD_TOTP_SECRET", raising=False)
        base = {"secret": SECRET, "signing_secret": "abc"}
        monkeypatch.setattr(totp_plugin, "_load_config_totp_section", lambda: {
            **base, "trust_enabled": False, "trust_tiers": [[2, 86400, 259200]]})
        assert totp_plugin._settings()["trust_tiers"] == ()
        monkeypatch.setattr(totp_plugin, "_load_config_totp_section", lambda: {**base, "trust_tiers": []})
        assert totp_plugin._settings()["trust_tiers"] == ()
        monkeypatch.setattr(totp_plugin, "_load_config_totp_section", lambda: dict(base))
        settings = totp_plugin._settings()
        assert settings["trust_tiers"] == totp_plugin._DEFAULT_TRUST_TIERS
        assert settings["idle_timeout_seconds"] == totp_plugin._DEFAULT_IDLE_TIMEOUT_SECONDS
        # Raw config values, not env: a custom ladder, and a number that arrived quoted.
        monkeypatch.setattr(totp_plugin, "_load_config_totp_section", lambda: {
            **base, "trust_tiers": [[4, 3600, 86400]], "idle_timeout_seconds": "900"})
        settings = totp_plugin._settings()
        assert settings["trust_tiers"] == ((4, 3600, 86400),)
        assert settings["idle_timeout_seconds"] == 900

    def test_describe_tiers(self):
        assert totp_plugin._describe_tiers(()) == "off"
        assert "2 sign-ins within 1d -> remembered 3d" in totp_plugin._describe_tiers(totp_plugin._DEFAULT_TRUST_TIERS)


# ---------------------------------------------------------------------------
# Cookie layer
# ---------------------------------------------------------------------------


def _set_cookie_headers(response) -> list[str]:
    # starlette Responses spell it getlist, httpx responses get_list.
    headers = response.headers
    getter = getattr(headers, "get_list", None) or headers.getlist
    return list(getter("set-cookie"))


def _rt_cookie_header(response) -> str:
    return next(h for h in _set_cookie_headers(response) if h.startswith(f"{SESSION_RT_COOKIE}="))


class TestRefreshCookieMaxAge:
    def test_default_bound_and_provider_override(self):
        r = Response()
        set_session_cookies(r, access_token="at", refresh_token="rt", access_token_expires_in=3600, use_https=False)
        assert "Max-Age=2592000" in _rt_cookie_header(r)
        r = Response()
        set_session_cookies(r, access_token="at", refresh_token="rt", access_token_expires_in=3600,
                            use_https=False, refresh_token_expires_in=90 * DAY)
        assert f"Max-Age={90 * DAY}" in _rt_cookie_header(r)
        assert refresh_token_max_age(Session(
            user_id="u", email="", display_name="u", org_id="", provider="p",
            expires_at=0, access_token="at", refresh_token="rt")) == 30 * DAY


# ---------------------------------------------------------------------------
# /auth/password-login through the real gate: the device cookie
# ---------------------------------------------------------------------------


@pytest.fixture
def gated_app(home, clock):
    clear_providers()
    provider = _provider(home)
    register_provider(provider)
    _reset_password_rate_limit()
    state = web_server.app.state
    saved = {name: getattr(state, name, None) for name in ("bound_host", "bound_port", "auth_required")}
    state.bound_host, state.bound_port, state.auth_required = "hermes.lan", 80, True
    client = TestClient(web_server.app, base_url="http://hermes.lan")
    client.totp_provider = provider  # type: ignore[attr-defined]
    try:
        yield client
    finally:
        clear_providers()
        _reset_password_rate_limit()
        for name, value in saved.items():
            setattr(state, name, value)


def _post_login(client, clock):
    """POST a valid code; whatever is in the client's cookie jar (as a browser would) rides along."""
    return client.post("/auth/password-login", json={
        "provider": "totp", "username": "", "password": totp_code(SECRET, at=clock.now)})


def _sign_ins(client, clock, n):
    """*n* sign-ins from the same browser jar; returns the last response."""
    for _ in range(n - 1):
        assert _post_login(client, clock).status_code == 200
        _advance(clock, MINUTE)
    return _post_login(client, clock)


class TestLoginRouteDeviceCookie:
    def test_first_login_sets_a_device_cookie_and_the_second_reuses_it(self, gated_app, clock):
        first = _post_login(gated_app, clock)
        assert first.status_code == 200 and first.json()["ok"]
        device = gated_app.cookies.get(DEVICE_COOKIE)
        assert device and len(device) >= 16
        set_cookie = "\n".join(h for h in _set_cookie_headers(first) if DEVICE_COOKIE in h)
        assert "HttpOnly" in set_cookie and "Max-Age=8640000" in set_cookie
        assert "Max-Age=2592000" in _rt_cookie_header(first)  # one sign-in: plain 30-day RT
        _advance(clock, MINUTE)
        second = _post_login(gated_app, clock)  # the jar already carries the device cookie
        assert second.status_code == 200
        assert second.cookies.get(DEVICE_COOKIE) == device
        # Two sign-ins on one device -> remembered: the API stays open after the idle timeout...
        clock.now += 2 * DAY
        assert gated_app.get("/api/auth/me").status_code == 200
        # ... and three days after the last sign-in it does not.
        clock.now += DAY + MINUTE
        assert gated_app.get("/api/auth/me").status_code == 401

    def test_without_the_cookie_each_login_is_a_new_device(self, gated_app, clock):
        for _ in range(3):
            gated_app.cookies.clear()  # a browser that never keeps the device cookie
            resp = _post_login(gated_app, clock)
            assert resp.status_code == 200
            _advance(clock, MINUTE)
        clock.now += 31 * MINUTE
        assert gated_app.get("/api/auth/me").status_code == 401

    def test_five_sign_ins_give_the_browser_a_three_month_cookie(self, gated_app, clock):
        fifth = _sign_ins(gated_app, clock, 5)
        assert fifth.status_code == 200
        assert "Max-Age=7862400" in _rt_cookie_header(fifth)  # 90 days + 1: the RT cookie follows
        clock.now += 13 * 3600  # past the 12 h access token, well inside the 3 months
        me = gated_app.get("/api/auth/me")
        assert me.status_code == 200 and me.json()["provider"] == "totp"
        # The rotation re-set the cookies with the long-lived RT, so a browser keeps them for months.
        rotated = "\n".join(_set_cookie_headers(me))
        assert f"{SESSION_RT_COOKIE}=" in rotated and f"Max-Age={91 * DAY - 13 * 3600}" in rotated

    def test_a_provider_without_device_trust_is_called_without_device_id(self, gated_app, home):
        clear_providers()

        class Plain(StubAuthProvider):
            name = "plainpw"
            supports_password = True
            seen: dict = {}

            def complete_password_login(self, *, username, password):
                Plain.seen = {"username": username, "password": password}
                return _provider(home)._mint_session("u")

        register_provider(Plain())
        resp = gated_app.post("/auth/password-login", json={"provider": "plainpw", "username": "a", "password": "b"})
        assert resp.status_code == 200
        assert Plain.seen == {"username": "a", "password": "b"}
        assert DEVICE_COOKIE not in resp.cookies

    def test_logout_keeps_the_device_cookie_and_its_earned_trust(self, gated_app, clock):
        _sign_ins(gated_app, clock, 2)
        device = gated_app.cookies.get(DEVICE_COOKIE)
        clock.now += MINUTE
        assert gated_app.post("/auth/logout").status_code == 200
        assert gated_app.get("/api/auth/me").status_code == 401
        assert gated_app.cookies.get(DEVICE_COOKIE) == device  # the browser stays remembered
        # Back at the login page the browser is still a known device: the ladder is not reset.
        clock.now += MINUTE
        _post_login(gated_app, clock)
        clock.now += 2 * DAY
        assert gated_app.get("/api/auth/me").status_code == 200

    @pytest.mark.parametrize("with_header", [True, False])
    def test_the_user_activity_header_on_a_refreshing_request(self, gated_app, home, clock, with_header):
        # This is the Webapp's live case: the page polls; when the access token lapses a poll
        # drives the refresh. Only a poll that follows a real interaction carries the header and
        # moves the idle clock — a background poll's refresh must not.
        _sign_ins(gated_app, clock, 2)  # trusted for 3 days, so the refresh itself goes through
        login_at = clock.now
        clock.now += 13 * 3600  # access token gone; nobody has touched the page for 13 h
        headers = {_USER_ACTIVE_HEADER: "1"} if with_header else {}
        assert gated_app.get("/api/auth/me", headers=headers).status_code == 200
        newest = max(rec["last"] for rec in gated_app.totp_provider._activity().values())
        assert newest == (clock.now if with_header else login_at)
