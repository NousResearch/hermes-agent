import base64
import os
import json
import time
from datetime import datetime, timedelta, timezone, UTC
from unittest.mock import patch

import pytest

from hermes_cli.anon_auth import AnonCredentialDead
from tools import managed_gateway_auth, managed_tool_gateway
from tools.managed_tool_gateway import is_managed_tool_gateway_ready, resolve_managed_tool_gateway


def test_resolve_managed_tool_gateway_derives_vendor_origin_from_shared_domain():
    with patch.dict(
        os.environ,
        {
            "TOOL_GATEWAY_DOMAIN": "nousresearch.com",
        },
        clear=False,
    ), patch.object(managed_tool_gateway, "managed_nous_tools_enabled", return_value=True):
        result = resolve_managed_tool_gateway(
            "firecrawl",
            token_reader=lambda: "nous-token",
        )

    assert result is not None
    assert result.gateway_origin == "https://firecrawl-gateway.nousresearch.com"
    assert result.nous_user_token == "nous-token"
    assert result.managed_mode is True


def test_resolve_managed_tool_gateway_uses_vendor_specific_override():
    with patch.dict(
        os.environ,
        {
            "BROWSER_USE_GATEWAY_URL": "http://browser-use-gateway.localhost:3009/",
        },
        clear=False,
    ), patch.object(managed_tool_gateway, "managed_nous_tools_enabled", return_value=True):
        result = resolve_managed_tool_gateway(
            "browser-use",
            token_reader=lambda: "nous-token",
        )

    assert result is not None
    assert result.gateway_origin == "http://browser-use-gateway.localhost:3009"


def test_resolve_managed_tool_gateway_is_inactive_without_nous_token():
    with patch.dict(
        os.environ,
        {
            "TOOL_GATEWAY_DOMAIN": "nousresearch.com",
        },
        clear=False,
    ), patch.object(managed_tool_gateway, "managed_nous_tools_enabled", return_value=True):
        result = resolve_managed_tool_gateway(
            "firecrawl",
            token_reader=lambda: None,
        )

    assert result is None


def test_resolve_managed_tool_gateway_is_disabled_without_subscription():
    with patch.dict(os.environ, {"TOOL_GATEWAY_DOMAIN": "nousresearch.com"}, clear=False), \
         patch.object(managed_tool_gateway, "managed_nous_tools_enabled", return_value=False):
        result = resolve_managed_tool_gateway(
            "firecrawl",
            token_reader=lambda: "nous-token",
        )

    assert result is None


def test_read_nous_access_token_refreshes_expiring_cached_token(tmp_path, monkeypatch):
    monkeypatch.delenv("TOOL_GATEWAY_USER_TOKEN", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    expires_at = (datetime.now(UTC) + timedelta(seconds=30)).isoformat()
    (tmp_path / "auth.json").write_text(json.dumps({
        "providers": {
            "nous": {
                "access_token": "stale-token",
                "refresh_token": "refresh-token",
                "expires_at": expires_at,
            }
        }
    }))
    monkeypatch.setattr(
        "hermes_cli.auth.resolve_nous_access_token",
        lambda **_kwargs: "fresh-token",
    )

    assert managed_tool_gateway.read_nous_access_token() == "fresh-token"


def _jwt(exp_offset_seconds):
    claims = json.dumps({"exp": int(time.time()) + exp_offset_seconds}).encode()
    return "h." + base64.urlsafe_b64encode(claims).decode().rstrip("=") + ".s"


def _refresh_fails(**_kwargs):
    raise RuntimeError("portal unreachable")


@pytest.mark.parametrize("held, expires_in, override, refused, resolver, expected", [
    pytest.param(_jwt(-60), 3600, None, False, _refresh_fails, None, id="expired-jwt-stored-expiry-ahead"),
    pytest.param("old-token", -30, None, False, _refresh_fails, None, id="expired-and-refresh-fails"),
    pytest.param(None, 0, _jwt(-60), False, None, None, id="expired-jwt-override"),
    pytest.param(None, 0, "custom-endpoint-token", False, None, "custom-endpoint-token", id="opaque-override"),
    pytest.param("held-token", 3600, None, True,
                 lambda **kw: "fresh-token" if kw["stale_access_token"] == "held-token" else "held-token",
                 "fresh-token", id="refused-bearer-forces-refresh"),
])
def test_a_dead_bearer_is_never_returned(tmp_path, monkeypatch, held, expires_in, override, refused, resolver, expected):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    if override:
        monkeypatch.setenv("TOOL_GATEWAY_USER_TOKEN", override)
    else:
        monkeypatch.delenv("TOOL_GATEWAY_USER_TOKEN", raising=False)
    if held:
        expires_at = (datetime.now(UTC) + timedelta(seconds=expires_in)).isoformat()
        (tmp_path / "auth.json").write_text(json.dumps({"providers": {"nous": {
            "access_token": held, "refresh_token": "refresh-token", "expires_at": expires_at}}}))
    if resolver:
        monkeypatch.setattr("hermes_cli.auth.resolve_nous_access_token", resolver)
    if refused:
        managed_tool_gateway.reject_nous_access_token(held)

    assert managed_tool_gateway.read_nous_access_token() == expected


def test_is_managed_tool_gateway_ready_skips_refresh_for_expired_cached_token(tmp_path, monkeypatch):
    monkeypatch.delenv("TOOL_GATEWAY_USER_TOKEN", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    expired_at = (datetime.now(UTC) - timedelta(seconds=30)).isoformat()
    (tmp_path / "auth.json").write_text(json.dumps({
        "providers": {
            "nous": {
                "access_token": "expired-token",
                "refresh_token": "refresh-token",
                "expires_at": expired_at,
            }
        }
    }))
    refresh_calls = []

    def _record_refresh(*, refresh_skew_seconds=120, **_kwargs):
        refresh_calls.append(refresh_skew_seconds)
        return "fresh-token"

    monkeypatch.setattr(
        "hermes_cli.auth.resolve_nous_access_token",
        _record_refresh,
    )

    with patch.dict(
        os.environ,
        {"TOOL_GATEWAY_DOMAIN": "nousresearch.com"},
        clear=False,
    ), patch.object(managed_tool_gateway, "managed_nous_tools_enabled", return_value=True):
        assert is_managed_tool_gateway_ready("modal") is True

    assert refresh_calls == []


def test_connector_gateway_origin_pins_the_deployed_connectors_host():
    # The connectors API is its own deployment on its own canonical host, so
    # the default resolution must not land on the media/vendor origin.
    with patch.dict(
        os.environ,
        {"TOOL_GATEWAY_DOMAIN": "nousresearch.com", "TOOL_GATEWAY_SCHEME": "https"},
        clear=False,
    ):
        os.environ.pop("CONNECTOR_GATEWAY_URL", None)
        assert managed_gateway_auth.connector_gateway_origin() == (
            "https://connector-gateway.nousresearch.com"
        )

def test_tool_gateway_origin_honors_the_harness_override():
    # TOOL_GATEWAY_URL pins the full media origin (the e2e harness sets it to a
    # loopback gateway), and the bearer gate must accept exactly that origin.
    with patch.dict(os.environ, {"TOOL_GATEWAY_URL": "http://127.0.0.1:3009/"}, clear=False):
        os.environ.pop("CONNECTOR_GATEWAY_URL", None)
        assert managed_gateway_auth.build_vendor_gateway_url("tool") == "http://127.0.0.1:3009"
        assert managed_gateway_auth.is_managed_nous_gateway_url(
            "http://127.0.0.1:3009/api/vendorx/generations"
        )
        assert not managed_gateway_auth.is_managed_nous_gateway_url(
            "https://tools.nousresearch.com/api/vendorx/generations"
        )

def test_connector_gateway_origin_honors_its_own_override():
    # CONNECTOR_GATEWAY_URL is the connectors host's own key: it moves the
    # connectors origin without touching the media origin, and the bearer gate
    # accepts the overridden origin.
    with patch.dict(
        os.environ,
        {
            "CONNECTOR_GATEWAY_URL": "http://127.0.0.1:3009/",
            "TOOL_GATEWAY_DOMAIN": "nousresearch.com",
        },
        clear=False,
    ):
        os.environ.pop("TOOL_GATEWAY_URL", None)
        assert managed_gateway_auth.connector_gateway_origin() == "http://127.0.0.1:3009"
        assert managed_gateway_auth.build_vendor_gateway_url("tool") == (
            "https://tool-gateway.nousresearch.com"
        )
        assert managed_gateway_auth.is_managed_nous_gateway_url(
            "http://127.0.0.1:3009/v1/connectors/search"
        )

def test_default_bearer_gate_accepts_both_deployed_hosts_only():
    # Exact (scheme, netloc) equality against each deployed origin. Both
    # first-party hosts are in; the retired `tools.` host, subdomain cousins,
    # and scheme downgrades are all out.
    with patch.dict(
        os.environ,
        {"TOOL_GATEWAY_DOMAIN": "nousresearch.com", "TOOL_GATEWAY_SCHEME": "https"},
        clear=False,
    ):
        os.environ.pop("TOOL_GATEWAY_URL", None)
        os.environ.pop("CONNECTOR_GATEWAY_URL", None)
        for trusted in (
            "https://connector-gateway.nousresearch.com/v1/connectors/execute",
            "https://tool-gateway.nousresearch.com/api/vendorx/generations",
        ):
            assert managed_gateway_auth.is_managed_nous_gateway_url(trusted)
        for untrusted in (
            "https://tools.nousresearch.com/v1/connectors/execute",
            "https://evil-connector-gateway.nousresearch.com.attacker.dev/v1/connectors",
            "https://connector-gateway.nousresearch.com.attacker.dev/v1/connectors",
            "http://connector-gateway.nousresearch.com/v1/connectors",
            "http://tool-gateway.nousresearch.com/api/vendorx/generations",
        ):
            assert not managed_gateway_auth.is_managed_nous_gateway_url(untrusted)


def test_read_nous_provider_state_falls_back_to_global_root_for_share_auth_profiles(tmp_path, monkeypatch):
    # A profile created with ``share_auth`` has no auth.json of its own; it signs in with the
    # root identity. The connector gate must see that identity, or manage_connections vanishes
    # from the profile's tool list while every other credential reader still works.
    root = tmp_path / ".hermes"
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {"nous": {"auth_method": "anonymous", "access_token": "tok"}},
    }))
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    import hermes_constants
    from hermes_cli import auth as auth_mod

    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: root)
    monkeypatch.setattr(auth_mod, "get_hermes_home", lambda: profile)
    monkeypatch.setattr(auth_mod, "_global_auth_store_cache", None)
    monkeypatch.setattr(auth_mod, "_auth_file_path", lambda: profile / "auth.json")

    state = managed_tool_gateway._read_nous_provider_state()

    assert state is not None
    assert state["auth_method"] == "anonymous"


@pytest.fixture
def refresh(tmp_path, monkeypatch):
    """A signed-out Hermes home with the portal token refresh replaced by a double."""
    monkeypatch.delenv("TOOL_GATEWAY_USER_TOKEN", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with patch("hermes_cli.auth.resolve_nous_access_token") as double:
        yield double


@pytest.fixture
def signed_in(tmp_path, refresh):
    """Store a Nous sign-in whose token expires in the given number of seconds."""

    def _store(expires_in, **state):
        expires_at = (datetime.now(UTC) + timedelta(seconds=expires_in)).isoformat()
        nous = {"access_token": " cached-token ", "expires_at": expires_at, **state}
        (tmp_path / "auth.json").write_text(json.dumps({"providers": {"nous": nous}}))

    return _store


def test_a_valid_cached_token_is_used_without_a_refresh(signed_in, refresh):
    signed_in(expires_in=3600)
    assert managed_tool_gateway.read_nous_access_token() == "cached-token"
    refresh.assert_not_called()


@pytest.mark.parametrize("outcome", [None, "   ", 42, RuntimeError("portal unreachable")])
def test_a_failed_refresh_keeps_the_cached_token(signed_in, refresh, outcome):
    signed_in(expires_in=30)
    refresh.side_effect = [outcome]
    assert managed_tool_gateway.read_nous_access_token() == "cached-token"
    refresh.assert_called_once()
    assert refresh.call_args.kwargs["refresh_skew_seconds"] == 120


def test_without_a_nous_identity_nothing_is_refreshed(refresh):
    assert managed_tool_gateway.read_nous_access_token() is None
    assert managed_tool_gateway.peek_nous_access_token() is None
    refresh.assert_not_called()


@pytest.mark.parametrize("identity,exchanged", [
    ([None], None),
    ([RuntimeError("mint failed")], None),
    ([{"auth_method": "anonymous"}], RuntimeError("exchange failed")),
    ([{"auth_method": "anonymous"}], "   "),
])
def test_a_dead_guest_token_is_not_handed_out_when_replacing_it_fails(signed_in, refresh, identity, exchanged):
    signed_in(expires_in=-30, auth_method="anonymous", anon_token="anon_dead")
    refresh.side_effect = [AnonCredentialDead("retired", code="anon_credential_dead"), exchanged]
    with patch("hermes_cli.anon_auth.guest_allowed", return_value=True), \
         patch("hermes_cli.anon_auth.clear_dead_guest") as retire, \
         patch("hermes_cli.anon_auth.ensure_portal_identity", side_effect=identity) as mint:
        assert managed_tool_gateway.read_nous_access_token() is None
    retire.assert_called_once_with("anon_credential_dead", dead_token="anon_dead")
    mint.assert_called_once_with(explicit=True)


@pytest.mark.parametrize("env,origin", [
    ({}, "https://firecrawl-gateway.nousresearch.com"),
    ({"FIRECRAWL_GATEWAY_URL": "  ", "TOOL_GATEWAY_DOMAIN": " ", "TOOL_GATEWAY_SCHEME": " "},
     "https://firecrawl-gateway.nousresearch.com"),
    ({"TOOL_GATEWAY_DOMAIN": " /internal.test/ ", "TOOL_GATEWAY_SCHEME": " HTTP "},
     "http://firecrawl-gateway.internal.test"),
])
def test_gateway_url_tolerates_blank_and_padded_overrides(monkeypatch, env, origin):
    for name in ("FIRECRAWL_GATEWAY_URL", "TOOL_GATEWAY_DOMAIN", "TOOL_GATEWAY_SCHEME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert managed_tool_gateway.build_vendor_gateway_url("firecrawl") == origin


def test_gateway_url_refuses_an_unsupported_scheme(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_GATEWAY_URL", raising=False)
    monkeypatch.setenv("TOOL_GATEWAY_SCHEME", "ftp")
    with pytest.raises(ValueError, match="TOOL_GATEWAY_SCHEME"):
        managed_tool_gateway.build_vendor_gateway_url("firecrawl")


def _origin(vendor):
    return f"https://{vendor}-gateway.example.test"


def test_bearer_is_read_fresh_for_every_request():
    tokens = iter(["first-token", " second-token "])
    for expected in ("Bearer first-token", "Bearer second-token"):
        headers = managed_gateway_auth.managed_gateway_auth_headers(
            "https://tool-gateway.example.test/api/vendorx", _origin, lambda: next(tokens))
        assert headers["Authorization"] == expected


@pytest.mark.parametrize("url,gateway_builder", [
    ("https://attacker.test/api/vendorx", _origin),
    ("https://tool-gateway.example.test/api/vendorx", lambda _vendor: "https://[broken"),
    ("   ", _origin),
    (None, _origin),
])
def test_no_bearer_leaves_for_an_address_off_the_gateway(url, gateway_builder):
    read_token = patch.object(managed_gateway_auth, "read_nous_access_token", return_value="nous-token")
    with read_token as reader:
        assert managed_gateway_auth.managed_gateway_auth_headers(url, gateway_builder) == {}
    reader.assert_not_called()


@pytest.mark.parametrize("token", [None, "   ", 42])
def test_no_auth_header_without_a_usable_token(token):
    assert managed_gateway_auth.managed_gateway_auth_headers(
        "https://tool-gateway.example.test/api/vendorx", _origin, lambda: token) == {}
