"""Tests for the BasicAuthProvider plugin (username/password, scrypt, signed
tokens).

Loads the plugin module directly (it's a bundled backend plugin, not on the
import path as a package) and exercises the provider behaviour + the
``register(ctx)`` entry point's config/env resolution and skip reasons.
"""

from __future__ import annotations

import base64
import secrets
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import plugins.dashboard_auth._shared as dashboard_auth_shared
import plugins.dashboard_auth.basic as basic_plugin
from hermes_cli.dashboard_auth import (
    InvalidCredentialsError,
    RefreshExpiredError,
    clear_providers,
    get_provider,
)


@pytest.fixture(scope="module")
def basic():
    return basic_plugin


@pytest.fixture(autouse=True)
def _clear_basic_env(monkeypatch):
    for var in (
        "HERMES_DASHBOARD_BASIC_AUTH_USERNAME",
        "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD",
        "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH",
        "HERMES_DASHBOARD_BASIC_AUTH_SECRET",
        "HERMES_DASHBOARD_BASIC_AUTH_TTL_SECONDS",
        # short aliases
        "HERMES_DASHBOARD_USER",
        "HERMES_DASHBOARD_PASSWORD",
        "HERMES_DASHBOARD_PASSWORD_HASH",
        "HERMES_DASHBOARD_SECRET",
        "HERMES_DASHBOARD_TTL_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(dashboard_auth_shared, "_PROCESS_FALLBACK_SECRETS", {})
    monkeypatch.setattr(dashboard_auth_shared, "_PROCESS_UNSAVED_REVOCATIONS", {})


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


class TestPasswordHashing:

    def test_malformed_hash_returns_false(self, basic):
        assert not basic._verify_password("x", "not-a-valid-hash")
        assert not basic._verify_password("x", "bcrypt$wrong$scheme")

    def test_two_hashes_of_same_password_differ(self, basic):
        # Distinct random salts → distinct encoded hashes.
        assert basic.hash_password("pw") != basic.hash_password("pw")

    def test_loading_hashes_nothing_and_an_unknown_user_still_costs_one_equal_derivation(self, basic, monkeypatch):
        """Every served profile imports this module at gateway start, whether or not a login is configured."""
        import hashlib
        import importlib.util

        costs = []
        real = hashlib.scrypt
        monkeypatch.setattr(hashlib, "scrypt", lambda pw, **kw: costs.append(
            (kw["n"], kw["r"], kw["p"], len(kw["salt"]), kw["dklen"])) or real(pw, **kw))
        spec = importlib.util.spec_from_file_location("basic_auth_fresh_copy", basic.__file__)
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        assert costs == []

        provider = fresh.BasicAuthProvider(
            username="admin", password_hash=fresh.hash_password("hunter2"), secret=secrets.token_bytes(32))
        costs.clear()
        for username in ("admin", "nobody"):
            with pytest.raises(InvalidCredentialsError):
                provider.complete_password_login(username=username, password="wrong")
        assert len(costs) == 2 and costs[0] == costs[1]


# ---------------------------------------------------------------------------
# Provider behaviour
# ---------------------------------------------------------------------------


class TestProvider:
    def _make(self, basic, **kw):
        h = basic.hash_password("hunter2")
        return basic.BasicAuthProvider(
            username="admin",
            password_hash=h,
            secret=secrets.token_bytes(32),
            **kw,
        )


    def test_login_mints_session(self, basic):
        p = self._make(basic)
        s = p.complete_password_login(username="admin", password="hunter2")
        assert s.user_id == "admin"
        assert s.provider == "basic"
        assert s.access_token and s.refresh_token

    def test_bad_credentials_raise(self, basic):
        p = self._make(basic)
        for u, pw in [("admin", "wrong"), ("ghost", "hunter2"), ("", "")]:
            with pytest.raises(InvalidCredentialsError):
                p.complete_password_login(username=u, password=pw)

    def test_verify_round_trips_and_rejects_tamper(self, basic):
        p = self._make(basic)
        s = p.complete_password_login(username="admin", password="hunter2")
        assert p.verify_session(access_token=s.access_token) is not None
        assert p.verify_session(access_token="garbage") is None

    def test_access_token_not_accepted_as_refresh(self, basic):
        p = self._make(basic)
        s = p.complete_password_login(username="admin", password="hunter2")
        # A refresh token must not verify as an access token and vice
        # versa — the ``kind`` claim is enforced.
        assert p.verify_session(access_token=s.refresh_token) is None
        with pytest.raises(RefreshExpiredError):
            p.refresh_session(refresh_token=s.access_token)


    def test_sessions_minted_in_one_second_get_their_own_tokens(self, basic, monkeypatch):
        # A listener that drops a session's tokens (the Webapp's sign-out) must not see them come
        # back from a later login or refresh, even one in the same second.
        monkeypatch.setattr(basic, "time", SimpleNamespace(time=lambda: 1_700_000_000))
        p = self._make(basic)
        first = p.complete_password_login(username="admin", password="hunter2")
        second = p.complete_password_login(username="admin", password="hunter2")
        renewed = p.refresh_session(refresh_token=first.refresh_token)
        sessions = (first, second, renewed)
        assert len({s.access_token for s in sessions}) == len({s.refresh_token for s in sessions}) == 3
        assert all(p.verify_session(access_token=s.access_token) is not None for s in sessions)

    def test_cross_secret_token_does_not_verify(self, basic):
        p1 = self._make(basic)
        p2 = self._make(basic)  # different random secret
        s = p1.complete_password_login(username="admin", password="hunter2")
        assert p2.verify_session(access_token=s.access_token) is None


    def test_oauth_methods_raise_not_implemented(self, basic):
        p = self._make(basic)
        with pytest.raises(NotImplementedError):
            p.start_login(redirect_uri="https://x/auth/callback")
        with pytest.raises(NotImplementedError):
            p.complete_login(
                code="c", state="s", code_verifier="v", redirect_uri="r"
            )

    def test_construction_validates_inputs(self, basic):
        good_hash = basic.hash_password("pw")
        with pytest.raises(ValueError):
            basic.BasicAuthProvider(
                username="", password_hash=good_hash, secret=b"x" * 32
            )
        with pytest.raises(ValueError):
            basic.BasicAuthProvider(
                username="admin", password_hash="", secret=b"x" * 32
            )
        with pytest.raises(ValueError):
            basic.BasicAuthProvider(
                username="admin", password_hash=good_hash, secret=b"short"
            )


# ---------------------------------------------------------------------------
# register() entry point — config/env resolution + skip reasons
# ---------------------------------------------------------------------------


class TestRegister:
    def test_skips_when_no_username(self, basic, monkeypatch):
        monkeypatch.setattr(basic, "_load_config_basic_auth_section", dict)
        ctx = MagicMock()
        basic.register(ctx)
        ctx.register_dashboard_auth_provider.assert_not_called()
        assert "username" in basic.LAST_SKIP_REASON


    def test_registers_with_env_plaintext_password(self, basic, monkeypatch):
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "admin")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "hunter2")
        monkeypatch.setattr(basic, "_load_config_basic_auth_section", dict)
        ctx = MagicMock()
        basic.register(ctx)
        ctx.register_dashboard_auth_provider.assert_called_once()
        provider = ctx.register_dashboard_auth_provider.call_args.args[0]
        assert isinstance(provider, basic.BasicAuthProvider)
        # Round-trips: the registered provider authenticates the env creds.
        s = provider.complete_password_login(username="admin", password="hunter2")
        assert s.user_id == "admin"
        assert basic.LAST_SKIP_REASON == ""

    def test_registers_with_short_env_aliases(self, basic, monkeypatch):
        """steipete: HERMES_DASHBOARD_USER/PASSWORD (etc.) should work."""
        monkeypatch.setenv("HERMES_DASHBOARD_USER", "admin")
        monkeypatch.setenv("HERMES_DASHBOARD_PASSWORD", "hunter2")
        monkeypatch.setattr(basic, "_load_config_basic_auth_section", lambda: {})
        ctx = MagicMock()
        basic.register(ctx)
        ctx.register_dashboard_auth_provider.assert_called_once()
        provider = ctx.register_dashboard_auth_provider.call_args.args[0]
        s = provider.complete_password_login(username="admin", password="hunter2")
        assert s.user_id == "admin"
        assert basic.LAST_SKIP_REASON == ""

    def test_long_env_name_beats_short_alias(self, basic, monkeypatch):
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "long-user")
        monkeypatch.setenv("HERMES_DASHBOARD_USER", "short-user")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "long-pw")
        monkeypatch.setenv("HERMES_DASHBOARD_PASSWORD", "short-pw")
        monkeypatch.setattr(basic, "_load_config_basic_auth_section", lambda: {})
        ctx = MagicMock()
        basic.register(ctx)
        provider = ctx.register_dashboard_auth_provider.call_args.args[0]
        s = provider.complete_password_login(username="long-user", password="long-pw")
        assert s.user_id == "long-user"
        with pytest.raises(InvalidCredentialsError):
            provider.complete_password_login(username="short-user", password="short-pw")

    def test_short_env_password_overrides_config_hash(self, basic, monkeypatch):
        cfg_hash = basic.hash_password("config-pw")
        monkeypatch.setattr(
            basic,
            "_load_config_basic_auth_section",
            lambda: {"username": "admin", "password_hash": cfg_hash},
        )
        monkeypatch.setenv("HERMES_DASHBOARD_PASSWORD", "env-short-pw")
        ctx = MagicMock()
        basic.register(ctx)
        provider = ctx.register_dashboard_auth_provider.call_args.args[0]
        assert provider.complete_password_login(
            username="admin", password="env-short-pw"
        )
        with pytest.raises(InvalidCredentialsError):
            provider.complete_password_login(username="admin", password="config-pw")


    def test_env_password_overrides_config(self, basic, monkeypatch):
        cfg_hash = basic.hash_password("config-pw")
        monkeypatch.setattr(
            basic,
            "_load_config_basic_auth_section",
            lambda: {"username": "admin", "password_hash": cfg_hash},
        )
        # Env plaintext should win over the config hash.
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "env-pw")
        ctx = MagicMock()
        basic.register(ctx)
        provider = ctx.register_dashboard_auth_provider.call_args.args[0]
        # env password works ...
        assert provider.complete_password_login(
            username="admin", password="env-pw"
        )
        # ... and the config password no longer does.
        with pytest.raises(InvalidCredentialsError):
            provider.complete_password_login(username="admin", password="config-pw")

    def test_explicit_secret_makes_sessions_portable(self, basic, monkeypatch):
        # Two providers built from the SAME explicit secret accept each
        # other's tokens (the restart-/multi-worker-survival contract).
        shared = secrets.token_bytes(32).hex()
        monkeypatch.setattr(basic, "_load_config_basic_auth_section", dict)
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "admin")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "hunter2")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_SECRET", shared)

        ctx1, ctx2 = MagicMock(), MagicMock()
        basic.register(ctx1)
        basic.register(ctx2)
        p1 = ctx1.register_dashboard_auth_provider.call_args.args[0]
        p2 = ctx2.register_dashboard_auth_provider.call_args.args[0]
        s = p1.complete_password_login(username="admin", password="hunter2")
        assert p2.verify_session(access_token=s.access_token) is not None

    def test_rediscovery_without_secret_keeps_sessions(self, basic, monkeypatch):
        # Plugin re-discovery runs register() again in the same process; with no secret
        # configured the per-process key must survive it, or every session is dropped.
        monkeypatch.setattr(basic, "_load_config_basic_auth_section", dict)
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "admin")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "hunter2")

        ctx1, ctx2 = MagicMock(), MagicMock()
        basic.register(ctx1)
        p1 = ctx1.register_dashboard_auth_provider.call_args.args[0]
        s = p1.complete_password_login(username="admin", password="hunter2")
        basic.register(ctx2)
        p2 = ctx2.register_dashboard_auth_provider.call_args.args[0]
        assert p2.verify_session(access_token=s.access_token) is not None
        assert p2.refresh_session(refresh_token=s.refresh_token).user_id == "admin"

    def test_forced_discover_plugins_without_secret_keeps_sessions(self, tmp_path, monkeypatch):
        # Real forced re-discovery evicts and re-execs ``hermes_plugins.dashboard_auth__basic``.
        # The fallback signing key must survive module eviction, not just a second register() call.
        import hermes_cli.plugins as plugins_mod

        home = tmp_path / "hermes"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "admin")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "hunter2")
        clear_providers()
        try:
            with patch.object(plugins_mod, "_plugin_manager", None):
                plugins_mod.discover_plugins(force=True)
                p1 = get_provider("basic")
                assert p1 is not None
                mod1 = sys.modules[type(p1).__module__]
                s = p1.complete_password_login(username="admin", password="hunter2")

                plugins_mod.discover_plugins(force=True)
                p2 = get_provider("basic")
                assert p2 is not None and p2 is not p1
                mod2 = sys.modules[type(p2).__module__]
                assert mod2 is not mod1  # proves _load_directory_module evicted and re-executed it
                assert p2.verify_session(access_token=s.access_token) is not None
                assert p2.refresh_session(refresh_token=s.refresh_token).user_id == "admin"
        finally:
            clear_providers()

    def test_forced_discover_plugins_preserves_unsaved_logout_after_write_failure(self, tmp_path, monkeypatch):
        # If saving the revocation file fails (e.g. disk full / read-only), forced re-discovery
        # keeps the same fallback signing key, so the unsaved logout must survive provider
        # replacement and keep both access and refresh tokens rejected.
        import hermes_cli.plugins as plugins_mod

        home = tmp_path / "hermes"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "admin")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "hunter2")
        clear_providers()
        try:
            with patch.object(plugins_mod, "_plugin_manager", None):
                plugins_mod.discover_plugins(force=True)
                p1 = get_provider("basic")
                assert p1 is not None
                mod1 = sys.modules[type(p1).__module__]
                logged_out = p1.complete_password_login(username="admin", password="hunter2")
                kept = p1.complete_password_login(username="admin", password="hunter2")

                def _fail_write(*_args, **_kwargs):
                    raise OSError("read-only filesystem")

                monkeypatch.setattr(mod1, "atomic_json_write", _fail_write)
                p1.revoke_session(refresh_token=logged_out.refresh_token)
                revoked_file = home / basic_plugin._REVOKED_PATH
                assert not revoked_file.exists()

                plugins_mod.discover_plugins(force=True)
                p2 = get_provider("basic")
                assert p2 is not None and p2 is not p1
                mod2 = sys.modules[type(p2).__module__]
                assert mod2 is not mod1
                assert p2.verify_session(access_token=logged_out.access_token) is None
                with pytest.raises(RefreshExpiredError):
                    p2.refresh_session(refresh_token=logged_out.refresh_token)
                assert p2.verify_session(access_token=kept.access_token) is not None

                # Once disk writes succeed again, the earlier unsaved logout is flushed to disk too.
                p2.revoke_session(refresh_token=kept.refresh_token)
                assert revoked_file.exists()
                assert all(
                    store.snapshot(0) == {}
                    for store in dashboard_auth_shared._PROCESS_UNSAVED_REVOCATIONS.values()
                )
                monkeypatch.setattr(dashboard_auth_shared, "_PROCESS_UNSAVED_REVOCATIONS", {})
                plugins_mod.discover_plugins(force=True)
                p3 = get_provider("basic")
                assert p3 is not None
                assert p3.verify_session(access_token=logged_out.access_token) is None
                assert p3.verify_session(access_token=kept.access_token) is None
        finally:
            clear_providers()

    def test_fallback_key_is_per_home(self, basic, monkeypatch, tmp_path):
        keys = {}
        for name in ("a", "b", "a"):
            monkeypatch.setenv("HERMES_HOME", str(tmp_path / name))
            keys.setdefault(name, basic._resolve_secret({}))
            assert basic._resolve_secret({}) == keys[name]
        assert keys["a"] != keys["b"]

    def test_configured_secret_wins_and_rotates_on_rediscovery(self, basic, monkeypatch):
        cfg = {}
        monkeypatch.setattr(basic, "_load_config_basic_auth_section", lambda: cfg)
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "admin")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "hunter2")
        cfg_key, env_key = secrets.token_bytes(32), secrets.token_bytes(32)

        def register_and_login():
            ctx = MagicMock()
            basic.register(ctx)
            provider = ctx.register_dashboard_auth_provider.call_args.args[0]
            return provider, provider.complete_password_login(username="admin", password="hunter2")

        _, old = register_and_login()  # random fallback key
        for set_secret, expected in (
            (lambda: cfg.update(secret=base64.b64encode(cfg_key).decode()), cfg_key),
            (lambda: monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_SECRET", base64.b64encode(env_key).decode()),
             env_key),  # env wins over config
        ):
            set_secret()
            assert basic._resolve_secret(cfg) == expected
            provider, new = register_and_login()
            assert provider.verify_session(access_token=old.access_token) is None
            with pytest.raises(RefreshExpiredError):
                provider.refresh_session(refresh_token=old.refresh_token)
            old = new
