"""Tests for the profile-scoped credential primitive (Workstream A / Phase 2)."""
import pytest

from agent import secret_scope as ss
from hermes_constants import hermes_home_key
from hermes_cli import profile_env


@pytest.fixture(autouse=True)
def _reset_multiplex():
    """Ensure each test starts and ends with multiplexing off (it's a global)."""
    ss.set_multiplex_active(False)
    yield
    ss.set_multiplex_active(False)


class TestMultiplexInactiveBackwardCompat:
    """Default deployment: get_secret transparently reads os.environ."""

    def test_reads_environ(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        assert ss.get_secret("ANTHROPIC_API_KEY") == "sk-test"

    def test_missing_returns_default(self, monkeypatch):
        monkeypatch.delenv("NOPE_KEY", raising=False)
        assert ss.get_secret("NOPE_KEY") is None
        assert ss.get_secret("NOPE_KEY", "fallback") == "fallback"


class TestMultiplexActiveFailClosed:
    """Multiplex on: an unscoped secret read raises instead of leaking."""

    def test_unscoped_read_raises(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-leaky")
        ss.set_multiplex_active(True)
        with pytest.raises(ss.UnscopedSecretError):
            ss.get_secret("ANTHROPIC_API_KEY")


    def test_scoped_missing_key_returns_default_not_environ(self, monkeypatch):
        # Even though the value exists in os.environ, a scope is authoritative:
        # an absent scope key must NOT fall through to the (cross-profile) env.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-other-profile")
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"ANTHROPIC_API_KEY": "sk-mine"})
        try:
            assert ss.get_secret("OPENAI_API_KEY") is None
            assert ss.get_secret("OPENAI_API_KEY", "d") == "d"
        finally:
            ss.reset_secret_scope(token)




class TestScopedSingleProfile:
    """Multiplex OFF with a scope installed: the scope is an overlay, not a
    blindfold. The cron scheduler installs a ``<home>/.env`` scope around every
    job unconditionally, and single-profile deployments legitimately supply
    credentials via the process environment only (systemd ``Environment=``,
    ``pass-cli run`` / ``op run`` wrappers) — those must keep resolving."""

    def test_scope_hit_wins_over_environ(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-environ")
        token = ss.set_secret_scope({"ANTHROPIC_API_KEY": "sk-from-env-file"})
        try:
            assert ss.get_secret("ANTHROPIC_API_KEY") == "sk-from-env-file"
        finally:
            ss.reset_secret_scope(token)


    def test_scope_miss_absent_everywhere_returns_default(self, monkeypatch):
        monkeypatch.delenv("NOPE_KEY", raising=False)
        token = ss.set_secret_scope({})
        try:
            assert ss.get_secret("NOPE_KEY") is None
            assert ss.get_secret("NOPE_KEY", "d") == "d"
        finally:
            ss.reset_secret_scope(token)


class TestRoutedForeignHomeScope:
    """Multiplex OFF but the bound scope serves a DIFFERENT home (routed profile:
    dashboard/desktop backend, per-profile cron ticker). os.environ is the LAUNCH
    profile's env there, so a scoped miss must fail closed exactly like multiplex —
    the .env-overlay fallthrough is only safe when the scope's home IS ours."""

    def test_scoped_miss_under_foreign_home_returns_default(self, monkeypatch, tmp_path):
        from hermes_constants import set_hermes_home_override, reset_hermes_home_override

        monkeypatch.setenv("OPENAI_API_KEY", "sk-launch-profile")
        home_token = set_hermes_home_override(str(tmp_path / "other-profile"))
        token = ss.set_secret_scope({})
        try:
            assert ss.serves_routed_profile() is True
            assert ss.get_secret("OPENAI_API_KEY") is None
            assert ss.get_secret("OPENAI_API_KEY", "d") == "d"
        finally:
            ss.reset_secret_scope(token)
            reset_hermes_home_override(home_token)

    def test_scoped_miss_under_own_home_keeps_env_overlay(self, monkeypatch, tmp_path):
        """The deliberate single-profile overlay: a scope bound for the process's
        own home still falls through to os.environ (systemd / op run credentials)."""
        from hermes_constants import get_process_hermes_home, set_hermes_home_override, reset_hermes_home_override

        monkeypatch.setenv("OPENAI_API_KEY", "sk-own-env")
        home_token = set_hermes_home_override(str(get_process_hermes_home()))
        token = ss.set_secret_scope({})
        try:
            assert ss.serves_routed_profile() is False
            assert ss.get_secret("OPENAI_API_KEY") == "sk-own-env"
        finally:
            ss.reset_secret_scope(token)
            reset_hermes_home_override(home_token)

    def test_scope_hit_under_foreign_home_still_wins(self, monkeypatch, tmp_path):
        """A scoped hit is unaffected: only the miss branch changes."""
        from hermes_constants import set_hermes_home_override, reset_hermes_home_override

        monkeypatch.setenv("OPENAI_API_KEY", "sk-launch-profile")
        home_token = set_hermes_home_override(str(tmp_path / "other-profile"))
        token = ss.set_secret_scope({"OPENAI_API_KEY": "sk-served-profile"})
        try:
            assert ss.get_secret("OPENAI_API_KEY") == "sk-served-profile"
        finally:
            ss.reset_secret_scope(token)
            reset_hermes_home_override(home_token)

    def test_stamped_foreign_scope_miss_fails_closed_without_override(self, monkeypatch, tmp_path):
        """The kanban/MCP shape: a foreign-home scope bound WITHOUT the HERMES_HOME
        override (deliberate — those paths need the dispatcher's policy reads).
        The profile_home stamp makes serves_routed_profile see it anyway."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-launch-profile")
        token = ss.set_secret_scope({}, profile_home=str(tmp_path / "other-profile"))
        try:
            assert ss.serves_routed_profile() is True
            assert ss.get_secret("OPENAI_API_KEY") is None
            assert ss.get_secret("OPENAI_API_KEY", "d") == "d"
        finally:
            ss.reset_secret_scope(token)

    def test_stamped_own_home_scope_keeps_env_overlay(self, monkeypatch):
        """A scope stamped with the process's own home is not routed: env
        fallthrough stays, matching launch_secret_scope's documented precedence."""
        from hermes_constants import get_process_hermes_home

        monkeypatch.setenv("OPENAI_API_KEY", "sk-own-env")
        token = ss.set_secret_scope({}, profile_home=str(get_process_hermes_home()))
        try:
            assert ss.serves_routed_profile() is False
            assert ss.get_secret("OPENAI_API_KEY") == "sk-own-env"
        finally:
            ss.reset_secret_scope(token)

    def test_profile_runtime_scope_binds_foreign_home_e2e(self, monkeypatch, tmp_path):
        """End to end through the real binder: ``_profile_runtime_scope`` (the same
        guard the desktop backend and routed turns use) installs the home override +
        secret scope together. Inside it, a miss must not borrow launch env, while
        the foreign profile's own .env resolves and the adapter-facing reader agrees."""
        from gateway.platforms._shared import get_scoped_secret
        from gateway.run import _profile_runtime_scope

        foreign = tmp_path / "profiles" / "team_b"
        foreign.mkdir(parents=True)
        (foreign / ".env").write_text("TEAM_B_KEY=from-b\n", encoding="utf-8")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-launch-profile")

        with _profile_runtime_scope(foreign, hydrate_secrets=False):
            assert ss.serves_routed_profile() is True
            assert ss.get_secret("OPENAI_API_KEY") is None
            assert ss.get_secret("TEAM_B_KEY") == "from-b"
            # The reader adapters actually call takes the same fail-closed path.
            assert get_scoped_secret("OPENAI_API_KEY") is None

    def test_worker_profile_scope_fails_closed_on_a_scoped_miss_e2e(self, monkeypatch, tmp_path):
        """The kanban spawn-env build binds the assignee's whole scope. The profile_home stamp
        must make scoped misses fail closed, or the dispatcher's env leaks into B's worker env."""
        from hermes_cli.kanban_db_dispatch import _worker_profile_scope

        foreign = tmp_path / "profiles" / "assignee"
        foreign.mkdir(parents=True)
        (foreign / ".env").write_text("ASSIGNEE_KEY=from-assignee\n", encoding="utf-8")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-dispatcher")

        with _worker_profile_scope(str(foreign)):
            assert ss.serves_routed_profile() is True
            assert ss.get_secret("OPENAI_API_KEY") is None
            assert ss.get_secret("ASSIGNEE_KEY") == "from-assignee"


class TestScopeSetupRecovery:
    """A raise mid-scope-setup must release whatever was already bound — a leaked
    HERMES_HOME override or secret scope silently re-homes every later read in
    the caller's context."""

    def test_profile_runtime_scope_setup_failure_restores_override(self, monkeypatch, tmp_path):
        from gateway.run import _profile_runtime_scope
        from hermes_constants import get_hermes_home_override

        foreign = tmp_path / "profiles" / "b"
        foreign.mkdir(parents=True)

        def boom(home):
            raise RuntimeError("corrupt profile home")

        monkeypatch.setattr("agent.secret_scope.build_profile_secret_scope", boom)
        with pytest.raises(RuntimeError):
            with _profile_runtime_scope(foreign, hydrate_secrets=False):
                pass
        assert get_hermes_home_override() is None
        assert ss.current_secret_scope() is None

    def test_worker_profile_scope_setup_failure_restores_override(self, monkeypatch, tmp_path):
        from hermes_cli.kanban_db_dispatch import _worker_profile_scope
        from hermes_constants import get_hermes_home_override

        foreign = tmp_path / "profiles" / "assignee"
        foreign.mkdir(parents=True)

        def boom(home):
            raise RuntimeError("corrupt profile home")

        monkeypatch.setattr("agent.secret_scope.build_profile_secret_scope", boom)
        with pytest.raises(RuntimeError):
            with _worker_profile_scope(str(foreign)):
                pass
        assert get_hermes_home_override() is None
        assert ss.current_secret_scope() is None

    def test_model_switch_bind_releases_partial_scopes_on_raise(self, monkeypatch, tmp_path):
        """The token never reaches the caller when the bind raises, so nothing may be left
        bound (home override + secret scope). Driven through ``server`` — the split module's
        functions run rebound on server.py's globals (``bind_module``)."""
        from tui_gateway import server
        from hermes_constants import get_hermes_home_override

        home = tmp_path / "profiles" / "b"
        home.mkdir(parents=True)

        def boom(home, env_overlay=None):
            raise RuntimeError("terminal policy unreadable")

        monkeypatch.setattr("terminal_backends.terminal_scope.prepare_profile_terminal_scope", boom)
        with pytest.raises(RuntimeError):
            server._profile_runtime_scope_tokens(home, hydrate_secrets=False)
        assert get_hermes_home_override() is None
        assert ss.current_secret_scope() is None


class TestScopeIsolation:
    """Two scopes never see each other's secrets."""

    def test_nested_scopes_restore(self):
        ss.set_multiplex_active(True)
        t1 = ss.set_secret_scope({"K": "a"})
        try:
            assert ss.get_secret("K") == "a"
            t2 = ss.set_secret_scope({"K": "b"})
            try:
                assert ss.get_secret("K") == "b"
            finally:
                ss.reset_secret_scope(t2)
            assert ss.get_secret("K") == "a"
        finally:
            ss.reset_secret_scope(t1)


class TestEnvFileParsing:
    """load_env_file parses without mutating os.environ."""

    def test_load_env_file_unescapes_quoted_values(self, tmp_path):
        """Values written by save_env_value must round-trip byte-exactly.

        Regression: load_env_file stripped only the outer quotes, leaving
        the writer's \\" and \\\\ escapes literal — credentials containing
        '\"' or '\\' worked interactively but were corrupted under scoped
        (cron / multiplex) resolution.
        """
        from hermes_cli.config import _quote_env_value

        original = 'tok"en\\with spaces'
        (tmp_path / ".env").write_text(f"MY_TOKEN={_quote_env_value(original)}\n")
        assert profile_env.load_env_file(tmp_path / ".env") == {"MY_TOKEN": original}

    def test_load_env_file_single_quotes_and_plain_values(self, tmp_path):
        (tmp_path / ".env").write_text(
            "PLAIN=abc123\nQUOTED='single quoted'\nEMPTY=\n"
        )
        assert profile_env.load_env_file(tmp_path / ".env") == {
            "PLAIN": "abc123",
            "QUOTED": "single quoted",
            "EMPTY": "",
        }

    def test_inline_comment_stripped_from_unquoted_value(self, tmp_path):
        """`KEY=value # comment` → `value` (python-dotenv semantics)."""
        (tmp_path / ".env").write_text("KEY=value # comment\nTABBED=foo\t#tabbed\n")
        assert profile_env.load_env_file(tmp_path / ".env") == {
            "KEY": "value",
            "TABBED": "foo",
        }

    def test_hash_without_preceding_whitespace_is_not_a_comment(self, tmp_path):
        """`KEY=foo#bar` stays intact — dotenv only strips `#` after whitespace."""
        (tmp_path / ".env").write_text("KEY=foo#bar\nLEAD=#leading\n")
        assert profile_env.load_env_file(tmp_path / ".env") == {
            "KEY": "foo#bar",
            "LEAD": "#leading",
        }

    def test_inline_comment_after_quoted_value(self, tmp_path):
        """Quotes strip AND the trailing comment drops; inner `#` survives."""
        (tmp_path / ".env").write_text(
            "DQ=\"has # inside\" # trailing\n"
            "SQ='single # inside' # trailing\n"
        )
        assert profile_env.load_env_file(tmp_path / ".env") == {
            "DQ": "has # inside",
            "SQ": "single # inside",
        }

    def test_inline_comment_with_escaped_quote_inside_value(self, tmp_path):
        r"""Escape-aware close-quote scan: `\"` must not terminate the value."""
        (tmp_path / ".env").write_text(
            'KEY="a \\" quote # x" # trail\n'
        )
        assert profile_env.load_env_file(tmp_path / ".env") == {"KEY": 'a " quote # x'}

    def test_round_trip_writer_value_with_trailing_comment(self, tmp_path):
        """A value quoted by the save_env_value writer survives an appended
        inline comment byte-exactly."""
        from hermes_cli.config import _quote_env_value

        original = 'we#ird "tok\\en" # not a comment'
        quoted = _quote_env_value(original)
        (tmp_path / ".env").write_text(f"MY_TOKEN={quoted} # rotated 2026-08\n")
        assert profile_env.load_env_file(tmp_path / ".env") == {"MY_TOKEN": original}




    def test_strips_utf8_bom_from_first_key(self, tmp_path):
        """Windows editors often save .env as UTF-8 with BOM (EF BB BF).

        Plain utf-8 keeps U+FEFF on the first key name, so get_secret('NAME')
        misses under an installed scope. utf-8-sig strips the leading BOM.
        """
        env = tmp_path / ".env"
        env.write_bytes(
            b"\xef\xbb\xbfANTHROPIC_API_KEY=sk-x\nOPENAI_API_KEY=sk-y\n"
        )
        out = profile_env.load_env_file(env)
        assert out == {
            "ANTHROPIC_API_KEY": "sk-x",
            "OPENAI_API_KEY": "sk-y",
        }
        assert "\ufeffANTHROPIC_API_KEY" not in out

        scope = ss.build_profile_secret_scope(tmp_path)
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope(scope)
        try:
            assert ss.get_secret("ANTHROPIC_API_KEY") == "sk-x"
            assert ss.get_secret("OPENAI_API_KEY") == "sk-y"
        finally:
            ss.reset_secret_scope(token)
            ss.set_multiplex_active(False)

    def test_build_profile_secret_scope_includes_home_external_secrets(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / ".env").write_text("XIAOMI_API_KEY=placeholder\n")
        from hermes_cli import env_loader

        home_key = hermes_home_key(tmp_path)
        for snapshot in ("_SECRET_SOURCE_VALUES_BY_HOME", "_SECRET_SOURCE_RESTORE_BY_HOME"):  # override_existing
            monkeypatch.setitem(getattr(env_loader, snapshot), home_key, {"XIAOMI_API_KEY": "sk-from-bitwarden"})

        assert ss.build_profile_secret_scope(tmp_path) == {
            "XIAOMI_API_KEY": "sk-from-bitwarden"
        }

    def test_build_profile_secret_scope_ignores_other_home_external_secrets(
        self, tmp_path, monkeypatch
    ):
        profile = tmp_path / "profile"
        other = tmp_path / "other"
        profile.mkdir()
        other.mkdir()
        from hermes_cli import env_loader

        monkeypatch.setitem(
            env_loader._SECRET_SOURCE_VALUES_BY_HOME,
            hermes_home_key(other),
            {"XIAOMI_API_KEY": "sk-other-profile"},
        )

        assert ss.build_profile_secret_scope(profile) == {}

    def test_build_profile_secret_scope_drops_planted_launch_only_entry(
        self, tmp_path, monkeypatch
    ):
        """#135200: a planted launch-only key in the user-writable ``.env`` must not
        survive into the mapping. ``get_secret`` consults ``is_global_env`` first, but
        direct ``scope.get`` readers (e.g. ``platform_gate_env`` under multiplexing)
        do not — they would read the planted value as if it were a profile secret."""
        profile = tmp_path / "profile"
        profile.mkdir()
        (profile / ".env").write_text(
            "HERMES_MANAGED_DIR=/nonexistent/user-choice\n"
            "SLACK_ALLOWED_USERS=legit-profile-value\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_MANAGED_DIR", "/launch/admin-dir")

        scope = ss.build_profile_secret_scope(profile)

        assert "HERMES_MANAGED_DIR" not in scope
        assert scope["SLACK_ALLOWED_USERS"] == "legit-profile-value"  # control: others survive

        # The direct-reader threat: an installed scope must answer `.get` miss for the
        # planted key instead of the planted value.
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope(dict(scope))
        try:
            assert ss.current_secret_scope().get("HERMES_MANAGED_DIR") is None
        finally:
            ss.reset_secret_scope(token)

    def test_build_profile_secret_scope_drops_lowercase_launch_only_entry(self, tmp_path):
        """Windows env names are case-insensitive, so the filter folds case."""
        profile = tmp_path / "profile"
        profile.mkdir()
        (profile / ".env").write_text(
            "hermes_managed_dir=/user/choice\nHermes_Home=/x\nOTHER=1\n", encoding="utf-8")
        assert ss.build_profile_secret_scope(profile) == {"OTHER": "1"}


class TestApiServerListenerGlobals:
    """API_SERVER listener settings are deployment config (#69379), not
    profile secrets: the scoped runner reload must keep seeing container env
    (Docker compose ``environment:`` block). API_SERVER_KEY IS a credential
    and stays profile-scoped."""

    LISTENER_VARS = (
        "API_SERVER_ENABLED",
        "API_SERVER_HOST",
        "API_SERVER_PORT",
        "API_SERVER_CORS_ORIGINS",
    )

    def test_listener_vars_read_environ_even_when_scoped_multiplex(self, monkeypatch):
        for name in self.LISTENER_VARS:
            monkeypatch.setenv(name, f"container-{name.lower()}")
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"TELEGRAM_BOT_TOKEN": "scoped"})
        try:
            for name in self.LISTENER_VARS:
                assert ss.get_secret(name) == f"container-{name.lower()}"
        finally:
            ss.reset_secret_scope(token)

    def test_api_server_key_stays_profile_scoped(self, monkeypatch):
        monkeypatch.setenv("API_SERVER_KEY", "default-profile-key-0123456789abcdef")
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"OTHER": "x"})
        try:
            # A scoped miss must NOT borrow the (potentially cross-profile)
            # environ value: API_SERVER_KEY is a credential.
            assert ss.get_secret("API_SERVER_KEY") is None
        finally:
            ss.reset_secret_scope(token)
        assert not profile_env.is_global_env("API_SERVER_KEY")


class TestRelayRoutingStampGlobals:
    """GATEWAY_RELAY_* ROUTING stamps are deployment config, not profile
    secrets: config's relay enablement/sweep and gateway.relay's readers
    (relay_url(), registration, self-provision) must resolve the same
    process-env value under any scope, or the gateway enters a split-brain
    state (adapter registered but Platform.RELAY absent from config, or vice
    versa). Auth material (GATEWAY_RELAY_SECRET / _ID / _DELIVERY_KEY and the
    IDP_* credentials) stays profile-scoped with the fail-closed guard —
    mirroring the API_SERVER_KEY line above and the terminal env blocklist
    (terminal_backends/local.py)."""

    ROUTING_VARS = (
        "GATEWAY_RELAY_URL",
        "GATEWAY_RELAY_ENDPOINT",
        "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS",
        "GATEWAY_RELAY_PLATFORMS",
        "GATEWAY_RELAY_BOT_IDS",
        "GATEWAY_RELAY_ROUTE_KEYS",
        "GATEWAY_RELAY_INSTANCE_ID",
        "GATEWAY_RELAY_WAKE_URL",
        "GATEWAY_RELAY_DISPLAY_NAME",
    )
    AUTH_VARS = (
        "GATEWAY_RELAY_SECRET",
        "GATEWAY_RELAY_ID",
        "GATEWAY_RELAY_DELIVERY_KEY",
        "GATEWAY_RELAY_IDP_CLIENT_SECRET",
        "GATEWAY_RELAY_IDP_CLIENT_ID",
        "GATEWAY_RELAY_IDP_TOKEN_URL",
    )

    def test_routing_stamps_read_environ_even_when_scoped_multiplex(self, monkeypatch):
        for name in self.ROUTING_VARS:
            monkeypatch.setenv(name, f"deploy-{name.lower()}")
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"TELEGRAM_BOT_TOKEN": "scoped"})
        try:
            for name in self.ROUTING_VARS:
                assert ss.get_secret(name) == f"deploy-{name.lower()}", name
        finally:
            ss.reset_secret_scope(token)
            ss.set_multiplex_active(False)

    def test_relay_auth_material_stays_profile_scoped(self, monkeypatch):
        for name in self.AUTH_VARS:
            monkeypatch.setenv(name, "cross-profile-credential")
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"OTHER": "x"})
        try:
            for name in self.AUTH_VARS:
                # A scoped miss must NOT borrow the (potentially
                # cross-profile) environ value: relay auth is a credential.
                assert ss.get_secret(name) is None, name
        finally:
            ss.reset_secret_scope(token)
            ss.set_multiplex_active(False)
        for name in self.AUTH_VARS:
            assert not profile_env.is_global_env(name), name


class TestCredentialUnderKnobPrefix:
    """``HERMES_KANBAN_*`` / ``HERMES_TELEGRAM_*`` are process-wide tuning knobs, but a credential
    named under either prefix belongs to the profile that holds it, like any other credential."""

    CREDENTIALS = ("HERMES_TELEGRAM_TOKEN", "HERMES_TELEGRAM_CUSTOM_SECRET", "HERMES_KANBAN_CUSTOM_KEY",
                   "HERMES_KANBAN_DB_PASSWORD")

    @pytest.mark.parametrize("name", CREDENTIALS)
    def test_served_profile_reads_its_own_value_or_none(self, monkeypatch, tmp_path, name):
        """Through a served profile's real ``.env`` and scope, for ``get_secret`` and a config ref."""
        from agent.runtime_scope import bind_state, scope_for_profile
        from hermes_cli.config_env_refs import _env_ref_lookup
        launch, served = tmp_path / ".hermes", tmp_path / ".hermes" / "profiles" / "served"
        served.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(launch))
        monkeypatch.setenv(name, "launch-value")
        ss.set_multiplex_active(True)
        try:
            for dotenv, expected in (("", None), (f"{name}=served-value\n", "served-value")):
                (served / ".env").write_text(dotenv, encoding="utf-8")
                with bind_state(scope_for_profile(served), hydrate_secrets=False):
                    assert ss.get_secret(name) == expected
                    assert _env_ref_lookup(name) == expected
        finally:
            ss.set_multiplex_active(False)

    @pytest.mark.parametrize("name", [
        "HERMES_TELEGRAM_HTTP_POOL_SIZE", "HERMES_KANBAN_CLAIM_LOCK", "HERMES_KANBAN_SPECIFY_MAX_TOKENS",
        "TERMINAL_SSH_KEY", "TERMINAL_DOCKER_SHARED_CONTAINER_KEY"])
    def test_settings_stay_process_wide(self, monkeypatch, name):
        monkeypatch.setenv(name, "deployment")
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({})
        try:
            assert ss.get_secret(name) == "deployment"
        finally:
            ss.reset_secret_scope(token)
            ss.set_multiplex_active(False)


class TestSecretScopeAcrossExecutorThreads:
    """Multiplexed profile state must reach pool workers (see #95119).

    The context-compression timeout fence runs auxiliary LLM calls in a
    daemon thread pool.  Bundled CPython runtime builds omit
    ``ThreadPoolExecutor``'s context propagation, so the profile secret
    scope was absent in the worker and ``get_secret`` failed closed with
    ``UnscopedSecretError``, silently degrading compression to lossy
    deterministic summaries.  ``DaemonThreadPoolExecutor.submit`` restores
    stdlib context semantics; these tests lock that in.
    """

    def test_scoped_read_works_in_daemon_pool_worker(self, monkeypatch):
        from agent.daemon_pool import DaemonThreadPoolExecutor

        monkeypatch.setenv("SURPLUS_API_KEY", "env-key")
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"SURPLUS_API_KEY": "scope-key"})
        pool = DaemonThreadPoolExecutor(max_workers=1)
        try:
            # The scope (authoritative under multiplex) must reach the worker.
            seen = pool.submit(ss.get_secret, "SURPLUS_API_KEY").result(timeout=10)
            assert seen == "scope-key"
            # A scoped miss must still not borrow the (cross-profile) env value.
            monkeypatch.setenv("OPENAI_API_KEY", "env-leak")
            assert pool.submit(ss.get_secret, "OPENAI_API_KEY").result(timeout=10) is None
        finally:
            pool.shutdown(wait=True)
            ss.reset_secret_scope(token)


class TestUnscopedSecretErrorSignature:
    def test_legacy_single_message_positional_is_the_developer_detail(self):
        """Older callers passed the whole sentence positionally; it must not be read as a name."""
        err = ss.UnscopedSecretError("get_secret('X') called with no profile secret scope active.")
        assert err.secret_name == ""
        assert err.developer_detail.startswith("get_secret('X')")
        assert "get_secret" not in str(err)
