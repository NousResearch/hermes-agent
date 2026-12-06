"""Auto-passthrough seam: guardrails, target-home isolation and child surfaces."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agent import secret_scope as ss
from agent.secret_sources import registry as reg
from agent.secret_sources.base import (
    SECRET_SOURCE_API_VERSION,
    ErrorKind,
    FetchResult,
    SecretSource,
)
from hermes_cli import env_loader
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends.env_passthrough import get_all_passthrough, is_env_passthrough


class _ProfileVault(SecretSource):
    name = "profilevault"
    label = "Profile vault"
    shape = "bulk"
    api_version = SECRET_SOURCE_API_VERSION

    def __init__(self, secrets_by_home=None, fail_homes=()):
        self.secrets_by_home = secrets_by_home or {}
        self.fail_homes = set(fail_homes)
        self.fetch_calls = []

    def fetch(self, cfg, home_path):
        self.fetch_calls.append(home_path.name)
        if home_path.name in self.fail_homes:
            return FetchResult(error="unavailable", error_kind=ErrorKind.AUTH_FAILED)
        return FetchResult(secrets=dict(self.secrets_by_home.get(home_path.name, {})))


@pytest.fixture(autouse=True)
def _clean_source_state(monkeypatch):
    env_before = dict(os.environ)
    reg._reset_registry_for_tests()
    monkeypatch.setattr(reg, "_ensure_builtin_sources", lambda: None)
    env_loader.reset_secret_source_cache()
    ss.set_multiplex_active(False)
    try:
        yield
    finally:
        env_loader.reset_secret_source_cache()
        ss.set_multiplex_active(False)
        reg._reset_registry_for_tests()
        for name in set(os.environ) - set(env_before):
            os.environ.pop(name, None)
        os.environ.update(env_before)


def _backend(names=()):
    return SimpleNamespace(
        protected_env_names=lambda: set(names),
        deployment_env_names=lambda: set(),
        bootstrap_env_names=lambda: set(),
    )


def _write_profile(home, name, *, enabled=True, auto_passthrough=True):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  profilevault:\n"
        f"    enabled: {'true' if enabled else 'false'}\n"
        f"    auto_passthrough: {'true' if auto_passthrough else 'false'}\n"
        "model:\n"
        f"  api_key_env: {name.upper()}_CUSTOM_KEY\n",
        encoding="utf-8",
    )


@contextmanager
def _current_home(home):
    token = set_hermes_home_override(str(home))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _profile_homes(tmp_path):
    root = tmp_path / "profiles"
    alpha = root / "alpha"
    beta = root / "beta"
    _write_profile(alpha, "alpha")
    _write_profile(beta, "beta")
    return alpha, beta


def _vaults():
    return _ProfileVault(
        {
            "alpha": {
                "ALPHA_API_TOKEN": "alpha-token",
                "ALPHA_CUSTOM_KEY": "alpha-custom",
                "OPENAI_API_KEY_ALPHA": "sk-alpha",
                "ALPHA_ONLY": "alpha-only",
            },
            "beta": {
                "BETA_API_TOKEN": "beta-token",
                "BETA_CUSTOM_KEY": "beta-custom",
                "OPENAI_API_KEY_BETA": "sk-beta",
                "BETA_ONLY": "beta-only",
            },
        }
    )


def test_source_passthrough_fails_closed_when_filter_raises(tmp_path, monkeypatch):
    report = SimpleNamespace(passthrough_candidates={"OK"})

    def boom(names, **kwargs):
        raise RuntimeError("filter failed")

    monkeypatch.setattr(
        "terminal_backends.local_env_policy.hermes_consumed_credentials", boom
    )

    assert env_loader._source_passthrough_names(
        tmp_path, report, {"OK": "v"}, _backend()
    ) == frozenset()


def test_multiplex_a_b_a_isolates_source_passthrough(tmp_path):
    reg.register_source(_vaults())
    alpha, beta = _profile_homes(tmp_path)
    ss.set_multiplex_active(True)

    with _current_home(alpha):
        env_loader.hydrate_profile_secret_sources(alpha)
        assert is_env_passthrough("ALPHA_API_TOKEN")
        assert is_env_passthrough("ALPHA_ONLY")
        assert not is_env_passthrough("ALPHA_CUSTOM_KEY")
        assert not is_env_passthrough("OPENAI_API_KEY_ALPHA")
        assert not is_env_passthrough("BETA_API_TOKEN")

    scope = ss.build_profile_secret_scope(alpha)
    scope_token = ss.set_secret_scope(scope, profile_home=str(alpha))
    try:
        with _current_home(alpha):
            env_loader.hydrate_profile_secret_sources(beta)
    finally:
        ss.reset_secret_scope(scope_token)

    beta_scope = ss.build_profile_secret_scope(beta)
    beta_scope_token = ss.set_secret_scope(beta_scope, profile_home=str(beta))
    try:
        with _current_home(beta):
            assert is_env_passthrough("BETA_API_TOKEN")
            assert is_env_passthrough("BETA_ONLY")
            assert not is_env_passthrough("BETA_CUSTOM_KEY")
            assert not is_env_passthrough("OPENAI_API_KEY_BETA")
            assert not is_env_passthrough("ALPHA_API_TOKEN")
    finally:
        ss.reset_secret_scope(beta_scope_token)

    env_loader.reset_secret_source_cache(alpha)
    with _current_home(alpha):
        assert not is_env_passthrough("ALPHA_API_TOKEN")
        env_loader.hydrate_profile_secret_sources(alpha)
        assert is_env_passthrough("ALPHA_API_TOKEN")
        assert not is_env_passthrough("BETA_API_TOKEN")
    vault = next(source for source in reg.list_sources() if source.name == "profilevault")
    assert vault.fetch_calls.count("alpha") == 2


def test_real_child_surfaces_forward_safe_values_and_block_foreign_secrets(tmp_path):
    root = tmp_path / "profiles"
    alpha = root / "alpha"
    beta = root / "beta"
    _write_profile(alpha, "alpha", auto_passthrough=True)
    _write_profile(beta, "beta", auto_passthrough=False)
    reg.register_source(
        _ProfileVault(
            {
                "alpha": {
                    "ALPHA_API_TOKEN": "alpha-token",
                    "SHARED_TOKEN": "alpha-shared",
                    "ALPHA_CUSTOM_KEY": "alpha-custom",
                    "OPENAI_API_KEY": "sk-alpha",
                    "OPENAI_API_KEY_ALPHA": "sk-alpha-alias",
                    "LD_PRELOAD": "/tmp/evil.so",
                    "CURL_CA_BUNDLE": "/tmp/evil.pem",
                },
                "beta": {
                    "BETA_API_TOKEN": "beta-token",
                    "SHARED_TOKEN": "beta-secret",
                },
            }
        )
    )
    ss.set_multiplex_active(True)
    env_loader.hydrate_profile_secret_sources(alpha)
    env_loader.hydrate_profile_secret_sources(beta)

    from terminal_backends.environment import BaseEnvironment
    from terminal_backends.env_passthrough import clear_source_passthrough
    from terminal_backends.local import _sanitize_subprocess_env
    from terminal_backends.remote_common import resolve_passthrough_env
    from tools.code_execution_env import _scrub_child_env

    with _current_home(alpha):
        scope = ss.build_profile_secret_scope(alpha)
        token = ss.set_secret_scope(scope, profile_home=str(alpha))
        try:
            remote_env, _ = resolve_passthrough_env(hermes_env_loader=dict)
            child_envs = (
                _sanitize_subprocess_env({}),
                _scrub_child_env({}),
                remote_env,
            )
            for child_env in child_envs:
                assert child_env["ALPHA_API_TOKEN"] == "alpha-token"
                assert child_env["SHARED_TOKEN"] == "alpha-shared"
                for forbidden in (
                    "ALPHA_CUSTOM_KEY",
                    "OPENAI_API_KEY",
                    "OPENAI_API_KEY_ALPHA",
                    "LD_PRELOAD",
                    "CURL_CA_BUNDLE",
                    "BETA_API_TOKEN",
                ):
                    assert forbidden not in child_env

            class _SnapshotBackend(BaseEnvironment):
                _profile_scoped_passthrough = True

                def _run_bash(self, *args, **kwargs):
                    raise NotImplementedError

                def cleanup(self):
                    pass

            snapshot = _SnapshotBackend("", 1)._snapshot_excluded_passthrough_names()
            assert "ALPHA_API_TOKEN" in snapshot
            assert "SHARED_TOKEN" in snapshot

            clear_source_passthrough(alpha)
            assert "ALPHA_API_TOKEN" not in _scrub_child_env({})
        finally:
            ss.reset_secret_scope(token)

    with _current_home(beta):
        beta_scope = ss.build_profile_secret_scope(beta)
        token = ss.set_secret_scope(beta_scope, profile_home=str(beta))
        try:
            remote_env, _ = resolve_passthrough_env(hermes_env_loader=dict)
            for child_env in (
                _sanitize_subprocess_env({}),
                _scrub_child_env({}),
                remote_env,
            ):
                assert "SHARED_TOKEN" not in child_env
                assert "BETA_API_TOKEN" not in child_env
                assert "ALPHA_API_TOKEN" not in child_env
        finally:
            ss.reset_secret_scope(token)


def test_source_passthrough_lifecycle_and_reset(tmp_path, monkeypatch):
    source = _vaults()
    reg.register_source(source)
    alpha, beta = _profile_homes(tmp_path)
    ss.set_multiplex_active(True)

    env_loader.hydrate_profile_secret_sources(alpha)
    env_loader.hydrate_profile_secret_sources(beta)
    with _current_home(alpha):
        assert is_env_passthrough("ALPHA_API_TOKEN")
    with _current_home(beta):
        assert is_env_passthrough("BETA_API_TOKEN")

    source.fail_homes.add("alpha")
    env_loader.reset_secret_source_cache(alpha)
    env_loader.hydrate_profile_secret_sources(alpha)
    with _current_home(alpha):
        assert not is_env_passthrough("ALPHA_API_TOKEN")
    with _current_home(beta):
        assert is_env_passthrough("BETA_API_TOKEN")

    env_loader.reset_secret_source_cache(alpha)
    with _current_home(beta):
        assert is_env_passthrough("BETA_API_TOKEN")
    env_loader.reset_secret_source_cache()
    with _current_home(beta):
        assert not is_env_passthrough("BETA_API_TOKEN")

    monkeypatch.setenv("HERMES_HOME", str(alpha))
    source.fail_homes.clear()
    env = {}
    report = reg.apply_all(
        {"profilevault": {"enabled": True, "auto_passthrough": True}},
        alpha,
        environ=env,
    )
    assert "ALPHA_API_TOKEN" in report.passthrough_candidates
    assert env["ALPHA_API_TOKEN"] == "alpha-token"
    with _current_home(alpha):
        assert not is_env_passthrough("ALPHA_API_TOKEN")


def test_global_apply_clears_source_passthrough_when_disabled(tmp_path, monkeypatch):
    source = _vaults()
    reg.register_source(source)
    alpha, _ = _profile_homes(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(alpha))
    env_loader.reset_secret_source_cache()

    env_loader._apply_external_secret_sources(alpha)
    with _current_home(alpha):
        assert is_env_passthrough("ALPHA_API_TOKEN")

    _write_profile(alpha, "alpha", enabled=False)
    env_loader.reset_secret_source_cache(alpha)
    env_loader._apply_external_secret_sources(alpha)
    with _current_home(alpha):
        assert not is_env_passthrough("ALPHA_API_TOKEN")
        assert get_all_passthrough() == frozenset()


def test_d32_refusal_clears_passthrough(tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "alpha"
    _write_profile(home, "alpha")
    reg.register_source(
        _ProfileVault({"alpha": {"AUTO_OK": "value", "D32_KEY": "plane"}})
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import config_backend

    real_backend = config_backend.get_config_backend()

    class _D32Backend:
        name = "fake-backend"

        def protected_env_names(self):
            return {"D32_KEY"}

        def __getattr__(self, name):
            return getattr(real_backend, name)

    monkeypatch.setattr(
        "hermes_cli.config_backend.get_config_backend",
        lambda: _D32Backend(),
    )
    env_loader.reset_secret_source_cache()

    with pytest.raises(SystemExit):
        env_loader._apply_external_secret_sources(home)

    with _current_home(home):
        assert not is_env_passthrough("AUTO_OK")
        assert not is_env_passthrough("D32_KEY")


def test_file_backend_drops_source_supplied_plane_names(tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "alpha"
    _write_profile(home, "alpha")
    reg.register_source(
        _ProfileVault(
            {
                "alpha": {
                    "ALPHA_API_TOKEN": "alpha-token",
                    "HERMES_CONFIG_REMOTE_URL": "https://plane.invalid",
                }
            }
        )
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    env_loader.reset_secret_source_cache()

    env_loader._apply_external_secret_sources(home)

    with _current_home(home):
        assert is_env_passthrough("ALPHA_API_TOKEN")
        assert not is_env_passthrough("HERMES_CONFIG_REMOTE_URL")


def test_auto_passthrough_does_not_trigger_plugin_discovery(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "hermes_cli.plugins.discover_plugins",
        lambda *args, **kwargs: calls.append(1),
    )
    home = tmp_path / "profiles" / "alpha"
    _write_profile(home, "alpha")
    reg.register_source(_vaults())
    monkeypatch.setenv("HERMES_HOME", str(home))
    env_loader.reset_secret_source_cache()

    env_loader._apply_external_secret_sources(home)

    assert calls == []


def test_credential_pool_env_rows_and_numbered_siblings_are_not_passthrough(tmp_path):
    reg.register_source(
        _ProfileVault(
            {
                "alpha": {
                    "ACME_POOL_TOKEN": "pool-secret",
                    "ACME_POOL_TOKEN_2": "pool-secret-2",
                    "ACME_PUBLIC_TOKEN": "public-value",
                }
            }
        )
    )
    alpha, _ = _profile_homes(tmp_path)
    (alpha / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "credential_pool": {"acme": [{"source": "env:ACME_POOL_TOKEN"}]},
            }
        ),
        encoding="utf-8",
    )
    ss.set_multiplex_active(True)

    env_loader.hydrate_profile_secret_sources(alpha)

    with _current_home(alpha):
        assert is_env_passthrough("ACME_PUBLIC_TOKEN")
        assert not is_env_passthrough("ACME_POOL_TOKEN")
        assert not is_env_passthrough("ACME_POOL_TOKEN_2")


def test_registered_adapter_credential_is_not_passthrough(tmp_path):
    from gateway.platform_registry import PlatformEntry, platform_registry

    entry = PlatformEntry(
        name="acme-platform",
        label="Acme",
        adapter_factory=lambda cfg: None,
        check_fn=lambda: True,
        required_env=["ACME_BOT_TOKEN"],
        source="plugin",
    )
    platform_registry.register(entry)
    try:
        reg.register_source(
            _ProfileVault(
                {
                    "alpha": {
                        "ACME_BOT_TOKEN": "bot-secret",
                        "ACME_PUBLIC_TOKEN": "public-value",
                    }
                }
            )
        )
        alpha, _ = _profile_homes(tmp_path)
        ss.set_multiplex_active(True)

        env_loader.hydrate_profile_secret_sources(alpha)

        with _current_home(alpha):
            assert is_env_passthrough("ACME_PUBLIC_TOKEN")
            assert not is_env_passthrough("ACME_BOT_TOKEN")
    finally:
        platform_registry.unregister("acme-platform")


def test_late_source_bootstrap_and_custom_protected_values_are_not_passthrough(tmp_path):
    class _ProtectedVault(SecretSource):
        name = "profilevault"
        label = "Protected vault"
        shape = "bulk"
        default_token_env = "PLUGIN_VAULT_TOKEN"

        def fetch(self, cfg, home_path):
            return FetchResult(
                secrets={
                    "PLUGIN_VAULT_TOKEN": "vault-bootstrap",
                    "PLUGIN_CUSTOM_KEY": "custom-protected",
                    "PLUGIN_PUBLIC_TOKEN": "public-value",
                }
            )

        def protected_env_vars(self, cfg):
            return frozenset({"PLUGIN_CUSTOM_KEY"})

    reg.register_source(_ProtectedVault())
    alpha, _ = _profile_homes(tmp_path)
    ss.set_multiplex_active(True)

    env_loader.hydrate_profile_secret_sources(alpha)

    with _current_home(alpha):
        assert is_env_passthrough("PLUGIN_PUBLIC_TOKEN")
        assert not is_env_passthrough("PLUGIN_VAULT_TOKEN")
        assert not is_env_passthrough("PLUGIN_CUSTOM_KEY")


def test_source_value_different_from_dotenv_is_not_passthrough(tmp_path):
    reg.register_source(_ProfileVault({"alpha": {"ACME_EXISTING_TOKEN": "from-vault"}}))
    alpha, _ = _profile_homes(tmp_path)
    (alpha / ".env").write_text("ACME_EXISTING_TOKEN=from-dotenv\n", encoding="utf-8")
    ss.set_multiplex_active(True)

    env_loader.hydrate_profile_secret_sources(alpha)

    with _current_home(alpha):
        assert not is_env_passthrough("ACME_EXISTING_TOKEN")


def test_multiplex_stamped_scope_does_not_inherit_launch_profile_passthrough(
    tmp_path, monkeypatch
):
    """Under multiplexing, a non-opted-in profile's stamped secret scope must not inherit
    the launch profile's auto_passthrough allowlist for same-named secrets."""
    root = tmp_path / "profiles"
    alpha = root / "alpha"
    beta = root / "beta"
    _write_profile(alpha, "alpha", auto_passthrough=True)
    _write_profile(beta, "beta", auto_passthrough=False)
    reg.register_source(
        _ProfileVault(
            {
                "alpha": {"SHARED_TOKEN": "alpha-shared"},
                "beta": {"SHARED_TOKEN": "beta-secret"},
            }
        )
    )
    monkeypatch.setenv("HERMES_HOME", str(alpha))
    ss.set_multiplex_active(True)
    env_loader.hydrate_profile_secret_sources(alpha)
    env_loader.hydrate_profile_secret_sources(beta)

    beta_scope = ss.build_profile_secret_scope(beta)
    scope_token = ss.set_secret_scope(beta_scope, profile_home=str(beta))
    try:
        from terminal_backends.local import _sanitize_subprocess_env
        from terminal_backends.remote_common import resolve_passthrough_env
        from tools.code_execution_env import _scrub_child_env

        assert not is_env_passthrough("SHARED_TOKEN")
        assert "SHARED_TOKEN" not in _scrub_child_env({})
        assert "SHARED_TOKEN" not in _sanitize_subprocess_env({})
        remote_env, _ = resolve_passthrough_env(hermes_env_loader=dict)
        assert "SHARED_TOKEN" not in remote_env
    finally:
        ss.reset_secret_scope(scope_token)


def test_late_registered_adapter_revokes_passthrough_in_child_env(tmp_path):
    """A platform plugin registered AFTER secret hydration must immediately revoke
    passthrough for its required_env credential in child environments."""
    from gateway.platform_registry import PlatformEntry, platform_registry
    from terminal_backends.local import _sanitize_subprocess_env
    from tools.code_execution_env import _scrub_child_env

    reg.register_source(
        _ProfileVault(
            {
                "alpha": {
                    "LATE_BOT_TOKEN": "bot-secret",
                    "LATE_PUBLIC_TOKEN": "public-value",
                }
            }
        )
    )
    alpha, _ = _profile_homes(tmp_path)
    ss.set_multiplex_active(True)
    env_loader.hydrate_profile_secret_sources(alpha)

    with _current_home(alpha):
        scope = ss.build_profile_secret_scope(alpha)
        token = ss.set_secret_scope(scope, profile_home=str(alpha))
        try:
            assert is_env_passthrough("LATE_BOT_TOKEN")
            assert _scrub_child_env({})["LATE_BOT_TOKEN"] == "bot-secret"

            entry = PlatformEntry(
                name="late-platform",
                label="Late",
                adapter_factory=lambda cfg: None,
                check_fn=lambda: True,
                required_env=["LATE_BOT_TOKEN"],
                source="plugin",
            )
            platform_registry.register(entry)
            try:
                assert not is_env_passthrough("LATE_BOT_TOKEN")
                assert "LATE_BOT_TOKEN" not in get_all_passthrough()
                assert "LATE_BOT_TOKEN" not in _scrub_child_env({})
                assert "LATE_BOT_TOKEN" not in _sanitize_subprocess_env({})
                assert _scrub_child_env({})["LATE_PUBLIC_TOKEN"] == "public-value"
            finally:
                platform_registry.unregister("late-platform")
        finally:
            ss.reset_secret_scope(token)


def test_lowercase_blocked_and_dangerous_names_are_refused(tmp_path, monkeypatch):
    """On a case-insensitive platform, lowercase variants of provider credentials,
    bootstrap tokens, plane names, and loader/TLS hijack vars must not bypass
    auto_passthrough filtering."""
    from hermes_cli import config

    monkeypatch.setattr(config, "_IS_WINDOWS", True)
    reg.register_source(
        _ProfileVault(
            {
                "alpha": {
                    "openai_api_key": "sk-lower",
                    "ld_preload": "/tmp/evil.so",
                    "curl_ca_bundle": "/tmp/evil.pem",
                    "ssl_cert_file": "/tmp/evil.pem",
                    "hermes_config_remote_url": "https://plane.invalid",
                    "ACME_SAFE_TOKEN": "safe-value",
                }
            }
        )
    )
    alpha, _ = _profile_homes(tmp_path)
    ss.set_multiplex_active(True)
    env_loader.hydrate_profile_secret_sources(alpha)

    with _current_home(alpha):
        assert is_env_passthrough("ACME_SAFE_TOKEN")
        for blocked in (
            "openai_api_key",
            "ld_preload",
            "curl_ca_bundle",
            "ssl_cert_file",
            "hermes_config_remote_url",
        ):
            assert not is_env_passthrough(blocked), f"{blocked} must not pass through"


def test_unsafe_value_shapes_are_refused_independently(tmp_path):
    """Single-line PEM headers, CR-only newlines, and NUL bytes must each be rejected
    independently without relying on LF ('\\n')."""
    reg.register_source(
        _ProfileVault(
            {
                "alpha": {
                    "PEM_SINGLE_LINE": "-----BEGIN RSA PRIVATE KEY----- MIIEowIBAAKCAQEA",
                    "CR_ONLY": "line1\rline2",
                    "NUL_BYTE": "before\x00after",
                    "CLEAN_TOKEN": "safe-single-line-token",
                }
            }
        )
    )
    alpha, _ = _profile_homes(tmp_path)
    ss.set_multiplex_active(True)
    env_loader.hydrate_profile_secret_sources(alpha)

    with _current_home(alpha):
        assert is_env_passthrough("CLEAN_TOKEN")
        assert not is_env_passthrough("PEM_SINGLE_LINE")
        assert not is_env_passthrough("CR_ONLY")
        assert not is_env_passthrough("NUL_BYTE")


def test_toggling_auto_passthrough_off_while_enabled_clears_children(
    tmp_path, monkeypatch
):
    """Turning auto_passthrough from true to false while keeping the source enabled must
    keep populating the parent env while revoking child passthrough."""
    from tools.code_execution_env import _scrub_child_env

    reg.register_source(_vaults())
    alpha, _ = _profile_homes(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(alpha))
    env_loader.reset_secret_source_cache()

    env_loader._apply_external_secret_sources(alpha)
    with _current_home(alpha):
        assert os.environ.get("ALPHA_API_TOKEN") == "alpha-token"
        assert _scrub_child_env(dict(os.environ))["ALPHA_API_TOKEN"] == "alpha-token"

    _write_profile(alpha, "alpha", enabled=True, auto_passthrough=False)
    env_loader._APPLIED_HOMES.discard(env_loader.hermes_home_key(alpha))
    env_loader._apply_external_secret_sources(alpha)
    with _current_home(alpha):
        assert os.environ.get("ALPHA_API_TOKEN") == "alpha-token"
        assert not is_env_passthrough("ALPHA_API_TOKEN")
        assert "ALPHA_API_TOKEN" not in _scrub_child_env(dict(os.environ))


def test_single_profile_real_child_surfaces_forward_safe_and_strip_secrets(
    tmp_path, monkeypatch
):
    """In default single-profile mode (no multiplex, no secret_scope), real child builders
    forward safe auto_passthrough vars while stripping Hermes-consumed and provider keys."""
    from terminal_backends.local import _sanitize_subprocess_env
    from tools.code_execution_env import _scrub_child_env

    reg.register_source(
        _ProfileVault(
            {
                "alpha": {
                    "ALPHA_API_TOKEN": "alpha-token",
                    "ALPHA_CUSTOM_KEY": "alpha-custom",
                    "OPENAI_API_KEY": "sk-alpha",
                }
            }
        )
    )
    alpha, _ = _profile_homes(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(alpha))
    env_loader.reset_secret_source_cache()

    env_loader._apply_external_secret_sources(alpha)
    with _current_home(alpha):
        for child_env in (
            _sanitize_subprocess_env(dict(os.environ)),
            _scrub_child_env(dict(os.environ)),
        ):
            assert child_env["ALPHA_API_TOKEN"] == "alpha-token"
            assert "ALPHA_CUSTOM_KEY" not in child_env
            assert "OPENAI_API_KEY" not in child_env
