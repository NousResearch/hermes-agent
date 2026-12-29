"""Regression tests for issue #81952 (silent OpenRouter paid-default class fix).

When ``~/.hermes/config.yaml`` EXISTS but fails to parse, ``load_config()``
falls back to ``DEFAULT_CONFIG`` — so ``resolve_provider('auto')``'s tier-2
config check finds no ``model.provider`` and the tier-3 env sniff
(OPENROUTER_API_KEY / OPENAI_API_KEY) or tier-4 pool probe silently adopts the
PAID openrouter provider, even though the user's real (broken) config may name
a completely different provider (e.g. ``openai-codex``). Real money, zero
consent.

The fix: ``hermes_cli.config`` records active parse failures
(``get_active_config_parse_failure``), and ``resolve_provider`` refuses
env/pool auto-adoption with ``AuthError(code='corrupt_config')`` while the
active config is corrupt. Explicit provider requests and valid-config
env-sniff flows are untouched, and fixing the file in place clears the block.
"""

import os
import uuid

import pytest


@pytest.fixture(autouse=True)
def _clean_inference_env(monkeypatch):
    for key in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "NOUS_API_KEY",
        "HERMES_INFERENCE_PROVIDER",
    ):
        monkeypatch.delenv(key, raising=False)


CORRUPT_YAML = "model:\n  provider: openai-codex\n  default: gpt-5.5\n broken: [unterminated\n"
VALID_YAML = "gateway:\n  enabled: false\n"


def _setup_home(tmp_path, monkeypatch, config_text):
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = home / "config.yaml"
    cfg.write_text(config_text)
    return home, cfg


def _load_config_fresh():
    """Call load_config so a corrupt file goes through the warn/record funnel."""
    from hermes_cli.config import load_config

    return load_config()


class TestResolveProviderCorruptConfig:
    def test_corrupt_config_blocks_env_sniff_adoption(self, tmp_path, monkeypatch):
        """Corrupt config + OPENROUTER_API_KEY must NOT resolve to openrouter."""
        _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-FAKE1234567890")
        _load_config_fresh()

        from hermes_cli.auth import AuthError, resolve_provider

        with pytest.raises(AuthError) as excinfo:
            resolve_provider("auto")
        assert excinfo.value.code == "corrupt_config"
        assert "config.yaml" in str(excinfo.value)

    def test_corrupt_config_blocks_pool_probe_adoption(self, tmp_path, monkeypatch):
        """Corrupt config + pool-only credential must NOT resolve to openrouter."""
        _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        _load_config_fresh()

        from agent.credential_pool import (
            AUTH_TYPE_API_KEY,
            SOURCE_MANUAL,
            PooledCredential,
            load_pool,
        )

        pool = load_pool("openrouter")
        pool.add_entry(
            PooledCredential(
                provider="openrouter",
                id=uuid.uuid4().hex[:6],
                label="api-key-1",
                auth_type=AUTH_TYPE_API_KEY,
                priority=0,
                source=SOURCE_MANUAL,
                access_token="sk-or-FAKEKEY123",
                base_url="https://openrouter.ai/api/v1",
            )
        )

        from hermes_cli.auth import AuthError, resolve_provider

        with pytest.raises(AuthError) as excinfo:
            resolve_provider("auto")
        assert excinfo.value.code == "corrupt_config"

    def test_valid_config_env_sniff_keep_path_unbroken(self, tmp_path, monkeypatch):
        """KEEP: valid config that names no provider + env key still resolves."""
        _setup_home(tmp_path, monkeypatch, VALID_YAML)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-FAKE1234567890")
        _load_config_fresh()

        from hermes_cli.auth import resolve_provider

        assert resolve_provider("auto") == "openrouter"

    def test_fixed_config_clears_block(self, tmp_path, monkeypatch):
        """Rewriting the corrupt file valid clears the refusal immediately."""
        _home, cfg = _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-FAKE1234567890")
        _load_config_fresh()

        from hermes_cli.auth import AuthError, resolve_provider

        with pytest.raises(AuthError):
            resolve_provider("auto")

        cfg.write_text(VALID_YAML)
        assert resolve_provider("auto") == "openrouter"

    def test_explicit_provider_request_untouched(self, tmp_path, monkeypatch):
        """Explicit user intent (requested != auto) resolves even with corrupt config."""
        _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-FAKE1234567890")
        _load_config_fresh()

        from hermes_cli.auth import resolve_provider

        assert resolve_provider("openrouter") == "openrouter"

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("locked", ["home", "file"])
    def test_a_corrupt_config_that_became_unreadable_still_blocks(self, tmp_path, monkeypatch, locked):
        """Nothing says the file was fixed, so it still counts as corrupt."""
        if os.geteuid() == 0:
            pytest.skip("root reads every directory")
        home, cfg = _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-...7890")
        _load_config_fresh()
        from hermes_cli import auth
        from hermes_cli.auth import AuthError, resolve_provider

        target = home if locked == "home" else cfg
        detected = auth._openrouter_auto_detected

        def _detect_then_lock(reader):  # after the config load, which would record a failure of its own
            target.chmod(0)
            return detected(reader)

        monkeypatch.setattr(auth, "_openrouter_auto_detected", _detect_then_lock)
        try:
            with pytest.raises(AuthError) as excinfo:
                resolve_provider("auto")
        finally:
            target.chmod(0o700)
        assert excinfo.value.code == "corrupt_config"

    def test_a_removed_corrupt_config_clears_the_block(self, tmp_path, monkeypatch):
        _home, cfg = _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-...7890")
        _load_config_fresh()
        cfg.unlink()

        from hermes_cli.auth import resolve_provider
        from hermes_cli.config_read_errors import _CONFIG_PARSE_FAILURES

        assert resolve_provider("auto") == "openrouter"
        assert str(cfg) not in _CONFIG_PARSE_FAILURES  # a later access error must not bring it back

    def test_a_corrupt_config_that_vanishes_and_returns_blocks_again(self, tmp_path, monkeypatch):
        """A mount that drops at the check and comes back: the unchanged file is still corrupt."""
        home, _cfg = _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-...7890")
        _load_config_fresh()
        from hermes_cli import auth
        from hermes_cli.auth import AuthError, resolve_provider

        away = tmp_path / "away"
        detected = auth._openrouter_auto_detected

        def _detect_then_unmount(reader):  # after the config load, before the check
            home.rename(away)
            return detected(reader)

        with monkeypatch.context() as patched:
            patched.setattr(auth, "_openrouter_auto_detected", _detect_then_unmount)
            assert resolve_provider("auto") == "openrouter"  # no file, nothing to protect
        assert not home.exists()
        away.rename(home)

        for _ in range(2):
            with pytest.raises(AuthError) as excinfo:
                resolve_provider("auto")
            assert excinfo.value.code == "corrupt_config"

    def test_a_failure_recorded_during_the_check_is_kept(self, tmp_path, monkeypatch):
        """Another thread may record the returned file's failure while this one still sees no file."""
        _home, cfg = _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        _load_config_fresh()
        import hermes_cli.config_read_errors as cre

        newer = (*cre._CONFIG_PARSE_FAILURES[str(cfg)][:-1], "newer failure")

        def _missing_then_recorded(path):
            cre._CONFIG_PARSE_FAILURES[str(path)] = newer
            raise FileNotFoundError(path)

        with monkeypatch.context() as patched:
            patched.setattr(cre, "_failure_version", _missing_then_recorded)
            cre.get_active_config_parse_failure()
        assert cre.get_active_config_parse_failure() == "newer failure"

    def test_probe_exception_fails_closed_on_auto_openrouter_adoption(self, tmp_path, monkeypatch):
        """#163375: a failing config-parse probe must refuse adoption, not fall open."""
        _setup_home(tmp_path, monkeypatch, CORRUPT_YAML)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-...7890")
        _load_config_fresh()

        import hermes_cli.config_read_errors as cre

        def _boom():
            raise RuntimeError("probe unavailable")

        monkeypatch.setattr(cre, "get_active_config_parse_failure", _boom)

        from hermes_cli.auth import AuthError, resolve_provider

        with pytest.raises(AuthError) as excinfo:
            resolve_provider("auto")
        assert excinfo.value.code == "corrupt_config"
