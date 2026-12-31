"""Tests for agent/file_safety.py read guards — env file blocking.

Run with:  python -m pytest tests/agent/test_file_safety.py -v
"""

from unittest.mock import patch

import pytest

from agent.file_safety import get_read_block_error


# ---------------------------------------------------------------------------
# Project-local .env file blocking (issue #20734)
# ---------------------------------------------------------------------------


class TestEnvFileReadBlocking:
    """Secret-bearing .env files must be blocked by get_read_block_error."""

    @pytest.mark.parametrize("basename", [
        ".env",
        ".env.local",
        ".env.development",
        ".env.production",
        ".env.test",
        ".env.staging",
        ".envrc",
    ])
    def test_blocked_env_basenames(self, basename):
        """All secret-bearing .env basenames are blocked regardless of directory."""
        path = f"/tmp/project/{basename}"
        error = get_read_block_error(path)
        assert error is not None, f"{basename} should be blocked"
        assert "Access denied" in error
        assert "secret-bearing" in error.lower() or "environment file" in error.lower()


    @pytest.mark.parametrize("basename", [
        ".ENV",
        ".Env.Local",
        ".ENV.PRODUCTION",
        ".ENVRC",
    ])
    def test_blocked_env_basenames_case_insensitive(self, basename):
        """Secret-bearing .env basenames are blocked regardless of case."""
        error = get_read_block_error(f"/tmp/project/{basename}")
        assert error is not None, f"{basename} should be blocked"
        assert "Access denied" in error
        assert "environment file" in error.lower()


    def test_env_backup_copies_hermes_writes_are_blocked(self, tmp_path, monkeypatch):
        """The copies the config migrations leave behind hold the same secrets as ``.env``."""
        from hermes_cli.config_backups import backup_config
        from hermes_cli.post_update import _backup_existing

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        env = tmp_path / ".env"
        env.write_text("FAKE_KEY=tok-TEST\n", encoding="utf-8")
        copies = [_backup_existing((env,))[env], backup_config(env, "pre-docker-migrate")]
        for copy in copies:
            assert copy is not None and copy != env and copy.is_file()
            assert "environment file" in (get_read_block_error(str(copy)) or ""), copy

    @pytest.mark.parametrize("basename", [".env.bak", ".ENV.BAK-20261214T122529Z", ".env.bak-20261214T122529Z.1"])
    def test_env_backup_names_are_blocked_anywhere(self, basename):
        assert get_read_block_error(f"/tmp/project/{basename}") is not None

    @pytest.mark.parametrize("basename", [".env.sample", ".env.template", "env.bak", "notes.env.bak.md"])
    def test_env_templates_and_lookalikes_stay_readable(self, basename):
        assert get_read_block_error(f"/tmp/project/{basename}") is None

    def test_allowed_env_example(self):
        """"The .env.example file is explicitly allowed — it's documentation, not a secret."""
        error = get_read_block_error("/tmp/project/.env.example")
        assert error is None


# ---------------------------------------------------------------------------
# Existing cache-file blocking (regression — must still work)
# ---------------------------------------------------------------------------


class TestCacheFileReadBlocking:
    """Internal Hermes cache files must remain blocked."""

    def test_hub_index_cache_blocked(self, tmp_path):
        """Hub index-cache reads are blocked."""
        hermes_home = tmp_path / ".hermes"
        cache = hermes_home / "skills" / ".hub" / "index-cache" / "data.json"
        cache.parent.mkdir(parents=True)
        cache.write_text("{}")

        with patch("agent.file_safety._hermes_home_path", return_value=hermes_home):
            error = get_read_block_error(str(cache))
            assert error is not None
            assert "internal Hermes cache" in error

    def test_hub_directory_blocked(self, tmp_path):
        """Hub directory reads are blocked."""
        hermes_home = tmp_path / ".hermes"
        hub = hermes_home / "skills" / ".hub" / "metadata.json"
        hub.parent.mkdir(parents=True)
        hub.write_text("{}")

        with patch("agent.file_safety._hermes_home_path", return_value=hermes_home):
            error = get_read_block_error(str(hub))
            assert error is not None


class TestContextLocalHomeOverride:
    """Path resolution follows get_hermes_home()'s context-local override, not HERMES_HOME."""

    def test_hermes_home_path_follows_context_local_home_override(self, tmp_path, monkeypatch):
        from agent.file_safety import _hermes_home_path
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "env-home"))
        override = tmp_path / "override-home"
        token = set_hermes_home_override(override)
        try:
            assert _hermes_home_path().resolve() == override.resolve()
        finally:
            reset_hermes_home_override(token)

    @pytest.mark.parametrize("getter_name", ["get_hermes_home", "get_default_hermes_root"])
    def test_constants_path_propagates_getter_failure_instead_of_substituting_home(
        self, tmp_path, monkeypatch, getter_name
    ):
        """A failing hermes_constants getter raises; no hardcoded ~/.hermes fallback is returned."""
        import hermes_constants
        from agent.file_safety import _constants_path

        monkeypatch.setenv("HOME", str(tmp_path))

        def _fail():
            raise RuntimeError("constant unavailable")

        monkeypatch.setattr(hermes_constants, getter_name, _fail)
        with pytest.raises(RuntimeError, match="constant unavailable"):
            _constants_path(getter_name)
