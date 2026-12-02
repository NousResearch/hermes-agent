"""Behavioral tests for the live-config test-isolation guard (write-boundary enforcement).

Background: external plugins and test suites that run without the hermetic conftest (or where
HERMES_HOME was unset or restored to live) resolve ``get_config_path()`` / ``save_config()`` to the
developer's REAL ``~/.hermes/config.yaml``. A test that writes dummy YAML there wipes live providers,
credentials and models.

Write-boundary enforcement:
- Query accessors (``get_config_path``, ``get_env_path``) stay pure and never raise.
- Every mutation path (``atomic_config_write``, ``atomic_config_replace``, ``save_config``,
  ``save_env_value``, ``remove_env_value``) fails hard with ``RuntimeError`` when it targets a
  production Hermes root while a test runner is active.

The in-tree suite may not touch the real Hermes home at all (``tests/home_io_guard.py``), so these
tests name a temporary directory as the "production" root through the guard's own deny-root knob
(``_CONFIG_GUARD_EXTRA_DENY_ROOTS``). The real-root derivation is tested by redirecting
``os.path.expanduser``.
"""

import os
from pathlib import Path

import pytest

import hermes_cli.config as hermes_config
from hermes_cli.config import (
    atomic_config_replace,
    atomic_config_write,
    get_config_path,
    get_env_path,
    remove_env_value,
    require_readable_config_before_write,
    save_config,
    save_env_value,
)

GUARD = "live-system guard"


@pytest.fixture
def prod_root(tmp_path, monkeypatch):
    """A temporary directory the guard treats as the real production Hermes root."""
    root = (tmp_path / "production-hermes").resolve()
    root.mkdir()
    monkeypatch.setattr(hermes_config, "_CONFIG_GUARD_EXTRA_DENY_ROOTS", (root,))
    return root


class TestPureQueryAccessorsUnrestricted:
    def test_get_config_path_under_production_home_does_not_raise(self, prod_root, monkeypatch):
        """get_config_path() is a pure path query and does not raise when it points at production."""
        monkeypatch.setenv("HERMES_HOME", str(prod_root))
        assert get_config_path().resolve() == (prod_root / "config.yaml").resolve()

    def test_get_env_path_under_production_home_does_not_raise(self, prod_root, monkeypatch):
        """get_env_path() is a pure path query and does not raise when it points at production."""
        monkeypatch.setenv("HERMES_HOME", str(prod_root))
        assert get_env_path().resolve() == (prod_root / ".env").resolve()


class TestProductionConfigMutationRefused:
    def test_explicit_production_config_write_raises(self, prod_root):
        with pytest.raises(RuntimeError, match=GUARD):
            atomic_config_write(prod_root / "config.yaml", {"model": {"default": "test"}})
        assert not (prod_root / "config.yaml").exists()

    def test_full_replace_of_production_config_raises(self, prod_root):
        """atomic_config_replace shares the writer choke point with atomic_config_write."""
        with pytest.raises(RuntimeError, match=GUARD):
            atomic_config_replace(prod_root / "config.yaml", {"model": {"default": "test"}})
        assert not (prod_root / "config.yaml").exists()

    def test_production_profile_config_write_raises(self, prod_root):
        """Profile configs under the production root are production too."""
        with pytest.raises(RuntimeError, match=GUARD):
            atomic_config_write(
                prod_root / "profiles" / "work" / "config.yaml",
                {"model": {"default": "test"}},
            )

    def test_require_readable_production_config_raises(self, prod_root):
        """The pre-write readability check refuses before any read-then-write."""
        with pytest.raises(RuntimeError, match=GUARD):
            require_readable_config_before_write(prod_root / "config.yaml")

    def test_unnormalized_production_path_raises(self, prod_root):
        """Unnormalized spellings of a production path resolve and refuse."""
        sneaky = prod_root / "subdir" / ".." / "config.yaml"
        with pytest.raises(RuntimeError, match=GUARD):
            atomic_config_write(sneaky, {"model": {"default": "test"}})

    def test_save_config_under_production_home_raises(self, prod_root, monkeypatch):
        """save_config() fails closed if HERMES_HOME points at production."""
        monkeypatch.setenv("HERMES_HOME", str(prod_root))
        with pytest.raises(RuntimeError, match=GUARD):
            save_config({"agent": {"max_turns": 500}})
        assert not (prod_root / "config.yaml").exists()

    def test_save_env_value_under_production_home_raises(self, prod_root, monkeypatch):
        """save_env_value() fails closed if HERMES_HOME points at production."""
        monkeypatch.setenv("HERMES_HOME", str(prod_root))
        with pytest.raises(RuntimeError, match=GUARD):
            save_env_value("DUMMY_KEY", "dummy_val")
        assert not (prod_root / ".env").exists()

    def test_remove_env_value_under_production_home_raises(self, prod_root, monkeypatch):
        """remove_env_value() refuses to rewrite a production .env."""
        env_file = prod_root / ".env"
        env_file.write_text("KEEP_ME=1\nDUMMY_KEY=x\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(prod_root))
        with pytest.raises(RuntimeError, match=GUARD):
            remove_env_value("DUMMY_KEY")
        assert env_file.read_text(encoding="utf-8") == "KEEP_ME=1\nDUMMY_KEY=x\n"

    def test_every_env_rewrite_goes_through_the_guarded_writer(self, prod_root):
        """All .env rewrites (sanitiser, setters, migrations) share one writer, which refuses."""
        with pytest.raises(RuntimeError, match=GUARD):
            hermes_config._write_env_lines(prod_root / ".env", ["A=1\n"], preserve_mode=False)
        assert not (prod_root / ".env").exists()


class TestRealRootDerivation:
    def test_default_root_comes_from_the_process_home_not_path_home(self, tmp_path, monkeypatch):
        """The default deny root follows HOME via os.path.expanduser, which tests never rewrite."""
        fake_home = tmp_path / "account-home"
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(fake_home) if p == "~" else p)
        monkeypatch.setattr(hermes_config.sys, "platform", "linux")
        assert hermes_config._real_platform_config_root() == (fake_home / ".hermes").resolve()

    def test_hermetic_home_set_after_import_is_not_production(self, tmp_path, monkeypatch):
        """A test that points HOME and HERMES_HOME at its own tempdir stays writable.

        The default root is pinned at import; re-reading HOME per write would classify the
        tempdir as production (false positive) and break hermetic tests that redirect HOME.
        """
        pinned = hermes_config._REAL_CONFIG_ROOT_AT_IMPORT
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(tmp_path) if p == "~" else p)
        assert hermes_config._production_config_roots()[0] == pinned
        hermes_config._ensure_config_test_isolation(tmp_path / ".hermes" / "config.yaml")
        hermes_config._ensure_config_test_isolation(tmp_path / ".hermes" / ".env")

    @pytest.mark.parametrize(
        "relative, expected",
        [
            ("config.yaml", True),
            (".env", True),
            ("profiles/work/config.yaml", True),
            ("profiles/work/.env", True),
            ("profiles/work/sub/config.yaml", False),
            ("hermes-agent/config.yaml", False),
            ("config.yaml.bak", False),
        ],
    )
    def test_only_config_and_env_files_of_a_root_or_profile_match(self, tmp_path, relative, expected):
        root = tmp_path.resolve()
        assert hermes_config._is_production_config_or_env(root / relative, root) is expected


class TestHermeticConfigPathsAllowed:
    def test_tmp_config_write_works(self, prod_root, tmp_path):
        """A write outside every deny root succeeds."""
        target = tmp_path / "config.yaml"
        atomic_config_write(target, {"model": {"default": "hermetic-model"}})
        assert "hermetic-model" in target.read_text(encoding="utf-8")

    def test_tmp_hermes_home_save_config_works(self, prod_root, tmp_path, monkeypatch):
        fake_home = tmp_path / "hermetic-home"
        fake_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(fake_home))
        path = get_config_path()
        assert str(fake_home) in str(path)
        save_config({"model": {"default": "hermetic-model"}})
        assert "hermetic-model" in path.read_text(encoding="utf-8")

    def test_tmp_hermes_home_save_env_value_works(self, prod_root, tmp_path, monkeypatch):
        fake_home = tmp_path / "hermetic-home"
        fake_home.mkdir(exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(fake_home))
        save_env_value("TEST_SECRET_KEY", "test_secret_val")
        assert "TEST_SECRET_KEY" in (fake_home / ".env").read_text(encoding="utf-8")


class TestBypassOptions:
    def test_env_var_bypass_allows_production_path(self, prod_root, monkeypatch):
        """HERMES_ALLOW_TEST_WRITES_TO_REAL_HOME=1 bypasses the guard (checked without a real write)."""
        monkeypatch.setenv("HERMES_ALLOW_TEST_WRITES_TO_REAL_HOME", "1")
        hermes_config._ensure_config_test_isolation(prod_root / "config.yaml")

    def test_module_bypass_flag_allows_production_path(self, prod_root, monkeypatch):
        """The flag that the live_system_guard_bypass marker sets disables the guard."""
        monkeypatch.setattr(hermes_config, "_CONFIG_GUARD_BYPASS", True)
        hermes_config._ensure_config_test_isolation(prod_root / "config.yaml")

    @pytest.mark.live_system_guard_bypass
    def test_live_system_guard_bypass_marker_wires_the_config_guard(self):
        """The conftest fixture maps the marker onto the config guard as well as the state-db guard."""
        assert hermes_config._CONFIG_GUARD_BYPASS is True


class TestNotUnderTestRunner:
    def test_guard_is_inert_without_a_test_runner(self, prod_root, monkeypatch):
        """Production code paths (no pytest or unittest active) are never affected."""
        monkeypatch.setattr(hermes_config, "_running_under_test", lambda: False)
        hermes_config._ensure_config_test_isolation(prod_root / "config.yaml")


class TestExternalPluginReproductionScenario:
    def test_unisolated_plugin_test_fails_closed_on_mutation(self, prod_root, monkeypatch):
        """Reported incident: a helper restores HERMES_HOME to the live root.

        get_config_path() resolves cleanly (pure query), but save_config() and
        atomic_config_write() raise BEFORE any file mutation.
        """
        monkeypatch.setenv("HERMES_HOME", str(prod_root))
        cfg_path = get_config_path()
        assert cfg_path.resolve() == (prod_root / "config.yaml").resolve()

        with pytest.raises(RuntimeError, match=GUARD):
            save_config({"agent": {"max_turns": "500"}})
        with pytest.raises(RuntimeError, match=GUARD):
            atomic_config_write(cfg_path, {"agent": {"max_turns": "500"}})
        assert not cfg_path.exists()
