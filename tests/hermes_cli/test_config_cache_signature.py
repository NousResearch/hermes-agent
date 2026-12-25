"""#111105: a config.yaml replacement that keeps mtime and size (``cp -p``, ``rsync -t``, a
timestamp-pinning writer) must still invalidate the load_config() cache, while an unchanged
file keeps serving the cached object."""
import os
import shutil
from unittest.mock import patch

import pytest

from hermes_cli import config as config_mod
from hermes_constants import mark_named_profile_deleted, reset_hermes_home_override, set_hermes_home_override


def _replace_pinning_mtime(path, content: str) -> None:
    before = path.stat()
    other = path.with_name("other.yaml")
    other.write_text(content, encoding="utf-8")
    # ctime ticks at the kernel's coarse clock (~4 ms): an in-place rewrite inside the tick of the
    # cached read leaves every stat field equal. Wait until the fs clock has passed that ctime.
    while other.stat().st_ctime_ns <= before.st_ctime_ns:
        os.utime(other)
    shutil.copy2(other, path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_load_config_sees_replacement_with_pinned_mtime_and_size(tmp_path):
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        config_mod._LOAD_CONFIG_CACHE.clear()
        config_mod._RAW_CONFIG_CACHE.clear()
        cfg = tmp_path / "config.yaml"
        cfg.write_text("model:\n  default: aaaa-route\n", encoding="utf-8")
        first = config_mod._load_config_impl(want_deepcopy=False)
        assert config_mod._load_config_impl(want_deepcopy=False) is first  # unchanged file: cache hit
        _replace_pinning_mtime(cfg, "model:\n  default: bbbb-route\n")
        assert config_mod.load_config()["model"]["default"] == "bbbb-route"


def test_home_without_config_file_caches_defaults_and_keeps_reads_isolated(tmp_path):
    """No config.yaml and no managed file: defaults are built once, yet every read (readonly too)
    is still a private copy. Creating and deleting the file invalidate the cache (adapted from #133709)."""
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path), "HERMES_MANAGED_DIR": str(tmp_path / "none")}):
        config_mod._LOAD_CONFIG_CACHE.clear()
        config_mod._RAW_CONFIG_CACHE.clear()
        builds = []
        real = config_mod._canonicalize_config
        with patch.object(config_mod, "_canonicalize_config", lambda c: builds.append(1) or real(c)):
            ro = config_mod.load_config_readonly()
            ro["e94_leak"] = 1
            ro["display"]["skin"] = "LEAK"
            for read in (config_mod.load_config_readonly, config_mod.load_config):
                fresh = read()
                assert "e94_leak" not in fresh and fresh["display"]["skin"] != "LEAK"
                assert type(fresh) is config_mod.EmptyConfigRead and fresh._empty
            writable = config_mod.load_config()
            writable["terminal"]["backend"] = "mutated-backend"
            assert config_mod.load_config()["terminal"]["backend"] != "mutated-backend"
            assert len(builds) == 1  # served from the cache after the first build
        path = tmp_path / "config.yaml"
        path.write_text("model:\n  default: created-later\n", encoding="utf-8")
        assert config_mod.load_config_readonly()["model"]["default"] == "created-later"
        created = config_mod.load_config()
        assert not isinstance(created, config_mod.EmptyConfigRead)
        assert created["model"]["default"] == "created-later"
        path.unlink()
        deleted = config_mod.load_config()
        assert isinstance(deleted, config_mod.EmptyConfigRead) and deleted._empty
        assert deleted["model"] == ro["model"]


def test_cached_defaults_still_initialize_the_home_and_apply_its_redaction_policy(tmp_path):
    """A plugin's explicit-path read may build the cached defaults first; the profile's own next load
    must still create its directories and replace the policy left by a since-deleted config.yaml."""
    from agent import redact
    from hermes_cli.plugin_sdk.policy import HostPolicy
    from hermes_cli.session_listing import show_subagent_sessions

    home = tmp_path / ".hermes" / "profiles" / "p"
    home.mkdir(parents=True)
    cfg = home / "config.yaml"
    cfg.write_text("security:\n  redact_secrets: false\n", encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path / ".hermes"), "HERMES_MANAGED_DIR": str(tmp_path / "none")}):
        token = set_hermes_home_override(str(home))
        try:
            redact.resolve_profile_policy(home)
            assert not redact._redact_enabled()
            cfg.unlink()
            shutil.rmtree(home / "sessions")
            config_mod._HERMES_HOME_ENSURED.discard(str(home))
            HostPolicy(lambda: home).host_setting("display.language")
            show_subagent_sessions(home)
            assert redact._redact_enabled()
            assert (home / "sessions").is_dir()
        finally:
            reset_hermes_home_override(token)


@pytest.mark.parametrize("retire", [shutil.rmtree, mark_named_profile_deleted], ids=["removed", "tombstoned"])
def test_cached_defaults_do_not_outlive_a_deleted_profile(tmp_path, retire):
    """A process still bound to a deleted profile that never had a config.yaml gets the error, not defaults."""
    home = tmp_path / ".hermes" / "profiles" / "p"
    home.mkdir(parents=True)
    with patch.dict(os.environ, {"HERMES_HOME": str(home), "HERMES_MANAGED_DIR": str(tmp_path / "none")}):
        config_mod.load_config()
        retire(home)
        for read in (config_mod.load_config, config_mod.load_config_readonly):
            with pytest.raises(FileNotFoundError, match="Named profile home does not exist"):
                read()
