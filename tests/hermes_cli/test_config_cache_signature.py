"""#111105: a config.yaml replacement that keeps mtime and size (``cp -p``, ``rsync -t``, a
timestamp-pinning writer) must still invalidate the load_config() cache, while an unchanged
file keeps serving the cached object."""
import os
import shutil
from unittest.mock import patch

from hermes_cli import config as config_mod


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
    is still a private copy, and creating the file is picked up (adapted from #133709)."""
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
            assert len(builds) == 1  # served from the cache after the first build
        (tmp_path / "config.yaml").write_text("model:\n  default: created-later\n", encoding="utf-8")
        assert config_mod.load_config_readonly()["model"]["default"] == "created-later"
