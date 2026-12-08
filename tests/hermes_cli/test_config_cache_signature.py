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


def test_a_settled_cache_hit_stats_config_yaml_once(tmp_path, monkeypatch):
    """A cache check is one stat of config.yaml: the signature that keys the cache also decides
    whether the file is racily fresh (a second stat per check was half the per-turn config cost)."""
    from pathlib import Path

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config_mod._LOAD_CONFIG_CACHE.clear()
    config_mod._RAW_CONFIG_CACHE.clear()
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model:\n  default: aaaa-route\n", encoding="utf-8")
    settled = cfg.stat().st_mtime_ns - 10_000_000_000
    os.utime(cfg, ns=(settled, settled))
    config_mod.load_config_readonly()
    config_mod.read_raw_config_readonly()

    stats = []
    real_stat = Path.stat

    def counting_stat(self, *args, **kwargs):
        if self == cfg:
            stats.append(self)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", counting_stat)
    for reader in (config_mod.load_config_readonly, config_mod.read_raw_config_readonly):
        stats.clear()
        assert reader()["model"]["default"] == "aaaa-route"
        assert len(stats) == 1, reader.__name__
