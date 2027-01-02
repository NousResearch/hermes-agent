"""Guards for ``get_external_skills_dirs`` mtime-based memo.

``get_external_skills_dirs()`` is called once per skill during banner
construction and tool registration — on a typical install that's 120+
calls.  Without caching, each call re-reads + YAML-parses the full
config.yaml (~85ms each, 10+ seconds total).  This test pins the
behavior: first call parses, subsequent calls return cached result,
cache invalidates when config.yaml's mtime changes.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from agent import skill_utils
from agent.skill_utils import (
    _external_dirs_cache_clear,
    get_external_skills_dirs,
)


@pytest.fixture
def hermes_home_with_config(tmp_path, monkeypatch):
    """Isolated ``~/.hermes/`` with a config.yaml referencing one external dir."""
    home = tmp_path / ".hermes"
    home.mkdir()
    external = tmp_path / "external_skills"
    external.mkdir()

    config = home / "config.yaml"
    config.write_text(
        "skills:\n"
        f"  external_dirs:\n"
        f"    - {external}\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _external_dirs_cache_clear()
    yield home, external, config
    _external_dirs_cache_clear()






def test_an_unreadable_external_dir_is_skipped(hermes_home_with_config, monkeypatch):
    """One link the process may not follow (Windows WinError 448) must not fail the readable dirs."""
    _home, external, config = hermes_home_with_config
    blocked = external.parent / "blocked"
    blocked.mkdir()
    config.write_text(f"skills:\n  external_dirs:\n    - {blocked}\n    - {external}\n", encoding="utf-8")
    real_realpath = os.path.realpath

    def fake_realpath(path, *args, **kwargs):
        if Path(path) == blocked:
            raise OSError(448, "untrusted mount point", str(path))
        return real_realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", fake_realpath)
    assert get_external_skills_dirs() == [external.resolve()]


def test_cache_invalidates_on_mtime_change(hermes_home_with_config):
    """A config.yaml edit invalidates the cache on the next call."""
    _home, external, config = hermes_home_with_config
    other = external.parent / "other_skills"
    other.mkdir()

    # Prime cache with original contents.
    first = get_external_skills_dirs()
    assert first == [external.resolve()]

    # Rewrite config; bump mtime forward explicitly so filesystems with
    # coarse mtime granularity still register the change on fast test
    # systems.
    config.write_text(
        "skills:\n"
        f"  external_dirs:\n"
        f"    - {other}\n",
        encoding="utf-8",
    )
    stat = config.stat()
    future = stat.st_atime + 10
    os.utime(config, (future, future))

    second = get_external_skills_dirs()
    assert second == [other.resolve()]






def test_symlink_retarget_and_late_dir_seen_without_config_edit(tmp_path, monkeypatch):
    """A ``current`` symlink retargeted (or a dir created) after the first call is seen on the
    next one even though config.yaml never changed."""
    home = tmp_path / ".hermes"
    home.mkdir()
    gen1, gen2, late = tmp_path / "gen1", tmp_path / "gen2", tmp_path / "late"
    gen1.mkdir()
    gen2.mkdir()
    current = tmp_path / "current"
    current.symlink_to(gen1)
    (home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {current}\n    - {late}\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    _external_dirs_cache_clear()
    assert get_external_skills_dirs() == [gen1.resolve()]

    tmp_link = tmp_path / "current.new"
    tmp_link.symlink_to(gen2)
    os.replace(tmp_link, current)
    late.mkdir()
    assert get_external_skills_dirs() == [gen2.resolve(), late.resolve()]
    _external_dirs_cache_clear()


def test_cache_key_is_per_config_path(tmp_path, monkeypatch):
    """Two different HERMES_HOMEs keep separate cache entries."""
    home_a = tmp_path / "home_a" / ".hermes"
    home_a.mkdir(parents=True)
    ext_a = tmp_path / "ext_a"
    ext_a.mkdir()
    (home_a / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {ext_a}\n", encoding="utf-8"
    )

    home_b = tmp_path / "home_b" / ".hermes"
    home_b.mkdir(parents=True)
    ext_b = tmp_path / "ext_b"
    ext_b.mkdir()
    (home_b / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {ext_b}\n", encoding="utf-8"
    )

    _external_dirs_cache_clear()

    monkeypatch.setenv("HERMES_HOME", str(home_a))
    assert get_external_skills_dirs() == [ext_a.resolve()]

    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert get_external_skills_dirs() == [ext_b.resolve()]

    # And switching back still works — both entries coexist in the cache.
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    assert get_external_skills_dirs() == [ext_a.resolve()]
