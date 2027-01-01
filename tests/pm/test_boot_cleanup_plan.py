"""The container start re-owns every file of a dependency tree only before something changes it.

That full walk took 58 minutes on a NAS with hard drives. A refresh that is only retried (started
offline after an image update, or with no room for the rebuild) deletes nothing, so it must not
bring the walk back on every start.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

PYPROJECT = (
    '[project]\nname="baked"\nversion="1"\n'
    '[project.optional-dependencies]\nall=[]\nmessaging=[]\nfal=[]\n'
)
IMAGE = ["all", "messaging"]
WITH_AN_EXTRA = ["all", "fal", "messaging"]  # a selection the image's own environment does not cover


@pytest.fixture
def install(tmp_path, monkeypatch):
    """An image recording ``IMAGE``, with room on the volume and its uv cache already merged."""
    import pm.packages
    from pm import paths
    from pm.lock import Facts
    from pm.packages import Venv

    root = tmp_path / "hermes"
    (root / "venv").mkdir(parents=True)
    (root / "venv" / "pyvenv.cfg").touch()
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: root)
    monkeypatch.setattr(paths, "store_root", lambda: store)
    monkeypatch.setattr(Venv, "expected_stamp",
                        lambda self, extras, plugin_dirs=None: "stamp:" + ",".join(sorted(extras)))
    monkeypatch.setattr(pm.packages, "uv_cache_seed_bytes", lambda: 0)
    _free(monkeypatch, 1 << 40)
    Facts(store / "facts.json").record_state("venv", "stamp:" + ",".join(IMAGE), IMAGE)
    return root


def _free(monkeypatch, free: int) -> None:
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda path: SimpleNamespace(total=1 << 40, used=(1 << 40) - free, free=free))


def _generation(root: Path, name: str) -> Path:
    """A generation on the volume that the collector may remove once nothing selects it."""
    from pm.environments import install_state_dir

    venv = install_state_dir(root) / "environments" / name / "venv"
    venv.mkdir(parents=True)
    (venv / "pyvenv.cfg").touch()
    (venv.parent / ".lease-managed").touch()
    return venv


def _record(root: Path, stamp: str, extras: list[str], environment: Path | None = None) -> None:
    from pm.environments import runtime_facts_path
    from pm.lock import Facts

    Facts(runtime_facts_path(root)).record_state("venv", stamp, extras, environment=environment)


def _offline(monkeypatch) -> None:
    import pm.client

    def no_network(*args, **kwargs):
        raise RuntimeError("uv sync exited 1: no network")

    monkeypatch.setattr(pm.client, "sync_venv", no_network)


def test_a_refresh_that_keeps_failing_offline_names_no_tree_after_its_first_start(install, monkeypatch):
    from hermes_cli.runtime_state import collect_generations
    from pm.recovery import boot_cleanup_trees, refresh_dependencies

    root = install
    previous = _generation(root, "previous-image")
    _record(root, "previous-image", WITH_AN_EXTRA, environment=previous)
    _offline(monkeypatch)

    # The first start drops the previous image's generation, so that tree is repaired once.
    assert boot_cleanup_trees(root) == ["installs"]
    assert refresh_dependencies(root) == "fallback"
    assert collect_generations(root, min_age_seconds=0) == [previous.parent]

    for _ in range(2):  # every later start only retries the build
        assert boot_cleanup_trees(root) == []
        assert refresh_dependencies(root) == "fallback"
        assert collect_generations(root, min_age_seconds=0) == []


def test_a_refresh_with_no_room_for_the_rebuild_names_no_tree(install, monkeypatch):
    import pm.packages
    from pm.recovery import boot_cleanup_trees, refresh_dependencies

    root = install
    _record(root, "stale", WITH_AN_EXTRA)
    monkeypatch.setattr(pm.packages, "uv_cache_seed_bytes", lambda: 1 << 62)
    _offline(monkeypatch)

    assert boot_cleanup_trees(root) == []
    assert refresh_dependencies(root) == "fallback"


def test_a_selection_that_is_current_names_only_a_generation_left_to_collect(install):
    from pm.recovery import boot_cleanup_trees

    root = install
    current = _generation(root, "current")
    _record(root, "stamp:" + ",".join(WITH_AN_EXTRA), WITH_AN_EXTRA, environment=current)
    assert boot_cleanup_trees(root) == []

    _generation(root, "superseded")
    assert boot_cleanup_trees(root) == ["installs"]


def test_a_volume_that_records_no_selection_names_only_a_generation_left_to_collect(install):
    from pm.recovery import boot_cleanup_trees

    root = install
    assert boot_cleanup_trees(root) == []

    _generation(root, "abandoned")
    assert boot_cleanup_trees(root) == ["installs"]


def test_booting_the_image_environment_names_the_cache_and_the_generation_it_drops(install):
    from pm.packages import uv_cache_path
    from pm.recovery import boot_cleanup_trees, refresh_dependencies

    root = install
    previous = _generation(root, "previous-image")
    _record(root, "previous-image", IMAGE, environment=previous)
    (uv_cache_path() / "archive-v0").mkdir(parents=True)

    assert boot_cleanup_trees(root) == ["cache", "installs"]
    assert refresh_dependencies(root) == "image"
    assert not uv_cache_path().exists()


def test_a_rebuild_that_first_merges_the_image_cache_names_the_cache(install, monkeypatch):
    import pm.packages
    from pm.recovery import boot_cleanup_trees

    root = install
    _record(root, "stale", WITH_AN_EXTRA)
    monkeypatch.setattr(pm.packages, "uv_cache_seed_bytes", lambda: 4096)

    assert boot_cleanup_trees(root) == ["cache"]


def test_a_fallback_on_a_full_volume_names_the_cache_it_frees(install, monkeypatch):
    import pm.packages
    from pm.packages import uv_cache_path
    from pm.recovery import REBUILD_HEADROOM_BYTES, boot_cleanup_trees, refresh_dependencies

    root = install
    _record(root, "stale", WITH_AN_EXTRA)
    (uv_cache_path() / "archive-v0").mkdir(parents=True)
    monkeypatch.setattr(pm.packages, "uv_cache_seed_bytes", lambda: 1 << 20)
    _free(monkeypatch, REBUILD_HEADROOM_BYTES - 1)
    _offline(monkeypatch)

    assert boot_cleanup_trees(root) == ["cache"]
    assert refresh_dependencies(root) == "fallback"
    assert not uv_cache_path().exists()


def test_a_rebuild_that_fills_the_volume_has_its_cache_removal_finished(install, monkeypatch):
    """Only the failed build fills the volume, so nothing repaired the cache before its removal."""
    import pm.client
    from pm.packages import uv_cache_path
    from pm.recovery import (boot_cleanup_trees, finish_uv_cache_removal, refresh_dependencies,
                             uv_cache_removal_unfinished)

    root = install
    _record(root, "stale", WITH_AN_EXTRA)
    kept = uv_cache_path() / "archive-v0" / "package"
    kept.mkdir(parents=True)
    assert boot_cleanup_trees(root) == [] and not uv_cache_removal_unfinished()

    def fills_the_volume(*args, **kwargs):
        _free(monkeypatch, 0)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pm.client, "sync_venv", fills_the_volume)
    # The removal stops at a folder the service user does not own.
    rmtree = shutil.rmtree
    monkeypatch.setattr(shutil, "rmtree", lambda path, **kwargs: None)

    assert refresh_dependencies(root) == "fallback"
    assert kept.is_dir() and uv_cache_removal_unfinished()

    monkeypatch.setattr(shutil, "rmtree", rmtree)  # the entrypoint repaired the cache
    finish_uv_cache_removal(root)
    assert not uv_cache_path().exists() and not uv_cache_removal_unfinished()
