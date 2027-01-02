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
    import pm.recovery
    from pm import paths
    from pm.lock import Facts
    from pm.packages import Venv

    monkeypatch.setattr(pm.recovery, "_uv_cache_removal_started", False)  # one process per container start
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


def _stops_part_way(monkeypatch, freed: int):
    """A cache removal that stops at a folder the service user does not own, after freeing ``freed``."""
    rmtree = shutil.rmtree

    def partial(path, **kwargs):
        _free(monkeypatch, freed)

    monkeypatch.setattr(shutil, "rmtree", partial)
    return rmtree


def _full_volume_fallback(root: Path, monkeypatch) -> Path:
    """A selection whose rebuild fails on a volume with no room left; returns a folder in its uv cache."""
    from pm.packages import uv_cache_path
    from pm.recovery import REBUILD_HEADROOM_BYTES

    _record(root, "previous-image", WITH_AN_EXTRA)
    kept = uv_cache_path() / "archive-v0" / "package"
    kept.mkdir(parents=True)
    _free(monkeypatch, REBUILD_HEADROOM_BYTES - 1)
    _offline(monkeypatch)
    return kept


def _selection(root: Path) -> dict:
    from pm.environments import runtime_facts_path
    from pm.lock import Facts

    return Facts(runtime_facts_path(root)).get("venv")


def test_a_removal_that_freed_room_without_finishing_is_still_finished(install, monkeypatch):
    """The part that was removed can free enough that the volume no longer reads as full."""
    from pm.packages import uv_cache_path
    from pm.recovery import finish_uv_cache_removal, refresh_dependencies, uv_cache_removal_unfinished

    root = install
    kept = _full_volume_fallback(root, monkeypatch)
    rmtree = _stops_part_way(monkeypatch, freed=1 << 40)

    assert refresh_dependencies(root) == "fallback"
    assert kept.is_dir() and uv_cache_removal_unfinished()

    monkeypatch.setattr(shutil, "rmtree", rmtree)  # the entrypoint repaired the cache
    finish_uv_cache_removal(root)  # with plenty of room free by now
    assert not uv_cache_path().exists() and not uv_cache_removal_unfinished()


def test_a_removal_that_left_no_room_for_the_record_is_finished_and_then_recorded(install, monkeypatch):
    """The record is the write that fails on a full volume, so the refresh raises before it returns."""
    from pm.lock import Facts
    from pm.packages import uv_cache_path
    from pm.recovery import finish_uv_cache_removal, refresh_dependencies, uv_cache_removal_unfinished

    root = install
    kept = _full_volume_fallback(root, monkeypatch)
    rmtree = _stops_part_way(monkeypatch, freed=0)
    record_state = Facts.record_state

    def no_room(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Facts, "record_state", no_room)
    with pytest.raises(OSError, match="No space left"):
        refresh_dependencies(root)
    assert kept.is_dir() and uv_cache_removal_unfinished()
    assert _selection(root)["stamp"] == "previous-image"  # the previous image's build is still selected

    monkeypatch.setattr(shutil, "rmtree", rmtree)  # the entrypoint repaired the cache
    monkeypatch.setattr(Facts, "record_state", record_state)  # and removing it made room
    finish_uv_cache_removal(root)
    assert not uv_cache_path().exists()
    assert _selection(root) == {"stamp": "stale", "extras": WITH_AN_EXTRA}


def test_a_refresh_that_fails_before_its_fallback_keeps_the_cache(install, monkeypatch):
    """Only a removal the fallback started is finished: any other failure leaves the cache alone."""
    from pm.environments import runtime_facts_path
    from pm.recovery import refresh_dependencies, uv_cache_removal_unfinished

    root = install
    kept = _full_volume_fallback(root, monkeypatch)
    runtime_facts_path(root).write_text("not json", encoding="utf-8")

    with pytest.raises(Exception):  # whatever the unreadable record raises
        refresh_dependencies(root)
    assert kept.is_dir() and not uv_cache_removal_unfinished()


@pytest.mark.parametrize("failure", [
    PermissionError(13, "Permission denied"),
    RuntimeError("venv: uv sync exited 2: error: Failed to read directory `/opt/data/cache/uv/archive-v0/x/sub`\n"
                 "  Caused by: Permission denied (os error 13)"),
    RuntimeError("venv: uv sync exited 2: error: Failed to install: pkg-1.0-py3-none-any.whl (pkg==1.0)\n"
                 "  Caused by: failed to hardlink file from /opt/data/cache/uv/archive-v0/x/pkg/__init__.py\n"
                 "  Caused by: Operation not permitted (os error 1)"),
], ids=["os-error", "uv-report", "uv-link-report"])
def test_a_rebuild_that_cannot_read_the_cache_is_handed_back_once_for_a_repair(install, monkeypatch, failure):
    """A rebuild that merges nothing is not held for the full check, so the first sign is the build failing."""
    import pm.client
    from pm.recovery import boot_cleanup_trees, refresh_dependencies

    root = install
    _record(root, "previous-image", WITH_AN_EXTRA)
    before = _selection(root)
    builds = []

    def unreadable_until_repaired(*args, **kwargs):
        builds.append(1)
        if len(builds) == 1:
            raise failure

    monkeypatch.setattr(pm.client, "sync_venv", unreadable_until_repaired)

    assert boot_cleanup_trees(root) == []  # every offline retry would wait for the walk otherwise
    assert refresh_dependencies(root, retry_unreadable=True) == "unreadable"
    assert _selection(root) == before  # nothing recorded: this start has not fallen back
    assert refresh_dependencies(root) == "rebuilt"  # after the entrypoint's repair


def test_a_rebuild_that_still_cannot_read_the_cache_after_the_repair_falls_back(install, monkeypatch):
    import pm.client
    from pm.recovery import refresh_dependencies

    root = install
    _record(root, "previous-image", WITH_AN_EXTRA)

    def unreadable(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(pm.client, "sync_venv", unreadable)

    assert refresh_dependencies(root, retry_unreadable=True) == "unreadable"
    assert refresh_dependencies(root) == "fallback"
    assert _selection(root) == {"stamp": "stale", "extras": WITH_AN_EXTRA}


def test_a_rebuild_that_fails_offline_is_not_handed_back(install, monkeypatch):
    from pm.recovery import refresh_dependencies

    root = install
    _record(root, "previous-image", WITH_AN_EXTRA)
    _offline(monkeypatch)

    assert refresh_dependencies(root, retry_unreadable=True) == "fallback"
