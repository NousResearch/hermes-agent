"""The config rename of ``hermes gateway migrate --backends`` (``gateway_migrate_backends_host._replace``).

Windows refuses a rename over a file another process holds open without delete sharing (a backend that
``hermes update`` just restarted reads config.yaml while it starts), so there the rename is tried again for
a moment, and only while the file still holds what the migration checked it against. Elsewhere a refused
rename raises at once. The retry is driven through ``windows=True`` (the platform as data); the default,
which follows the host, is tested on each host.
"""

from __future__ import annotations

import hashlib
import os

import pytest

from hermes_cli import gateway_migrate_backends_host as hostmod

_OLD = hashlib.sha256(b"old").hexdigest()  # what _staged_copy checked config.yaml against


@pytest.fixture
def files(tmp_path):
    staged, target = tmp_path / "config.yaml.1.migrate", tmp_path / "config.yaml"
    staged.write_text("new")
    target.write_text("old")
    return staged, target


def _refuse(monkeypatch, refusals: int, *, meanwhile=None) -> list:
    """``os.replace`` refuses the first *refusals* renames (calling *meanwhile* during the first)."""
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) <= refusals:
            if meanwhile is not None and len(calls) == 1:
                meanwhile()
            raise PermissionError(13, "Access is denied")
        real(src, dst)

    monkeypatch.setattr(hostmod.os, "replace", flaky)
    monkeypatch.setattr(hostmod.time, "sleep", lambda s: None)
    return calls


@pytest.mark.parametrize(("refusals", "published"), [(2, True), (99, False)])
def test_a_rename_windows_refuses_for_a_moment_is_tried_again(files, monkeypatch, refusals, published):
    staged, target = files
    calls = _refuse(monkeypatch, refusals)
    if published:
        hostmod._replace(staged, target, checked=_OLD, windows=True)
        assert target.read_text() == "new" and len(calls) == refusals + 1
    else:
        with pytest.raises(PermissionError):
            hostmod._replace(staged, target, checked=_OLD, windows=True)
        assert target.read_text() == "old" and len(calls) == hostmod._WINDOWS_REPLACE_TRIES


def test_a_refused_rename_never_overwrites_a_save_made_meanwhile(files, monkeypatch):
    staged, target = files
    _refuse(monkeypatch, 1, meanwhile=lambda: target.write_text("editor save"))
    with pytest.raises(hostmod.FileChangedSinceBackup, match="your edit was kept"):
        hostmod._replace(staged, target, checked=_OLD, windows=True)
    assert target.read_text() == "editor save"


@pytest.mark.platforms("posix")
def test_a_refused_rename_raises_at_once_off_windows(files, monkeypatch):
    staged, target = files
    calls = _refuse(monkeypatch, 1)
    with pytest.raises(PermissionError):
        hostmod._replace(staged, target, checked=_OLD)
    assert target.read_text() == "old" and len(calls) == 1


@pytest.mark.platforms("windows")
def test_on_windows_a_refused_rename_is_tried_again_by_default(files, monkeypatch):
    staged, target = files
    calls = _refuse(monkeypatch, 2)
    hostmod._replace(staged, target, checked=_OLD)
    assert target.read_text() == "new" and len(calls) == 3


def test_a_save_made_after_the_check_is_never_renamed_over(files, monkeypatch):
    """Saved between the staged copy's check and the rename, while the editor still holds the file: the save
    is not a baseline a retry may rename over."""
    staged, target = files
    target.write_text("editor save")
    calls = _refuse(monkeypatch, 1)
    with pytest.raises(PermissionError):
        hostmod._replace(staged, target, checked=_OLD, windows=True)
    assert target.read_text() == "editor save" and len(calls) == 1


def test_a_target_that_cannot_be_read_is_never_renamed_over_again(files, monkeypatch):
    """An editor that saves while it denies reads: the edit check cannot run, so no retry may rename."""
    staged, target = files
    reads = []

    def fingerprint(path):
        reads.append(path)
        if len(reads) > 1:
            raise PermissionError(13, "The process cannot access the file")
        return hostmod.hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(hostmod, "_fingerprint", fingerprint)
    _refuse(monkeypatch, 1, meanwhile=lambda: target.write_text("editor save"))
    with pytest.raises(PermissionError):
        hostmod._replace(staged, target, checked=_OLD, windows=True)
    assert target.read_text() == "editor save"


def test_a_target_unreadable_before_the_first_rename_gets_no_retry(files, monkeypatch):
    staged, target = files

    def unreadable(path):
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(hostmod, "_fingerprint", unreadable)
    calls = _refuse(monkeypatch, 1)
    with pytest.raises(PermissionError):
        hostmod._replace(staged, target, checked=_OLD, windows=True)
    assert target.read_text() == "old" and len(calls) == 1
