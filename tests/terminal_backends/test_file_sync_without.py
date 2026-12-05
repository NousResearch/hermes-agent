"""Tests for without_file_sync() — the per-context opt-out of the pre-command file sync."""

import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from terminal_backends.file_sync import FileSyncManager, _FORCE_SYNC_ENV, without_file_sync


@pytest.fixture(autouse=True)
def _no_force_env(monkeypatch):
    monkeypatch.delenv(_FORCE_SYNC_ENV, raising=False)


@pytest.fixture
def files(tmp_path):
    out = {}
    for name in ("cred_a.json", "skill_main.py"):
        p = tmp_path / name
        p.write_text(f"content of {name}", encoding="utf-8")
        out[name] = str(p)
    return out


def _manager(files):
    mapping = [(hp, f"/root/.hermes/{name}") for name, hp in files.items()]
    get_files = MagicMock(side_effect=lambda: [(hp, rp) for hp, rp in mapping if Path(hp).exists()])
    upload = MagicMock()
    return FileSyncManager(get_files_fn=get_files, upload_fn=upload, delete_fn=MagicMock()), get_files, upload


def test_sync_inside_without_file_sync_neither_lists_nor_uploads(files):
    mgr, get_files, upload = _manager(files)
    with without_file_sync():
        mgr.sync()
    assert get_files.call_count == 0
    assert upload.call_count == 0


def test_force_sync_inside_without_file_sync_still_syncs(files):
    mgr, _, upload = _manager(files)
    with without_file_sync():
        mgr.sync(force=True)
    assert upload.call_count == len(files)


def test_force_env_inside_without_file_sync_still_syncs(files, monkeypatch):
    mgr, _, upload = _manager(files)
    monkeypatch.setenv(_FORCE_SYNC_ENV, "1")
    with without_file_sync():
        mgr.sync()
    assert upload.call_count == len(files)


def test_sync_after_without_file_sync_syncs_again_and_skip_did_not_use_the_interval(files):
    mgr, _, upload = _manager(files)
    with without_file_sync():
        mgr.sync()
    mgr.sync()
    assert upload.call_count == len(files)


def test_sync_after_without_file_sync_exits_by_exception_syncs_again(files):
    mgr, _, upload = _manager(files)
    with pytest.raises(RuntimeError):
        with without_file_sync():
            raise RuntimeError("boom")
    mgr.sync()
    assert upload.call_count == len(files)


def test_nested_inner_exit_does_not_re_enable_the_outer_skip(files):
    mgr, get_files, upload = _manager(files)
    with without_file_sync():
        with without_file_sync():
            mgr.sync()
        mgr.sync()
        assert get_files.call_count == 0
    assert upload.call_count == 0
    mgr.sync()
    assert upload.call_count == len(files)


def test_other_thread_syncs_normally_while_this_one_is_inside_the_context(files):
    mgr, _, upload = _manager(files)
    errors = []

    def other():
        try:
            mgr.sync()
        except BaseException as exc:  # surfaced below; a thread's exception would otherwise vanish
            errors.append(exc)

    with without_file_sync():
        t = threading.Thread(target=other)
        t.start()
        t.join(timeout=10)
        assert not t.is_alive()
    assert errors == []
    assert upload.call_count == len(files)
