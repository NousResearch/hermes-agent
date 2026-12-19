"""Behaviour contracts for the host file snapshot behind write_file's staleness guard.

Regression for #126622: on Windows (CPython 3.14) ``os.stat`` reports a path's creation
time as ``st_ctime`` while ``os.fstat`` reports the last change time, so a snapshot that
compared the two sources never came out stable for a file modified after it was created,
and every overwrite of such a file was refused as a "partial view" after a full read.
"""

import hashlib
import json
import os
import time

import pytest

from tools.builtin.files import state, tracking
from tools.builtin.files.tool import read_file_tool, write_file_tool


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


@pytest.mark.platforms("windows")
def test_full_read_then_overwrite_of_a_file_modified_after_creation_is_allowed(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "notes.md"
    target.write_text("first\n", encoding="utf-8")
    # A gap between creation and the last change is what made path and handle ctime differ.
    time.sleep(0.05)
    target.write_text("second\n", encoding="utf-8")

    snap = tracking._file_version(str(target))
    assert snap is not None and snap[:-1] == tracking._file_metadata(str(target))

    assert not _j(read_file_tool(str(target), task_id="t1")).get("error")
    result = _j(write_file_tool(str(target), "third\n", task_id="t1"))
    assert not result.get("error"), result
    assert target.read_text(encoding="utf-8") == "third\n"


def test_a_snapshot_never_pairs_one_file_metadata_with_another_file_bytes(tmp_path, monkeypatch):
    target = tmp_path / "a.txt"
    target.write_text("original\n", encoding="utf-8")
    replacement = tmp_path / "b.txt"
    replacement.write_text("replacement with other bytes\n", encoding="utf-8")

    real_open = os.open

    def swap_then_open(path, flags, *args, **kwargs):
        if os.fspath(path) == str(target):
            os.replace(replacement, target)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(tracking.os, "open", swap_then_open)
    snap = tracking._file_version(str(target))
    monkeypatch.undo()

    # Refusing to snapshot is fine; a snapshot must describe one file consistently.
    if snap is not None:
        assert snap[:-1] == tracking._file_metadata(str(target))
        assert snap[-1] == hashlib.sha256(target.read_bytes()).digest()


@pytest.mark.platforms("windows")
def test_compat_version_of_a_file_modified_after_creation_matches_the_tracking_snapshot(tmp_path):
    # FileLedger's legacy wrappers hash through state._host_version_for_compat, which had
    # the same handle-vs-path ctime comparison as tracking._file_version (#126622).
    target = tmp_path / "notes.md"
    target.write_text("first\n", encoding="utf-8")
    time.sleep(0.05)
    target.write_text("second\n", encoding="utf-8")

    version = state._host_version_for_compat(str(target))
    snap = tracking._file_version(str(target))
    assert version is not None and snap is not None
    assert version == state.version_from_snapshot(snap)


def test_compat_version_never_pairs_one_file_metadata_with_another_file_bytes(tmp_path, monkeypatch):
    target = tmp_path / "a.txt"
    target.write_text("original\n", encoding="utf-8")
    replacement = tmp_path / "b.txt"
    replacement.write_text("replacement with other bytes\n", encoding="utf-8")

    real_open = os.open

    def swap_then_open(path, flags, *args, **kwargs):
        if os.fspath(path) == str(target):
            os.replace(replacement, target)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(state.os, "open", swap_then_open)
    version = state._host_version_for_compat(str(target))
    monkeypatch.undo()

    if version is not None:
        meta = tracking._file_metadata(str(target))
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert version == ":".join(str(part) for part in meta) + ":" + digest
