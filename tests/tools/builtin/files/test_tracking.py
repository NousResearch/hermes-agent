"""The byte snapshot behind write_file's read-before-overwrite check, on files edited after creation (#126622)."""

import hashlib
import json
import os

import pytest

from tests.waiting import wait_until
from tools.builtin.files import tracking
from tools.builtin.files.tool import read_file_tool, write_file_tool


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("name, offset", [("notes.md", 1), ("notes.md", -50), ("build.cmd", 1)])
def test_an_edited_file_can_be_rewritten_after_a_read_and_not_after_an_unseen_edit(tmp_path, monkeypatch, name, offset):
    """Windows only: ``os.stat`` reports the creation time as ctime and ``os.fstat`` the last change."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.delenv("HERMES_DISABLE_FILE_STATE_GUARD", raising=False)
    target = tmp_path / name
    target.write_text("first\n", encoding="utf-8")
    created = target.stat().st_mtime_ns

    def edited_later():
        target.write_text("second\n", encoding="utf-8")
        return target.stat().st_mtime_ns > created

    wait_until(edited_later, what="an edit on a later filesystem tick")

    assert not json.loads(read_file_tool(str(target), offset=offset, task_id="t1")).get("error")
    written = json.loads(write_file_tool(str(target), "third\n", task_id="t1"))
    assert not written.get("error"), written
    assert target.read_text(encoding="utf-8") == "third\n"

    target.write_text("someone else's edit\n", encoding="utf-8")
    refused = json.loads(write_file_tool(str(target), "fourth\n", task_id="t1"))
    assert refused.get("stale_write_blocked") is True, refused
    assert target.read_text(encoding="utf-8") == "someone else's edit\n"


def test_a_snapshot_never_pairs_one_files_metadata_with_another_files_bytes(tmp_path, monkeypatch):
    target, replacement = tmp_path / "a.txt", tmp_path / "b.txt"
    target.write_text("original\n", encoding="utf-8")
    replacement.write_text("replacement with other bytes\n", encoding="utf-8")
    real_open = os.open

    def swap_then_open(path, flags, *args, **kwargs):
        if os.fspath(path) == str(target) and replacement.exists():
            os.replace(replacement, target)
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(os, "open", swap_then_open)
        snap = tracking._file_version(str(target))

    assert not replacement.exists()
    assert snap is None or (snap[:-1] == tracking._file_metadata(str(target))
                            and snap[-1] == hashlib.sha256(target.read_bytes()).digest())
