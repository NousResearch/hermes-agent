"""The reader refuses only FileProvider items that are not downloaded (dataless).

Before this, every path under ~/Library/CloudStorage or ~/Library/Mobile Documents was refused by
path alone, so a fully downloaded Google Drive or iCloud folder could never run a script through
the terminal tool. macOS marks an online-only item with the SF_DATALESS st_flags bit, which lstat()
reports without hydrating it; the reader child now checks that bit on every component below the
FileProvider root and refuses only dataless (or uncheckable) items, still without opening them.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from cron import lifecycle_guard, script_reader
from tests.cron._evicted_reader import force_evicted_reader

_LIFECYCLE_LINE = "hermes gateway " + "restart\n"


def _cloud_dir(tmp_path, marker: str = "CloudStorage"):
    provider = "GoogleDrive-someone@example.com" if marker == "CloudStorage" else "com~apple~CloudDocs"
    folder = tmp_path / "Library" / marker / provider / "Vault" / "scripts"
    folder.mkdir(parents=True)
    return folder


def _fake_lstat(dataless_names=(), flags_missing=False):
    real_lstat = os.lstat

    def fake(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if flags_missing:
            return SimpleNamespace(st_mode=st.st_mode)
        flags = getattr(st, "st_flags", 0)
        if os.path.basename(os.fspath(path)) in dataless_names:
            flags |= script_reader.SF_DATALESS
        return SimpleNamespace(st_mode=st.st_mode, st_flags=flags)

    return fake


def _forbid_open(monkeypatch, target):
    real_open = script_reader.os.open

    def guarded(path, flags, *args, **kwargs):
        if os.fspath(path) == os.fspath(target):
            pytest.fail("reader opened a dataless FileProvider item")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(script_reader.os, "open", guarded)


# -- reader unit tests (in process, lstat faked) ---------------------------------------------------

@pytest.mark.platforms("macos")
@pytest.mark.parametrize("marker", ["CloudStorage", "Mobile Documents"])
def test_downloaded_cloud_file_is_read(tmp_path, marker):
    script = _cloud_dir(tmp_path, marker) / "helper.sh"
    script.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")
    result = script_reader.read_script(str(script), 1 << 20)
    assert result == script_reader.TEXT + b"#!/bin/sh\necho safe\n"


def test_dataless_file_is_refused_unopened(tmp_path, monkeypatch):
    script = _cloud_dir(tmp_path) / "helper.sh"
    script.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")
    monkeypatch.setattr(script_reader, "_lstat", _fake_lstat({"helper.sh"}))
    _forbid_open(monkeypatch, script)
    assert script_reader.read_script(str(script), 1 << 20) == script_reader.UNSAFE + script_reader.REASON_CLOUD


def test_dataless_parent_directory_is_refused_unopened(tmp_path, monkeypatch):
    """An online-only folder: looking up its children can wait for enumeration."""
    script = _cloud_dir(tmp_path) / "helper.sh"
    script.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")
    monkeypatch.setattr(script_reader, "_lstat", _fake_lstat({"Vault"}))
    _forbid_open(monkeypatch, script)
    assert script_reader.read_script(str(script), 1 << 20) == script_reader.UNSAFE + script_reader.REASON_CLOUD


def test_symlink_into_dataless_cloud_file_is_refused(tmp_path, monkeypatch):
    target = _cloud_dir(tmp_path) / "helper.sh"
    target.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")
    link = tmp_path / "helper"
    link.symlink_to(target)
    monkeypatch.setattr(script_reader, "_lstat", _fake_lstat({"helper.sh"}))
    _forbid_open(monkeypatch, target)
    _forbid_open(monkeypatch, link)
    assert script_reader.read_script(str(link), 1 << 20) == script_reader.UNSAFE + script_reader.REASON_CLOUD


def test_missing_st_flags_fails_closed(tmp_path, monkeypatch):
    """Off macOS the download state is unknown: keep the old path-only refusal."""
    script = _cloud_dir(tmp_path) / "helper.sh"
    script.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")
    monkeypatch.setattr(script_reader, "_lstat", _fake_lstat(flags_missing=True))
    _forbid_open(monkeypatch, script)
    assert script_reader.read_script(str(script), 1 << 20) == script_reader.UNSAFE + script_reader.REASON_CLOUD


def test_lstat_error_fails_closed(tmp_path, monkeypatch):
    script = _cloud_dir(tmp_path) / "helper.sh"
    script.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")

    def denied(*_args, **_kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(script_reader, "_lstat", denied)
    _forbid_open(monkeypatch, script)
    assert script_reader.read_script(str(script), 1 << 20) == script_reader.UNSAFE + script_reader.REASON_CLOUD


def test_missing_cloud_file_is_nothing_to_scan(tmp_path):
    missing = _cloud_dir(tmp_path) / "absent.sh"
    assert script_reader.read_script(str(missing), 1 << 20) == script_reader.SKIP


def test_local_path_never_checks_flags(tmp_path, monkeypatch):
    script = tmp_path / "local.sh"
    script.write_text("echo safe\n", encoding="utf-8")

    def no_lstat(*_args, **_kwargs):
        pytest.fail("a non-cloud path must not be lstat()-checked")

    monkeypatch.setattr(script_reader, "_lstat", no_lstat)
    assert script_reader.read_script(str(script), 1 << 20) == script_reader.TEXT + b"echo safe\n"


# -- through the guard (real reader process) -------------------------------------------------------

@pytest.mark.platforms("macos")
def test_guard_allows_downloaded_benign_cloud_script(tmp_path):
    script = _cloud_dir(tmp_path) / "helper.sh"
    script.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")
    assert lifecycle_guard.contains_gateway_lifecycle_command_or_referenced_script(f"bash '{script}'") is False


@pytest.mark.platforms("macos")
def test_guard_still_blocks_lifecycle_command_in_downloaded_cloud_script(tmp_path):
    script = _cloud_dir(tmp_path) / "helper.sh"
    script.write_text(_LIFECYCLE_LINE, encoding="utf-8")
    assert lifecycle_guard.contains_gateway_lifecycle_command_or_referenced_script(f"bash '{script}'") is True


def test_guard_refuses_evicted_cloud_script_with_named_reason(tmp_path, monkeypatch):
    script = _cloud_dir(tmp_path) / "helper.sh"
    script.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")
    force_evicted_reader(monkeypatch)
    unsafe, refusal = lifecycle_guard.scan_gateway_lifecycle(f"bash '{script}'")
    assert unsafe is True
    assert refusal and "online-only" in refusal


def test_guard_does_not_read_a_mere_cloud_mention(tmp_path, monkeypatch):
    """A cloud path that the command only mentions is not handed to a reader at all."""
    script = _cloud_dir(tmp_path) / "notes.txt"
    script.write_text(_LIFECYCLE_LINE, encoding="utf-8")
    spawned = []
    real_argv = lifecycle_guard._reader_argv
    monkeypatch.setattr(
        lifecycle_guard, "_reader_argv", lambda path, limit: spawned.append(path) or real_argv(path, limit))
    lifecycle_guard.contains_gateway_lifecycle_command_or_referenced_script(f"wc -l '{script}'")
    assert script not in spawned and str(script) not in map(str, spawned)


@pytest.mark.platforms("macos")
def test_cron_accepts_downloaded_benign_cloud_script(tmp_path):
    script = _cloud_dir(tmp_path) / "nightly.sh"
    script.write_text("#!/bin/sh\necho safe\n", encoding="utf-8")
    lifecycle_guard.check_gateway_lifecycle("nightly job", str(script))
