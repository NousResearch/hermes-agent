"""Local-backend gateway lifecycle guard: the native scanner owns local script reads.

On the local terminal backend the referenced-script walk already opened, or
deliberately skipped, every local path with its bounded regular-file reader.
The terminal guard must not reopen such a path through the host filesystem or
the backend, and NUL-free text that merely starts with a binary magic prefix
must still be scanned.
"""

from __future__ import annotations

import os
import shlex
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.terminal_tool_guards import gateway_lifecycle_block


@pytest.fixture
def local_guard(monkeypatch, tmp_path):
    from gateway import systemd_scope

    execute = Mock(return_value={"output": "printf safe\n", "returncode": 0})
    read_bytes = Mock(side_effect=AssertionError("unexpected host reopen"))
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    guard = partial(
        gateway_lifecycle_block,
        env=SimpleNamespace(cwd=str(tmp_path), execute=execute),
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="bounded-local-read",
    )
    return guard, read_bytes, execute


@pytest.mark.parametrize("kind", [
    "binary",
    "directory",
    pytest.param("dangling", marks=pytest.mark.require_symlinks),
])
def test_native_skips_are_not_reopened(tmp_path, local_guard, kind):
    script = tmp_path / "candidate.sh"
    if kind == "binary":
        script.write_bytes(b"\x7fELF" + bytes(64))
    elif kind == "directory":
        script.mkdir()
    else:
        script.symlink_to(tmp_path / "missing.sh")
    guard, read_bytes, execute = local_guard

    assert guard(command=f"bash {shlex.quote(str(script))}") is None

    read_bytes.assert_not_called()
    execute.assert_not_called()


@pytest.mark.parametrize("scan", ["skipped", "changed"])
def test_local_scan_gets_no_read_callback(monkeypatch, tmp_path, local_guard, scan):
    """Without a callback a local miss never charges the remote-read budget, and a
    path that changes after the native scan is never read a second time."""
    from cron import lifecycle_guard

    script = tmp_path / "candidate.sh"
    script.write_bytes(b"\x7fELF" + bytes(64))
    scans = []

    def recording_scan(command, **kwargs):
        if scan == "changed":
            script.write_text("printf safe\n", encoding="utf-8")
        scans.append(kwargs)
        return False, None

    monkeypatch.setattr(lifecycle_guard, "scan_gateway_lifecycle", recording_scan)
    guard, read_bytes, execute = local_guard

    assert guard(command="bash candidate.sh") is None

    assert [kwargs.get("read_remote_script") for kwargs in scans] == [None]
    assert scans[0].get("allow_nul_free_magic_text") is True
    assert scans[0].get("gateway_pid") == os.getpid()
    read_bytes.assert_not_called()
    execute.assert_not_called()


@pytest.mark.parametrize(("content", "blocked"), [
    pytest.param(b"MZ=1\nhermes gateway restart\n", True, id="nul-free-text"),
    pytest.param(b"MZ\x00\nhermes gateway restart\n", False, id="magic-with-nul"),
])
def test_local_magic_prefix_script(tmp_path, local_guard, content, blocked):
    """bash runs NUL-free text that starts with ``MZ``, so it is scanned and blocks;
    magic followed by a NUL stays a binary that is never scanned."""
    script = tmp_path / "candidate.sh"
    script.write_bytes(content)
    guard, _read_bytes, execute = local_guard

    verdict = guard(command=f"bash {shlex.quote(str(script))}")

    assert (verdict is not None) is blocked
    execute.assert_not_called()
