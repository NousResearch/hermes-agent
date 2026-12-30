"""Regression tests for pid_exists_stdlib, posix_is_zombie stat parsing, and auth lock-holder liveness."""

from __future__ import annotations

import os
from pathlib import Path

from hermes_cli import _subprocess_compat as compat
from hermes_cli import auth


def test_posix_is_zombie_parses_stat_as_bytes_after_last_paren(monkeypatch):
    def _fake_read_bytes(payload: bytes):
        def _reader(self: Path) -> bytes:
            assert self.as_posix().startswith("/proc/")
            return payload

        return _reader

    # Truncated UTF-8 in comm (first byte of 'é'), spaces, and embedded ')'.
    monkeypatch.setattr(Path, "read_bytes", _fake_read_bytes(b"123 (hermes-worker-\xc3) S 1 2 3\n"))
    assert compat.posix_is_zombie(123) is False

    monkeypatch.setattr(Path, "read_bytes", _fake_read_bytes(b"123 (worker Z job) S 1 2 3\n"))
    assert compat.posix_is_zombie(123) is False

    monkeypatch.setattr(Path, "read_bytes", _fake_read_bytes(b"123 (worker (a) test) Z 1 2 3\n"))
    assert compat.posix_is_zombie(123) is True


def test_pid_exists_stdlib_handles_oversized_pid_without_raising():
    assert compat.pid_exists_stdlib(2**63) is False


def test_auth_lock_holder_hint_filters_dead_pids(tmp_path, monkeypatch):
    lock_file = tmp_path / "auth.lock"
    other_pid = os.getpid() + 100000
    lock_file.write_text(f"{other_pid}\n", encoding="utf-8")

    monkeypatch.setattr(auth, "pid_exists_stdlib", lambda _pid: False)
    assert auth._lock_holder_hint(lock_file) == ""

    monkeypatch.setattr(auth, "pid_exists_stdlib", lambda pid: pid == other_pid)
    assert f"pid {other_pid}" in auth._lock_holder_hint(lock_file)
