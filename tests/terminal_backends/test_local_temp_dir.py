"""Tests for ``LocalEnvironment.get_temp_dir`` temp-dir redirect.

Hermes exposes ``terminal.temp_dir`` (mirrored to ``TERMINAL_TEMP_DIR``) so
users on RAM-based tmpfs ``/tmp`` can point session temp files (background
logs/pid/exit files, code-execution sandboxes) at real storage.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

from terminal_backends.local import LocalEnvironment


def _make_local_env(env: dict) -> LocalEnvironment:
    """Construct a LocalEnvironment without running init_session (no bash)."""
    obj = LocalEnvironment.__new__(LocalEnvironment)
    obj.env = dict(env)
    return obj


def test_temp_dir_override_honored(tmp_path):
    target = str(tmp_path)
    env = _make_local_env({"TERMINAL_TEMP_DIR": target})
    assert Path(env.get_temp_dir()) == Path(target)


def test_temp_dir_from_process_env(tmp_path):
    target = str(tmp_path)
    env = _make_local_env({})
    prev = os.environ.get("TERMINAL_TEMP_DIR")
    os.environ["TERMINAL_TEMP_DIR"] = target
    try:
        assert Path(env.get_temp_dir()) == Path(target)
    finally:
        if prev is None:
            os.environ.pop("TERMINAL_TEMP_DIR", None)
        else:
            os.environ["TERMINAL_TEMP_DIR"] = prev


def test_temp_dir_non_existent_falls_through(tmp_path):
    """A configured path that does not exist must not be used."""
    missing = str(tmp_path / "does-not-exist")
    env = _make_local_env({"TERMINAL_TEMP_DIR": missing})
    # Should fall through to the standard TMPDIR//tmp//gettempdir chain, not
    # return the missing path.
    assert env.get_temp_dir() != missing


def test_temp_dir_empty_falls_through(tmp_path, monkeypatch):
    """An empty/relative terminal.temp_dir must not redirect."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    env = _make_local_env({"TERMINAL_TEMP_DIR": ""})
    assert Path(env.get_temp_dir()) == tmp_path


def test_default_is_hermes_cache_not_tmp(tmp_path, monkeypatch):
    """With no overrides at all, the default temp root is real storage under
    HERMES_HOME (cache/terminal), NOT tmpfs /tmp."""
    import hermes_constants

    for var in ("TERMINAL_TEMP_DIR", "TMPDIR", "TMP", "TEMP"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    env = _make_local_env({})
    result = env.get_temp_dir()
    assert Path(result) == tmp_path / ".hermes" / "cache" / "terminal"
    assert os.path.isdir(result)


def test_tmpdir_still_beats_default(tmp_path, monkeypatch):
    """An explicit TMPDIR keeps winning over the managed default."""
    monkeypatch.delenv("TERMINAL_TEMP_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    env = _make_local_env({})
    assert Path(env.get_temp_dir()) == tmp_path


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("env_var", ["TMPDIR", "TMP", "TEMP"])
def test_vanished_temp_dir_falls_through(env_var, tmp_path, monkeypatch, caplog):
    for key in ("TERMINAL_TEMP_DIR", "TMPDIR", "TMP", "TEMP"):
        monkeypatch.delenv(key, raising=False)
    missing = tmp_path / "shell scratch"
    missing.mkdir()
    monkeypatch.setenv(env_var, str(missing))
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    env = _make_local_env({})
    assert Path(env.get_temp_dir()) == missing

    missing.rmdir()
    with tempfile.TemporaryFile(dir=env.get_temp_dir()) as scratch:
        assert scratch.write(b"data") == 4
    assert Path(env.get_temp_dir()) == hermes_home / "cache" / "terminal"
    assert env_var in caplog.text
    assert str(missing) in caplog.text
    assert "not a directory" in caplog.text


@pytest.mark.platforms("posix")
def test_unwritable_terminal_temp_dir_falls_through(tmp_path, monkeypatch, caplog):
    if os.geteuid() == 0:
        pytest.skip("root can write to a read-only directory")
    blocked = tmp_path / "blocked"
    backend_tmp = tmp_path / "backend scratch"
    process_tmp = tmp_path / "process scratch"
    for directory in (blocked, backend_tmp, process_tmp):
        directory.mkdir()
    monkeypatch.setenv("TMPDIR", str(process_tmp))
    env = _make_local_env({
        "TERMINAL_TEMP_DIR": str(blocked),
        "TMPDIR": str(backend_tmp),
    })

    blocked.chmod(0o500)
    try:
        assert Path(env.get_temp_dir()) == backend_tmp
    finally:
        blocked.chmod(0o700)
    assert "TERMINAL_TEMP_DIR" in caplog.text
    assert str(blocked) in caplog.text
    assert "not writable or searchable" in caplog.text


def test_cleanup_terminal_temp_cache(tmp_path, monkeypatch):
    """Old artifacts are pruned; fresh ones and live bg groups survive."""
    import time

    from terminal_backends import local as local_mod

    root = tmp_path / "cache" / "terminal"
    root.mkdir(parents=True)
    monkeypatch.setattr(local_mod, "_default_terminal_temp_dir", lambda: root)

    old = time.time() - 100 * 3600
    fresh = time.time()

    # Stale loose artifact — pruned.
    stale = root / "hermes-snap-deadbeef.sh"
    stale.write_text("x")
    os.utime(stale, (old, old))

    # Fresh artifact — kept.
    keep = root / "hermes-snap-cafef00d.sh"
    keep.write_text("x")

    # Live bg group: stale .pid but fresh .log — WHOLE group kept.
    live_pid = root / "hermes_bg_live1.pid"
    live_pid.write_text("123")
    os.utime(live_pid, (old, old))
    live_log = root / "hermes_bg_live1.log"
    live_log.write_text("running")
    os.utime(live_log, (fresh, fresh))

    # Dead bg group: everything stale — pruned.
    for suffix in ("log", "pid", "exit"):
        f = root / f"hermes_bg_dead1.{suffix}"
        f.write_text("x")
        os.utime(f, (old, old))

    removed = local_mod.cleanup_terminal_temp_cache(max_age_hours=24)
    assert removed == 4  # stale snap + 3 dead-group files
    assert keep.exists()
    assert live_pid.exists() and live_log.exists()
    assert not stale.exists()
    assert not (root / "hermes_bg_dead1.log").exists()


def test_cleanup_terminal_temp_cache_revalidates_before_each_delete(tmp_path, monkeypatch):
    """The age snapshot is a candidate list: a bg session whose .log is written after it
    keeps its remaining files, and a directory rmtree could not remove is not counted."""
    import pathlib
    import time

    from terminal_backends import local as local_mod

    root = tmp_path / "cache" / "terminal"
    root.mkdir(parents=True)
    monkeypatch.setattr(local_mod, "_default_terminal_temp_dir", lambda: root)
    old = time.time() - 100 * 3600
    for suffix in ("pid", "log", "exit"):
        f = root / f"hermes_bg_resumed.{suffix}"
        f.write_text("x")
        os.utime(f, (old, old))
    stuck = root / "stuck-dir"
    stuck.mkdir()
    os.utime(stuck, (old, old))

    real_unlink = pathlib.Path.unlink

    fired = []

    def unlink_then_session_writes(self, *args, **kwargs):
        real_unlink(self, *args, **kwargs)
        if self.name.startswith("hermes_bg_resumed.") and not fired:
            fired.append(self.name)  # the session writes its log right after the first delete
            (root / "hermes_bg_resumed.log").write_text("RESUMED OUTPUT\n")

    monkeypatch.setattr(pathlib.Path, "unlink", unlink_then_session_writes)
    monkeypatch.setattr(local_mod.shutil, "rmtree", lambda *a, **k: None)

    removed = local_mod.cleanup_terminal_temp_cache(max_age_hours=24)
    survivors = {p.name for p in root.glob("hermes_bg_resumed.*")}
    # Only the member deleted before the write is gone (iterdir order picks which one).
    expected = {f"hermes_bg_resumed.{s}" for s in ("pid", "log", "exit")} - (set(fired) - {"hermes_bg_resumed.log"})
    assert survivors == expected, (fired, survivors)
    assert stuck.exists()
    assert removed == len(set(fired) - {"hermes_bg_resumed.log"})  # never the stuck dir


def test_cleanup_terminal_temp_cache_uninspectable_residue_is_not_counted(tmp_path, monkeypatch):
    """An entry that survives its delete and cannot be lstat'd is not proven gone."""
    import pathlib
    import time

    from terminal_backends import local as local_mod

    root = tmp_path / "cache" / "terminal"
    root.mkdir(parents=True)
    monkeypatch.setattr(local_mod, "_default_terminal_temp_dir", lambda: root)
    old = time.time() - 100 * 3600
    residue = root / "residue.txt"
    residue.write_text("x")
    os.utime(residue, (old, old))

    tried = []
    monkeypatch.setattr(pathlib.Path, "unlink", lambda self, *a, **k: tried.append(self))
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        if tried and os.fspath(path) == os.fspath(residue):
            raise PermissionError(13, "denied", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(local_mod.os, "lstat", lstat)
    assert local_mod.cleanup_terminal_temp_cache(max_age_hours=24) == 0
    assert tried == [residue] and residue.exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
