"""Tests for the per-plugin durable storage convention (plugins/plugin_storage).

The contract under test: data lives under ``<hermes home>/plugin-data/<name>/``
(NOT the ``plugins/<name>/`` install tree), names that could escape the root
are rejected, and the sqlite helper opens a WAL-mode connection inside the
data dir.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from plugins.plugin_storage import file_lock, plugin_data_dir, plugin_db
from tests.fixtures.dead_profile_home import MOVES, dead_named_home


@pytest.fixture
def hermes_home(tmp_path):
    token = set_hermes_home_override(str(tmp_path))
    try:
        yield tmp_path
    finally:
        reset_hermes_home_override(token)


def _hold_native_file_lock(path, held, release):
    with open(path, "a+b") as stream:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        held.set()
        if not release.wait(30):
            raise TimeoutError("native lock holder was not released")


@pytest.fixture
def native_file_lock():
    @contextmanager
    def hold(path):
        context = multiprocessing.get_context("spawn")
        held, release = context.Event(), context.Event()
        process = context.Process(target=_hold_native_file_lock, args=(str(path), held, release))
        process.start()
        try:
            assert held.wait(10), "native lock holder did not acquire the file"
            yield release
        finally:
            release.set()
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        assert process.exitcode == 0

    return hold


@pytest.mark.parametrize("as_string", [False, True])
def test_file_lock_creates_parents_yields_none_and_preserves_its_file(tmp_path, as_string):
    path = tmp_path / "plugin-data" / "board" / ".lock"
    argument = str(path) if as_string else path
    with file_lock(argument, timeout=0) as acquired:
        assert acquired is None
        assert path.is_file()
    path.write_bytes(b"existing lock contents")
    with file_lock(argument, timeout=0):
        if os.name == "nt":  # Mandatory byte-range locks block a second handle, even in this process.
            assert path.stat().st_size == len(b"existing lock contents")
        else:
            assert path.read_bytes() == b"existing lock contents"
    assert path.read_bytes() == b"existing lock contents"


@pytest.mark.platforms("posix", "windows")
@pytest.mark.parametrize("timeout", [0, 0.15])
def test_file_lock_times_out_against_a_native_process(tmp_path, native_file_lock, monkeypatch, timeout):
    path = tmp_path / ".lock"

    def unexpected_retry(_delay):
        pytest.fail("timeout=0 must try once without sleeping")

    with native_file_lock(path):
        with monkeypatch.context() as patch:
            if timeout == 0:
                patch.setattr("pm.filesystem.time.sleep", unexpected_retry)
            started = time.monotonic()
            with pytest.raises(TimeoutError):
                with file_lock(path, timeout=timeout):
                    pytest.fail("entered while another process held the lock")
            assert time.monotonic() - started >= timeout
        # A failed acquisition must not release another process's lock.
        with pytest.raises(TimeoutError):
            with file_lock(path, timeout=0):
                pytest.fail("failed acquisition released the native holder")


@pytest.mark.platforms("posix", "windows")
@pytest.mark.parametrize("options", [{}, {"timeout": 2.0}])
def test_file_lock_can_wait_for_a_native_holder(tmp_path, native_file_lock, options):
    path = tmp_path / ".lock"
    attempted = threading.Event()
    with native_file_lock(path) as release:
        def acquire():
            attempted.set()
            with file_lock(path, **options) as acquired:
                assert release.is_set(), "entered before the native holder was released"
                return acquired

        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(acquire)
            try:
                assert attempted.wait(10), "lock waiter did not start"
            finally:
                release.set()
            assert result.result(timeout=10) is None


@pytest.mark.platforms("posix", "windows")
@pytest.mark.parametrize("raise_in_body", [False, True])
def test_file_lock_releases_for_another_process_on_every_exit(tmp_path, native_file_lock, raise_in_body):
    path = tmp_path / ".lock"
    error = RuntimeError("plugin operation failed")
    expectation = pytest.raises(RuntimeError) if raise_in_body else nullcontext()
    with expectation as caught:
        with file_lock(path):
            if raise_in_body:
                raise error
    if caught is not None:
        assert caught.value is error
    with native_file_lock(path):
        assert path.is_file()


def test_file_lock_does_not_turn_filesystem_errors_into_contention(tmp_path):
    path = tmp_path / ".lock"
    path.mkdir()
    with pytest.raises(OSError) as caught:
        with file_lock(path, timeout=0):
            pytest.fail("entered with a directory instead of a lock file")
    assert not isinstance(caught.value, TimeoutError)


def test_data_dir_lives_outside_the_install_tree(hermes_home):
    root = plugin_data_dir("my-plugin")

    assert root == hermes_home / "plugin-data" / "my-plugin"
    assert root.is_dir()
    # The invariant that motivated the module: data must not live under the
    # install tree that `hermes plugins remove` deletes.
    assert (hermes_home / "plugins") not in root.parents


@pytest.mark.parametrize("bad", ["", ".", "..", "../escape", "a/b", "a\\b", "x" * 65])
def test_hostile_names_are_rejected(hermes_home, bad):
    with pytest.raises(ValueError):
        plugin_data_dir(bad)


def test_plugin_db_journal_mode_is_the_shared_fallback_verdict(hermes_home):
    """Plugin DBs take the journal mode the core WAL helper decides for this SQLite build and
    filesystem (WAL normally; DELETE on WAL-reset-bug builds or network FS) — never a raw PRAGMA."""
    from sqlite_support import is_sqlite_wal_reset_vulnerable

    conn = plugin_db("board")
    try:
        conn.execute("CREATE TABLE t (x)")
        conn.execute("INSERT INTO t VALUES (1)")
        conn.commit()

        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == ("delete" if is_sqlite_wal_reset_vulnerable() else "wal")
    finally:
        conn.close()

    assert (hermes_home / "plugin-data" / "board" / "data.db").exists()


def test_plugin_db_rejects_path_shaped_filenames(hermes_home):
    with pytest.raises(ValueError):
        plugin_db("board", filename="../outside.db")
    with pytest.raises(ValueError):
        plugin_db("board", filename="")


@pytest.mark.parametrize("move", MOVES)
def test_data_dir_refuses_a_deleted_or_renamed_profile_home(tmp_path, move):
    home = dead_named_home(tmp_path, move)
    token = set_hermes_home_override(str(home))
    try:
        with pytest.raises(FileNotFoundError, match="Named profile home does not exist"):
            plugin_data_dir("my-plugin")
    finally:
        reset_hermes_home_override(token)
    assert not home.exists()
