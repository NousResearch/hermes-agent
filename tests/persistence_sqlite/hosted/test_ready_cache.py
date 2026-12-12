"""The read-path readiness cache in ``_hosted_store``: a true ``ready`` answer is reused while the file's
(dev, inode, mtime, size, SQLite schema cookie) are unchanged, so a hosted-room poll cycle answers from the
cache without opening the database or re-parsing its schema. A recreated file, a rewrite, a schema-changing
DDL that lands in the file, or a write that raced the evaluation misses and re-checks; a false answer is
never cached."""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Callable

import pytest

from persistence.sqlite.gateway import _hosted_store
from persistence.sqlite.gateway._hosted_rooms_schema import ROOMS_STEP
from persistence.sqlite.gateway._hosted_store import HostedFiles, _file_shape, _step_current
from tests.persistence_sqlite.hosted._task_fixtures import make_hosted


@pytest.fixture(autouse=True)
def _clear_ready_cache():
    with _hosted_store._ready_cache_guard:
        _hosted_store._ready_cache.clear()
    yield
    with _hosted_store._ready_cache_guard:
        _hosted_store._ready_cache.clear()


@pytest.fixture
def hosted():
    hosted = make_hosted()
    yield hosted
    hosted.backend.close()


def spy_step(counter: dict) -> tuple[Callable, Callable]:
    """``ROOMS_STEP`` wrapped so every predicate evaluation and initialize is counted."""
    ready, initialize = ROOMS_STEP

    def counting_ready(conn, path) -> bool:
        counter["evaluations"] = counter.get("evaluations", 0) + 1
        return ready(conn, path)

    def counting_initialize(conn, path) -> None:
        counter["initializations"] = counter.get("initializations", 0) + 1
        initialize(conn, path)

    return (counting_ready, counting_initialize)


def test_a_warm_readiness_answer_survives_later_cycles_without_reopening_the_store(hosted):
    counter: dict = {}
    files = HostedFiles(hosted.store, (spy_step(counter),))
    holder = hosted.store.holder()
    real_ctx = holder._read_ctx_with_timeout
    opens: list[float] = []
    holder._read_ctx_with_timeout = lambda patience: (opens.append(patience), real_ctx(patience))[1]
    try:
        files._prepare_profile()  # cold file: schema created through the holder write.
        files._prepare_profile()  # unchanged file: one fresh check, then cached.
        evaluations, warm_opens = counter["evaluations"], len(opens)
        files._prepare_profile()  # cache hit: no predicate, no read connection.
        files._prepare_profile()
    finally:
        holder._read_ctx_with_timeout = real_ctx
    # CONTRACT: once ready and the file is untouched, further cycles evaluate nothing and open nothing.
    assert counter["evaluations"] == evaluations, counter
    assert len(opens) == warm_opens
    assert counter["initializations"] == 1


def test_a_file_touch_reruns_the_readiness_check(hosted):
    counter: dict = {}
    files = HostedFiles(hosted.store, (spy_step(counter),))
    files._prepare_profile()
    files._prepare_profile()
    evaluations = counter["evaluations"]
    path = hosted.store.holder().db_path
    stamp = path.stat().st_atime_ns
    os.utime(path, ns=(stamp, stamp + 1_000_000))
    files._prepare_profile()
    # CONTRACT: a moved mtime is a miss; the check runs again (and re-caches true).
    assert counter["evaluations"] == evaluations + 1, counter


def test_a_recreated_file_with_the_same_size_and_mtime_never_reuses_the_answer(tmp_path):
    path = tmp_path / "state.db"
    path.write_bytes(b"0" * 64)
    original = _file_shape(path)
    evaluations = []

    def ready_true(conn, path) -> bool:
        evaluations.append(1)
        return True

    assert _step_current(ready_true, path, lambda: nullcontext(None))
    assert len(evaluations) == 1
    # The replacement is built while the original is still linked, with an fd held on it so its inode
    # cannot be freed and recycled (ext4 reuses a freed inode for the very next create), then
    # os.replace'd onto the path. The new file therefore always carries a different inode; an
    # unlink-then-create would only hold on filesystems that do not recycle.
    held = os.open(path, os.O_RDONLY)
    try:
        replacement = tmp_path / "replacement.db"
        replacement.write_bytes(b"0" * 64)
        os.utime(replacement, ns=(original[2], original[2]))
        os.replace(replacement, path)
    finally:
        os.close(held)
    replaced = _file_shape(path)
    assert replaced[1] != original[1] and replaced[2] == original[2] and replaced[3] == original[3]
    assert _step_current(ready_true, path, lambda: nullcontext(None))
    # CONTRACT: a new inode is never the file the cached answer was earned on, same size and mtime or not.
    assert len(evaluations) == 2


def test_a_not_ready_answer_is_never_cached(tmp_path):
    path = tmp_path / "state.db"
    path.write_bytes(b"x")
    evaluations = []

    def ready_false(conn, path) -> bool:
        evaluations.append(1)
        return False

    assert not _step_current(ready_false, path, lambda: nullcontext(None))
    assert not _step_current(ready_false, path, lambda: nullcontext(None))
    # CONTRACT: every cycle re-checks while the answer is false, so a migrated file is adopted at once.
    assert len(evaluations) == 2


def test_a_write_during_the_check_is_not_cached(tmp_path):
    path = tmp_path / "state.db"
    path.write_bytes(b"0" * 64)
    evaluations = []

    def ready_that_writes(conn, path) -> bool:
        evaluations.append(1)
        path.write_bytes(b"1" * 80)  # a write lands across the evaluation
        return True

    assert _step_current(ready_that_writes, path, lambda: nullcontext(None))
    assert _step_current(ready_that_writes, path, lambda: nullcontext(None))
    # CONTRACT: a shape that moved while the predicate ran voids the answer instead of caching it.
    assert len(evaluations) == 2


def test_an_in_place_schema_rewrite_of_same_size_and_mtime_is_a_miss(tmp_path):
    """The DROP-INDEX family: DDL that lands in the file changes the schema cookie without
    changing the size, and mtime granularity can tie within one clock tick."""
    path = tmp_path / "state.db"
    path.write_bytes(b"0" * 64)
    original = _file_shape(path)
    evaluations = []

    def ready_true(conn, path) -> bool:
        evaluations.append(1)
        return True

    assert _step_current(ready_true, path, lambda: nullcontext(None))
    assert _step_current(ready_true, path, lambda: nullcontext(None))
    assert len(evaluations) == 1  # warm
    with open(path, "r+b") as fh:
        fh.seek(40)
        fh.write(b"\x00\x00\x00\x07")  # a bump of the header's schema cookie, same length
    stamp = original[2]
    os.utime(path, ns=(stamp, stamp))  # keep size and mtime exactly as cached
    moved = _file_shape(path)
    assert moved[2] == original[2] and moved[3] == original[3] and moved[4] != original[4]
    assert _step_current(ready_true, path, lambda: nullcontext(None))
    # CONTRACT: a schema change that hides from (dev, inode, mtime, size) is still caught by the cookie.
    assert len(evaluations) == 2


def test_the_readiness_cache_stays_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(_hosted_store, "_READY_CACHE_CEILING", 2)
    evaluations = []

    def ready_true(conn, path) -> bool:
        evaluations.append(1)
        return True

    paths = [tmp_path / f"state-{n}.db" for n in range(3)]
    for path in paths:
        path.write_bytes(b"0" * 8)
        _step_current(ready_true, path, lambda: nullcontext(None))
    assert len(_hosted_store._ready_cache) == 2
    evaluations.clear()
    _step_current(ready_true, paths[0], lambda: nullcontext(None))  # the oldest entry was evicted
    _step_current(ready_true, paths[2], lambda: nullcontext(None))  # still warm
    assert len(evaluations) == 1
